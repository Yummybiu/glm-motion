"""Frozen GLM selection and independent readout. The input ZIP has no outcome labels."""
import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter
import zipfile

from PIL import Image

EARLY = (1, 2, 3)
LATE = (4, 5, 6)
PAIRS = [(a, b) for a in EARLY for b in LATE]
BASE = (2, 4)
SHAPE = (896, 504)
SMALL = (224, 126)
IMAGE = {"type": "image"}
TOOLS = [{"type": "function", "function": {
    "name": "inspect_pair", "description": "取回同一段装配录像的两张高清图，前后阶段各一张。",
    "parameters": {"type": "object", "properties": {
        "before": {"type": "integer", "enum": list(EARLY), "description": "前阶段图号"},
        "after": {"type": "integer", "enum": list(LATE), "description": "后阶段图号"}},
        "required": ["before", "after"], "additionalProperties": False}}}]
QUESTION = ("这是同一台玩具车装配或维修录像。问题：所示时间窗口内，是否存在同一个部件"
            "原先安装错误，后来重新安装正确？例如装反、错孔位、漏轮后修正。"
            "只看到正常装配、拧紧或松动再拧紧不代表修复。其他部件仍错不影响该部件的修复。")
CHOOSE = ("请调用一次 inspect_pair，选前阶段一张和后阶段一张高清图核查。"
          "优先让同一部件的连接处在两张图里都清晰可见，避免手遮挡、说明书或无关场景。"
          "只生成工具调用，参数为整数。")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
    os.replace(tmp, path)


def text(s):
    return {"type": "text", "text": s}


def parse_tool(raw):
    clean = re.sub(r"(?:<\|observation\|>|<\|user\|>|<\|endoftext\|>)\s*$", "", raw).strip()
    match = re.fullmatch(r"<tool_call>\s*inspect_pair\s*(.*?)\s*</tool_call>", clean, re.S)
    if not match:
        return None
    body = match[1]
    field = r"\s*<arg_key>\s*(before|after)\s*</arg_key>\s*<arg_value>\s*([1-6])\s*</arg_value>\s*"
    if re.fullmatch(f"(?:{field}){{2}}", body) is None:
        return None
    args = dict(re.findall(field, body))
    if set(args) != {"before", "after"}:
        return None
    key = int(args["before"]), int(args["after"])
    return key if key in PAIRS else None


def policy(order):
    info = [text(QUESTION + "前后三张一组，组内顺序不保证，图号仅用于选图。")]
    for i, _ in enumerate(order, 1):
        info.extend([text(("前" if i < 4 else "后") + str(i)), IMAGE])
    return [{"role": "user", "content": info + [text(CHOOSE)]}]


def answer_prompt(flip):
    options = "A=否，B=是" if flip else "A=是，B=否"
    return options + "。根据画面作最可能的二选一判断，只输出一个英文字母。"


def reader(mode, flip, pair=None):
    if mode == "native":
        a, b = pair
        return policy(range(6)) + [
            {"role": "assistant", "content": "", "tool_calls": [{"function": {
                "name": "inspect_pair", "arguments": {"before": a, "after": b}}}]},
            {"role": "tool", "content": [text("前阶段高清图"), IMAGE, text("后阶段高清图"), IMAGE]},
            {"role": "user", "content": QUESTION + answer_prompt(flip)}]
    items = [text(QUESTION)]
    if mode in ("preview", "six", "pair"):
        items += [text("前阶段三张，按时间排列：")] + [IMAGE]*3
        items += [text("后阶段三张，按时间排列：")] + [IMAGE]*3
    if mode in ("pair", "only"):
        items += [text("前阶段高清图："), IMAGE, text("后阶段高清图："), IMAGE]
    return [{"role": "user", "content": items + [text(answer_prompt(flip))]}]


class Engine:
    def __init__(self, path):
        os.environ["HF_HUB_OFFLINE"] = "1"
        if sys.platform == "win32" and importlib.util.find_spec("pyarrow"):
            import pyarrow  # noqa: F401
        import torch
        import transformers
        self.t = torch
        torch.set_num_threads(3)
        free = torch.cuda.mem_get_info(0)[0] / 2**20
        if free < 21100:
            raise RuntimeError(f"Need free VRAM for original weights, found {free:.0f} MiB")
        started = perf_counter()
        self.p = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = transformers.Glm4vForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True).eval()
        opts = [self.p.tokenizer.encode(x, add_special_tokens=False) for x in ("A", "B")]
        if list(map(len, opts)) != [1, 1]:
            raise ValueError("Need single-token A/B")
        self.ids = [x[0] for x in opts]
        torch.cuda.synchronize()
        self.meta = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                         transformers=transformers.__version__, labels=self.ids,
                         attention=self.model.config.text_config._attn_implementation,
                         model=path.name, free_mib=free, load_s=perf_counter()-started,
                         template=sha((path/"chat_template.jinja").read_bytes()),
                         config=sha((path/"config.json").read_bytes()))
        print(self.meta, flush=True)

    def call(self, messages, images, kind):
        torch = self.t
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        prompt = self.p.apply_chat_template(messages, tools=TOOLS if kind in ("tool", "native") else None,
                                            tokenize=False, enable_thinking=False, add_generation_prompt=True)
        if prompt.count("<|begin_of_image|>") != len(images) or "<think></think>" not in prompt:
            raise ValueError("Chat template mismatch")
        x = self.p(text=prompt, images=images, return_tensors="pt")
        x.pop("token_type_ids", None)
        length = x.input_ids.shape[1]
        rec = dict(tokens=length, visual=int((x.input_ids == self.p.image_token_id).sum()),
                   prompt_sha=sha(prompt.encode()), out=1)
        x = x.to("cuda:0")
        with torch.inference_mode():
            if kind == "tool":
                seq = self.model.generate(**x, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=64)
                ids = seq[0, length:].tolist()
                raw = self.p.tokenizer.decode(ids, skip_special_tokens=False)
                rec.update(raw=raw, args=parse_tool(raw), out=len(ids))
            else:
                z = self.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                a, b = z[self.ids].tolist()
                if not math.isfinite(a - b):
                    raise ArithmeticError("Nonfinite logits")
                rec.update(ab=a-b, top=int(z.argmax()), top_is_ab=int(z.argmax()) in self.ids)
        torch.cuda.synchronize()
        rec.update(seconds=perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
        return rec


def process(engine, rgb, dst, identity):
    result = json.loads(dst.read_bytes()) if dst.exists() else {"identity": identity, "runs": {}}
    if result["identity"] != identity:
        raise ValueError("Stale output")
    low = [im.resize(SMALL, Image.Resampling.LANCZOS) for im in rgb]
    large = [im.resize(SHAPE, Image.Resampling.LANCZOS) for im in rgb]
    runs = result["runs"]
    if result.get("complete"):
        return
    for name, order in [("choose", (1, 2, 3, 4, 5, 6)), ("reverse", (3, 2, 1, 6, 5, 4))]:
        if name not in runs:
            row = engine.call(policy(order), [low[i-1] for i in order], "tool")
            row["pair"] = [order[j-1] for j in row["args"]] if row["args"] else list(BASE)
            runs[name] = row
            write(dst, result)
    actual = tuple(runs["choose"]["pair"])
    def read(key, mode, pair=None):
        if key in runs:
            return
        pics = large if mode == "six" else ([] if mode == "only" else low)
        if pair:
            pics = pics + [large[j-1] for j in pair]
        views = [engine.call(reader(mode, flip, pair), pics, mode) for flip in (False, True)]
        score = (views[0]["ab"] - views[1]["ab"]) / 2
        runs[key] = dict(decisions=views, score=score, pred=score > 0)
        write(dst, result)
    read("preview", "preview")
    for pair in PAIRS:
        read("pair%d%d" % pair, "pair", pair)
    read("fixed_only", "only", BASE)
    read("active_only", "only", actual)
    if runs["choose"]["args"]:
        read("native", "native", actual)
    read("six", "six")
    result["complete"] = True
    write(dst, result)
    print(dst.name, actual, "valid", bool(runs["choose"]["args"]),
          "peak", max(x["peak_mib"] for x in runs["six"]["decisions"]), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    engine = Engine(args.model)
    digest = sha(Path(__file__).read_bytes())
    meta = {**engine.meta, "runner": digest, "archive": sha(args.archive.read_bytes())}
    write(args.output / ("engine-%s.json" % os.getpid()), meta)
    with zipfile.ZipFile(args.archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        for tag, files in sorted(manifest.items()):
            if not re.fullmatch("[a-f0-9]{12}", tag):
                raise ValueError("Unexpected tag")
            pics = []
            for i in range(1, 7):
                name = f"{tag}-{i}.jpg"
                data = z.read(name)
                if sha(data) != files[name]:
                    raise ValueError("Image hash")
                pics.append(Image.open(io.BytesIO(data)).convert("RGB"))
            process(engine, pics, args.output / (tag+".json"),
                    dict(images=files, runner=digest, config=meta["config"], template=meta["template"]))


if __name__ == "__main__":
    main()
