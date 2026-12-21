"""Exploratory native GLM function calls. Same anonymous images as the logit audit."""
import argparse
from pathlib import Path
import re
from time import perf_counter

from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, text, sha
from reveal_glm import unpack, task


def options(side):
    require(side in ("first","before","after"))
    if side == "first":
        return ("before","after")
    return ("next","after" if side == "before" else "before")


def parse(raw, side):
    clean = re.sub(r"(?:<\|(?:observation|user|endoftext|pad)\|>\s*)+$", "", raw.strip()).strip()
    match = re.fullmatch(r'<tool_call>\s*inspect_pin\s*<arg_key>\s*view\s*</arg_key>\s*'
                         r'<arg_value>\s*("?)\s*(before|after|next)\s*\1\s*</arg_value>\s*</tool_call>', clean)
    if match and match[2] in options(side):
        return options(side).index(match[2])
    return None


def request(proc, side):
    tools = [{"type":"function","function":{
        "name":"inspect_pin","description":"从这段录像取回一帧，检查目标横销。",
        "parameters":{"type":"object","properties":{"view":{"type":"string",
            "enum":["before","after","next"],
            "description":"before 为动作开始前0.8秒，after 为结束后0.4秒，next 为从上次取回的位置再往后0.4秒。"}},
            "required":["view"],"additionalProperties":False}}}]
    content = [text("装配玩具车，以下三帧按时间排列。"), IMAGE, IMAGE, IMAGE,
               text("中图黄圈是可能正在操作的粉色螺母，青圈是对侧销头的粗略位置，两者可能不准。"
                    "要看清同一根横销外侧的深灰色圆头，排除白梁内孔、邻件和手。"
                    "根据手指是在靠近还是松开、零件是否即将移走，决定去哪里找证据。"
                    "第一次只能取 before 或 after。收到图片后第二次只能取 next 或换到另一端，不重复。"
                    "每轮只调用一次 inspect_pin，不解释。")]
    messages = [dict(role="user",content=content)]
    if side != "first":
        messages += [dict(role="assistant",content="",tool_calls=[
            dict(function=dict(name="inspect_pin",arguments=dict(view=side)))]),
            dict(role="tool",content=[text("已取回 "+side+" 的画面。"),IMAGE,
                text("根据手或梁是否还遮挡、是否将换件，选择下一帧。仅可选 "+" 或 ".join(options(side))+"。")])]
    p = proc.apply_chat_template(messages,tools=tools,tokenize=False,enable_thinking=False,add_generation_prompt=True)
    require(p.count("<|begin_of_image|>") == (3 if side=="first" else 4))
    require(("<tool_response>" in p) == (side!="first") and "<think></think>" in p)
    return p


def run(e, root, tag, batch):
    archive = root/(tag+".zip")
    rows, bank = unpack(archive)
    target = root/(tag+"_tool.json")
    prompts = {side:request(e.p,side) for side in sorted(set(r["side"] for r in rows.values()))}
    meta = dict(archive=sha(archive.read_bytes()),prompts={k:sha(v.encode()) for k,v in prompts.items()},
                code={f:sha(Path(__file__).with_name(f+".py").read_bytes())
                      for f in ("reveal_glm","evidence_glm","reveal_tool")})
    result = read(target) if target.exists() else dict(meta=meta,model=e.meta,rows={},logs=[])
    require(result["meta"] == meta)
    for field in ("gpu","torch","transformers","attention","model","template","config"):
        require(e.meta[field] == result["model"][field])
    t = e.t
    with t.inference_mode():
        for side,p in prompts.items():
            keys = [k for k,r in rows.items() if r["side"]==side and k not in result["rows"]]
            for start in range(0,len(keys),batch):
                block = keys[start:start+batch]
                images = [img for k in block for img in task(rows[k],bank)]
                t.cuda.synchronize()
                tic = perf_counter()
                x = e.p(text=[p]*len(block),images=images,return_tensors="pt",padding=True)
                x.pop("token_type_ids",None)
                require(x.image_grid_thw.tolist()==[[1,18,32]]*len(images))
                require(int(x.attention_mask.min())==1)
                length = int(x.input_ids.shape[1])
                visual = int((x.input_ids[0]==e.p.image_token_id).sum())
                seq = e.model.generate(**x.to("cuda:0"),do_sample=False,num_beams=1,
                                       max_new_tokens=40,use_cache=True)
                for i,k in enumerate(block):
                    ids = seq[i,length:].tolist()
                    while ids and ids[-1] == e.p.tokenizer.pad_token_id:
                        ids.pop()
                    raw = e.p.tokenizer.decode(ids,skip_special_tokens=False)
                    result["rows"][k] = dict(raw=raw, pick=parse(raw,side), generated=len(ids))
                t.cuda.synchronize()
                result["logs"].append(dict(side=side,n=len(block),visual=visual,tokens=length,
                                           seconds=round(perf_counter()-tic,5)))
                result["peak"] = round(t.cuda.max_memory_allocated()/2**20)
                if start%(3*batch)==0 or start+batch>=len(keys):
                    save(target,result)
                    print(tag,side,len(result["rows"]),len(rows),result["peak"],flush=True)
    require(set(result["rows"])==set(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=3)
    a=p.parse_args()
    engine=Engine(a.model)
    for tag in ("start","follow"):
        run(engine,a.root,tag,a.batch)
