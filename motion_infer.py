"""Score archived or freshly generated crop triples one request at a time."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image
from evidence_glm import Engine, sha
from motion_review import messages, PREFIX, SIZE, TOOLS
from contact_track import require


def decode(png):
    require(len(png) == 3)
    images = []
    for data in png:
        im = Image.open(BytesIO(data))
        require(im.size == SIZE and im.format == "PNG")
        images.append(im.convert("RGB"))
    return images


class Reviewer:
    """Lazy BF16 model. The first call also loads the weights."""
    def __init__(self, model):
        self.model = model
        self.engine = None

    def __call__(self, png):
        images = decode(png)
        if self.engine is None:
            self.engine = Engine(self.model)
        e = self.engine
        t, p = e.t, e.p
        t.cuda.synchronize()
        start = perf_counter()
        prompt = p.apply_chat_template(messages(), tools=TOOLS, add_generation_prompt=True,
                                       tokenize=False, enable_thinking=False) + PREFIX
        ids = lambda s: p.tokenizer.encode(s, add_special_tokens=False)
        require(all(ids(prompt + k) == ids(prompt) + [v] for k, v in zip("AB", e.ids)))
        views = images + [images[0], images[2], images[1]]
        x = p(text=[prompt, prompt], images=views, return_tensors="pt", padding=True)
        x.pop("token_type_ids", None)
        require(x.image_grid_thw.tolist() == [[1, 24, 16]] * 6)
        visual = int((x.input_ids == p.image_token_id).sum())
        require(visual == 576)
        with t.inference_mode():
            logits = e.model(**x.to("cuda:0"), use_cache=False, logits_to_keep=1).logits
            z = logits[:, -1, :].float()[:, e.ids].tolist()
        t.cuda.synchronize()
        return dict(hashes=[sha(v) for v in png], gaps=[a-b for a, b in z],
                    seconds=round(perf_counter()-start, 5), visual=visual)


def serve(model):
    """Optional JSONL pipe for a separate GPU environment. Input is three base64 PNGs."""
    from contextlib import redirect_stdout
    reader = Reviewer(model)
    for line in sys.stdin:
        with redirect_stdout(sys.stderr):
            values = json.loads(line)
            require(isinstance(values, list) and len(values) == 3)
            result = reader([base64.b64decode(s, validate=True) for s in values])
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    serve(p.parse_args().model)
