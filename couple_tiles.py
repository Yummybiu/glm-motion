"""Post-hoc layout control. Two equal-size, identically framed crops, no letters drawn on pixels."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from contact_track import read, require, save
from couple_glm import Engine, BOX, PROMPT, IMAGE, text, sha, unpack


def render(frames, points, swap, still):
    # Same pixels in both orders. Each column is a time, each image a candidate.
    cards = []
    for x,y in points:
        tile = Image.new("RGB", (504,168))
        for i in range(3):
            im = frames[1 if still else i]
            pic = im.crop((x-46,y-46,x+46,y+46)).resize((168,168),Image.Resampling.LANCZOS)
            tile.paste(pic, (168*i,0))
        cards.append(tile)
    return [frames[1].resize((448,252),Image.Resampling.LANCZOS),*(cards[::-1] if swap else cards)]


def prompt(proc,kind):
    items = [text("第一视角装配录像。全景："),IMAGE,text("候选 A："),IMAGE,text("候选 B："),IMAGE,
             text("每张候选图从左到右是同一局部稍早、当前、稍后三个时刻，以正中间那一格的中心为准。"+
                  PROMPT[kind]+"只选 A 或 B，不作解释。")]
    return proc.apply_chat_template([{"role":"user","content":items}], tokenize=False,
                                    enable_thinking=False, add_generation_prompt=True)+BOX


def run(model, base, output, batch=2):
    auto, imgs = unpack(base/"auto.zip")
    extra, more = unpack(base/"review.zip")
    require(not (set(extra) & set(auto)))
    jobs={k:v for k,v in auto.items() if v["kind"] == "nut"}
    jobs.update(extra)
    imgs.update(more)
    e=Engine(model)
    torch=e.t
    texts={s:prompt(e.p,s) for s in PROMPT}
    for raw in texts.values():
        require(raw.count("<|begin_of_image|>")==3 and "<think></think>" in raw)
        for c,i in zip("AB",e.ids):
            require(e.p.tokenizer.encode(raw+c,add_special_tokens=False)==
                    e.p.tokenizer.encode(raw,add_special_tokens=False)+[i])
    frozen={f:sha((base/f).read_bytes()) for f in ("auto.zip","review.zip","couple_tiles.py","couple_glm.py","evidence_glm.py")}
    state=read(output) if output.exists() else dict(frozen=frozen,model=e.meta,rows={},logs=[])
    require(state["frozen"]==frozen)
    t0=perf_counter()
    with torch.inference_mode():
        for mode in ("movie","still"):
            for kind in sorted(texts):
                keys=[k for k,j in sorted(jobs.items()) if j["kind"]==kind and mode not in state["rows"].get(k,{})]
                for i in range(0,len(keys),batch):
                    group=keys[i:i+batch]
                    pictures=[]
                    for h in group:
                        v=jobs[h]
                        frames=[imgs[f] for f in v["frames"]]
                        for swap in (False,True):
                            pictures.extend(render(frames,v["points"],swap,mode=="still"))
                    torch.cuda.synchronize()
                    begin=perf_counter()
                    x=e.p(text=[texts[kind]]*(2*len(group)),images=pictures,return_tensors="pt")
                    x.pop("token_type_ids",None)
                    require(x.image_grid_thw.tolist()==[[1,18,32],[1,12,36],[1,12,36]]*(2*len(group)))
                    visual=int((x.input_ids[0]==e.p.image_token_id).sum())
                    logits=e.model(**x.to("cuda:0"),use_cache=False,logits_to_keep=1).logits[:, -1].float()
                    gaps=logits[:,e.ids[0]]-logits[:,e.ids[1]]
                    top=logits.argmax(-1).tolist()
                    torch.cuda.synchronize()
                    state["logs"].append(dict(n=len(group),visual=visual,mode=mode,kind=kind,seconds=perf_counter()-begin))
                    for j,h in enumerate(group):
                        state["rows"].setdefault(h,{})[mode]=dict(gap=gaps[j*2:j*2+2].tolist(),top=top[j*2:j*2+2])
                    state["peak_mib"]=round(torch.cuda.max_memory_allocated()/2**20)
                    if i//batch%10==0 or i+batch>=len(keys):
                        save(output,state)
                        print(mode,kind,i+len(group),len(keys),round(perf_counter()-t0,1),flush=True)
    require(set(state["rows"]) == set(jobs))
    print("done",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for f in ("model","base","output"):
        parser.add_argument(f,type=Path)
    run(**vars(parser.parse_args()))
