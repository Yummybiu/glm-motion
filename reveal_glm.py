"""Greedy two-logit route decisions. A task cannot see pixels at either future choice."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from PIL import Image, ImageDraw

from contact_track import read,save,require
from evidence_glm import Engine,IMAGE,text,sha

BOX="<|begin_of_box|>"
SIZE=(448,252)
FIRST="动作开始前0.8秒"
LAST="动作结束后0.4秒"


def unpack(file):
    with ZipFile(file) as z:
        rows=json.loads(z.read("rows.json"))
        bank={}
        for row in rows.values():
            require(set(row)=={"frames","p","q","side"} and row["side"] in ("first","before","after"))
            require(len(row["frames"])==(3 if row["side"]=="first" else 4))
            for p in [row["p"],row["q"]]:
                require(len(p)==2 and 0<=p[0]<560 and 0<=p[1]<315)
            for i in row["frames"]:
                if i in bank:
                    continue
                raw=z.read(i+".png")
                require(sha(raw)==i)
                im=Image.open(BytesIO(raw)).convert("RGB")
                require(im.size==(560,315))
                bank[i]=im.resize(SIZE,Image.Resampling.LANCZOS)
        require(len(z.namelist())==len(bank)+1)
    return rows,bank


def task(row,bank):
    imgs=[bank[h] for h in row["frames"]]
    images=imgs.copy()
    images[1]=images[1].copy()
    draw=ImageDraw.Draw(images[1])
    for name,color in (("p","#ffff00"),("q","#00ffff")):
        x,y=[round(a*.8) for a in row[name]]
        draw.ellipse((x-13,y-13,x+13,y+13),outline=color,width=2)
    return images


def prompt(proc,side,swap):
    items=[text("装配操作中的三个时刻，依次为"),IMAGE,IMAGE,IMAGE,
           text("中图黄圈提示可能正在拆装的粉色螺母，青圈是对侧灰色销头的粗略位置，提示可能错。目标是看清同一根横销外侧的深灰色圆头，排除白梁内孔、邻件和手。")]
    if side=="first":
        opts=[FIRST,LAST]
        rule="根据手指在靠近还是松开、部件是否即将移走，选择最有可能看到目标的取帧时刻。"
    else:
        before=side=="before"
        items.extend([text("已经调取"+(FIRST if before else LAST)+"的画面"),IMAGE])
        opts=["从刚调取的时刻再往后0.4秒","改看"+(LAST if before else FIRST)]
        rule="根据刚调取的画面，判断手或梁是否还挡着销头、是否会换件。再选一次，争取获得最清楚的同一销头证据。"
    if swap:
        opts=opts[::-1]
    items.append(text(rule+"选项A为"+opts[0]+"，选项B为"+opts[1]+"。只回答A或B。"))
    return proc.apply_chat_template([dict(role="user",content=items)],tokenize=False,
                enable_thinking=False,add_generation_prompt=True)+BOX


def run(model,archive,out,batch=2):
    inputs,bank=unpack(archive)
    e=Engine(model)
    t=e.t
    msg={s:[prompt(e.p,s,v) for v in (False,True)] for s in sorted({x["side"] for x in inputs.values()})}
    for k,vs in msg.items():
        for p in vs:
            require(p.count("<|begin_of_image|>")==(3 if k=="first" else 4))
            require("<think></think>" in p)
            for c,i in zip("AB",e.ids):
                require(e.p.tokenizer.encode(p+c,add_special_tokens=False)==e.p.tokenizer.encode(p,add_special_tokens=False)+[i])
    meta=dict(sha=sha(archive.read_bytes()),runner=sha(Path(__file__).read_bytes()),
              engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()),
              prompts={k:[sha(p.encode()) for p in v] for k,v in msg.items()})
    state=read(out) if out.exists() else dict(meta=meta,model=e.meta,rows={},logs=[])
    require(state["meta"]==meta)
    for k in ("gpu","attention","labels","config","template","transformers","torch"):
        require(e.meta[k]==state["model"][k])
    with t.inference_mode():
        for side in msg:
            todo=[h for h,r in inputs.items() if r["side"]==side and h not in state["rows"]]
            for i in range(0,len(todo),batch):
                block=todo[i:i+batch]
                images=[]
                for h in block:
                    images.extend(task(inputs[h],bank)*2)
                t.cuda.synchronize()
                tic=perf_counter()
                tokens=e.p(text=msg[side]*len(block),images=images,return_tensors="pt",padding=True)
                tokens.pop("token_type_ids",None)
                require(tokens.image_grid_thw.tolist()==[[1,18,32]]*len(images))
                require(int(tokens.attention_mask[:,-1].min())==1)
                length=int(tokens.input_ids.shape[-1])
                vis=int((tokens.input_ids[0]==e.p.image_token_id).sum())
                out1=e.model(**tokens.to("cuda:0"),use_cache=False,logits_to_keep=1).logits[:,-1].float()
                gap=(out1[:,e.ids[0]]-out1[:,e.ids[1]]).tolist()
                top=out1.argmax(-1).tolist()
                t.cuda.synchronize()
                state["logs"].append(dict(seconds=round(perf_counter()-tic,5),n=len(block),side=side,visual=vis,tokens=length))
                for j,h in enumerate(block):
                    state["rows"][h]=dict(gap=gap[j*2:j*2+2],top=top[j*2:j*2+2])
                state["peak"]=round(t.cuda.max_memory_allocated()/2**20)
                if i%(batch*6)==0 or i+batch>=len(todo):
                    save(out,state)
                    print(side,len(state["rows"]),len(inputs),state["peak"],flush=True)
    require(set(inputs)==set(state["rows"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("model","archive","out"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--batch",type=int,default=2)
    run(**vars(cli.parse_args()))
