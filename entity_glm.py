"""Frozen GLM membership probe on two anonymous RGB images and one candidate pixel."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from PIL import Image, ImageDraw
from contact_track import require, read, save
from evidence_glm import Engine, IMAGE, text, sha

MODES = ("point", "center")
BOX = "<|begin_of_box|>"
QUESTIONS = (
    "圈中心落在该实体车架或当前仍装在这辆车上的部件上吗？",
    "圈中心是否落在该实体车架以外，例如说明书图案、尚未装上的散件、桌面或手上？",
)


def uid(row):
    return sha(json.dumps(row,sort_keys=True).encode())


def unpack(path):
    with ZipFile(path) as z:
        jobs = json.loads(z.read("jobs.json"))
        bank = {}
        for key,row in jobs.items():
            require(key == uid(row) and set(row)=={"frames","point"} and len(row["frames"])==2)
            require(len(row["point"])==2 and all(type(x) is int and 0<=x<lim
                                                for x,lim in zip(row["point"],(560,315))))
            for h in row["frames"]:
                if h not in bank:
                    data = z.read(h+".png")
                    require(sha(data)==h)
                    im = Image.open(BytesIO(data)).convert("RGB")
                    require(im.size==(560,315))
                    bank[h] = im
        require(len(z.namelist())==len(bank)+1)
    return jobs,bank


def mark(im, point, radius):
    out = im.copy()
    x,y = point
    pen = ImageDraw.Draw(out)
    pen.ellipse((x-radius,y-radius,x+radius,y+radius),outline="#00eeff",width=2)
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        pen.line((x+dx*radius,y+dy*radius,x+dx*(radius+6),y+dy*(radius+6)),fill="#00eeff",width=2)
    return out


def render(row, bank, mode):
    require(mode in MODES)
    a,b = [bank[k] for k in row["frames"]]
    x,y = row["point"] if mode=="point" else (280,157)
    large = [im.resize((448,252),Image.Resampling.LANCZOS) for im in (a,b)]
    local = b.crop((x-72,y-72,x+72,y+72)).resize((224,224),Image.Resampling.LANCZOS)
    return [large[0], mark(large[1],(round((x+.5)*.8-.5),round((y+.5)*.8-.5)),10),
            mark(local,(112,112),19)]


def prompt(p, q):
    parts = [text("第一视角玩具车装配。第一图是工人操作中的实物车。"),IMAGE,
             text("第二图是同一次操作前或后的全景。"),IMAGE,
             text("第三图是第二图青色圆圈中心的局部放大。"),IMAGE,
             text("只判断圆心处。实物车包括白梁、装在上面的轮子、轴、螺母和其他已连接部件。"
                  "不要把纸张上画的车、放在桌上的零件、手或背景当成这辆实体车。"
                  "无需判断拧的是哪颗螺母。"+q+"只回答是或否。")]
    return p.apply_chat_template([dict(role="user",content=parts)],tokenize=False,
                                 enable_thinking=False,add_generation_prompt=True)+BOX


def run(model, archive, out, batch=2):
    jobs, bank = unpack(archive)
    e = Engine(model)
    torch = e.t
    prompts = [prompt(e.p,q) for q in QUESTIONS]
    def encode(x):
        return e.p.tokenizer.encode(x,add_special_tokens=False)
    ids = [encode(c)[0] for c in "是否"]
    for p in prompts:
        require(p.count("<|begin_of_image|>")==3 and "<think></think>" in p)
        require(all(encode(p+c)==encode(p)+[i] for c,i in zip("是否",ids)))
    meta = dict(archive=sha(archive.read_bytes()),code=sha(Path(__file__).read_bytes()),
                engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()),
                tokens=ids,prompts=[sha(p.encode()) for p in prompts])
    state = read(out) if out.exists() else dict(meta=meta,model=e.meta,rows={},logs=[])
    require(meta==state["meta"])
    for k in ("gpu","attention","template","config","model","torch","transformers"):
        require(e.meta[k]==state["model"][k])
    e.p.tokenizer.padding_side = "left"
    with torch.inference_mode():
        for mode in MODES:
            # A missing point makes all candidates on the same two frames identical.
            groups = {}
            for h,r in jobs.items():
                k = h if mode=="point" else tuple(r["frames"])
                groups.setdefault(k,[]).append(h)
            todo = [v for v in groups.values() if mode not in state["rows"].get(v[0],{})]
            for start in range(0,len(todo),batch):
                block = todo[start:start+batch]
                pictures = []
                for group in block:
                    pictures.extend(render(jobs[group[0]],bank,mode)*2)
                torch.cuda.synchronize()
                tic = perf_counter()
                x = e.p(text=prompts*len(block),images=pictures,return_tensors="pt",padding=True)
                x.pop("token_type_ids",None)
                require(int(x.attention_mask[:,-1].min())==1)
                require(x.image_grid_thw.tolist()==[[1,18,32],[1,18,32],[1,16,16]]*(2*len(block)))
                vis = int((x.input_ids[0]==e.p.image_token_id).sum())
                y = e.model(**x.to("cuda:0"),use_cache=False,logits_to_keep=1).logits[:,-1].float()
                gaps = (y[:,ids[0]]-y[:,ids[1]]).tolist()
                top = y.argmax(-1).tolist()
                torch.cuda.synchronize()
                state["logs"].append(dict(mode=mode,n=len(block),visual=vis,
                                          seconds=round(perf_counter()-tic,5)))
                for i,group in enumerate(block):
                    for h in group:
                        state["rows"].setdefault(h,{})[mode]=dict(gap=gaps[2*i:2*i+2],top=top[2*i:2*i+2])
                state["peak"] = round(torch.cuda.max_memory_allocated()/2**20)
                if start%(8*batch)==0 or start+batch>=len(todo):
                    save(out,state)
                    print(mode,start+len(block),len(todo),state["peak"],flush=True)
    require(set(jobs)==set(state["rows"]) and all(set(r)==set(MODES) for r in state["rows"].values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("model","archive","out"):
        p.add_argument(field,type=Path)
    p.add_argument("--batch",type=int,default=2)
    run(**vars(p.parse_args()))
