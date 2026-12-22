"""Evaluate GLM's second decision with a frozen, image-valued tool receipt."""
import argparse
import json
from io import BytesIO
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile
from PIL import Image

from evidence_glm import Engine, IMAGE, sha, text
from contact_track import read, require, save

SIZE=(224,336)
MODES=("real","gray","donor","free")
TOOLS=[
    {"type":"function","function":{"name":"inspect_tracks","description":"获取首帧指定人物和末帧两位候选人的实际裁图。",
        "parameters":{"type":"object","properties":{},"additionalProperties":False}}},
    {"type":"function","function":{"name":"measure","description":"在选定人物的框中测量手腕运动。",
        "parameters":{"type":"object","properties":{"person":{"type":"string","enum":["A","B"],
           "description":"与第一张图中目标为同一人的末帧候选"}},"required":["person"],"additionalProperties":False}}}]
PREFIX="\n<tool_call>measure\n<arg_key>person</arg_key>\n<arg_value>"


def unpack(path):
    with ZipFile(path) as z:
        jobs=json.loads(z.read("jobs.json"))
        require(len(jobs)>1)
        bank={}
        for k,pics in jobs.items():
            require(sha(json.dumps(pics).encode())==k and len(pics)==3)
            for h in pics:
                if h not in bank:
                    data=z.read(h+".png")
                    require(sha(data)==h)
                    bank[h]=Image.open(BytesIO(data)).convert("RGB")
                    require(bank[h].size==SIZE)
        require(len(z.namelist())==len(bank)+1)
    return jobs,bank


def donors(jobs):
    keys=sorted(jobs)
    require(len(keys)>1)
    return dict(zip(keys,keys[1:]+keys[:1]))


def inputs(jobs,bank,key,flip,mode):
    require(mode in MODES)
    r,a,b=[bank[h] for h in jobs[key]]
    if mode=="gray":
        r=Image.new("RGB",SIZE,(127,127,127))
    if mode=="donor":
        r=bank[jobs[donors(jobs)[key]][0]]
    return [r,b,a] if flip else [r,a,b]


def messages():
    return [
      {"role":"user","content":"复查一段短视频的人物跟踪。请先调用 inspect_tracks，找出末帧中和首帧目标为同一人的候选，再调用 measure。"},
      {"role":"assistant","content":"","tool_calls":[{"function":{"name":"inspect_tracks","arguments":{}}}]},
      {"role":"tool","content":[text("首帧目标"),IMAGE,text("末帧候选 A"),IMAGE,text("末帧候选 B"),IMAGE]},
      {"role":"user","content":"三张图都以各自框中的人为主体。人可能转身、遮挡或移出部分画面。参考衣服、图案、外貌与身体特征，选择同一个人。现在只调用一次 measure，不解释。"}]


def parse(raw):
    val=re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$","",raw.strip()).strip()
    m=re.fullmatch(r'<tool_call>\s*measure\s*<arg_key>\s*person\s*</arg_key>\s*<arg_value>\s*(?:"([AB])"|([AB]))\s*</arg_value>\s*</tool_call>',val)
    return "AB".index(m[1] or m[2]) if m else None


def trim(seq,ending,pad):
    ids=[]
    end={ending} if isinstance(ending,int) else set(ending or [])
    for i in seq:
        if i==pad and i not in end:
            break
        ids.append(i)
        if i in end:
            break
    return ids


def ident(archive):
    return dict(archive=sha(archive.read_bytes()),
        code={n:sha(Path(__file__).with_name(n+".py").read_bytes()) for n in ("motion_review","evidence_glm")})


def run(model,archives,batch=3):
    e=Engine(model)
    p,t=e.p,e.t
    p.tokenizer.padding_side="left"
    prompt=p.apply_chat_template(messages(),tools=TOOLS,add_generation_prompt=True,
                                 tokenize=False,enable_thinking=False)
    require(prompt.count("<|begin_of_image|>")==3 and "<think></think>" in prompt)
    require("<tool_response>" in prompt and "<tool_call>inspect_tracks" in prompt)
    forced=prompt+PREFIX
    enc=lambda x:p.tokenizer.encode(x,add_special_tokens=False)
    require(all(enc(forced+k)==enc(forced)+[v] for k,v in zip("AB",e.ids)))
    for archive in archives:
        jobs,bank=unpack(archive)
        dest=archive.with_suffix(".json")
        meta=dict(**ident(archive),template=sha(prompt.encode()),batch=batch)
        result=read(dest) if dest.is_file() else dict(meta=meta,model=e.meta,rows={},logs=[])
        require(meta==result["meta"])
        for k in ("gpu","attention","template","config","model","torch","transformers"):
            require(e.meta[k]==result["model"][k])
        for mode in MODES:
            free=mode=="free"
            count=1 if free else 2
            packs=list(sorted(jobs))
            for start in range(0,len(packs),batch):
                block=packs[start:start+batch]
                if all(mode in result["rows"].get(k,{}) for k in block):
                    continue
                require(all(mode not in result["rows"].get(k,{}) for k in block))
                images=[]
                for k in block:
                    for flip in range(count):
                        images.extend(inputs(jobs,bank,k,flip,mode))
                n=len(block)*count
                t.cuda.synchronize()
                tic=perf_counter()
                x=p(text=[prompt if free else forced]*n,images=images,return_tensors="pt",padding=True)
                x.pop("token_type_ids",None)
                require(x.image_grid_thw.tolist()==[[1,24,16]]*(n*3))
                length=int(x.input_ids.shape[1])
                visual=int((x.input_ids[0]==p.image_token_id).sum())
                with t.inference_mode():
                    if free:
                        ids=e.model.generate(**x.to("cuda:0"),do_sample=False,num_beams=1,use_cache=True,
                                             max_new_tokens=40)[:,length:].tolist()
                        cfg=e.model.generation_config
                        vals=[]
                        for generated in ids:
                            seq=trim(generated,cfg.eos_token_id,cfg.pad_token_id)
                            raw=p.tokenizer.decode(seq,skip_special_tokens=False)
                            vals.append(dict(raw=raw,choice=parse(raw),tokens=len(seq)))
                    else:
                        y=e.model(**x.to("cuda:0"),use_cache=False,logits_to_keep=1).logits[:,-1].float()
                        a=y[:,e.ids].tolist()
                        vals=[dict(gap=v[0]-v[1],top=h) for v,h in zip(a,y.argmax(-1).tolist())]
                t.cuda.synchronize()
                note=dict(mode=mode,n=n,visual=visual,prompt=length,seconds=round(perf_counter()-tic,5))
                result["logs"].append(note)
                result["peak_mib"]=round(t.cuda.max_memory_allocated()/2**20)
                for i,k in enumerate(block):
                    result["rows"].setdefault(k,{})[mode]=vals[count*i:count*(i+1)]
                if start%(batch*6)==0 or start+batch>=len(packs):
                    save(dest,result)
                    print(archive.stem,mode,start+len(block),len(jobs),result["peak_mib"],flush=True)
        require(set(result["rows"])==set(jobs) and all(set(v)==set(MODES) for v in result["rows"].values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("archives",nargs="+",type=Path)
    p.add_argument("--batch",type=int,default=3)
    run(**vars(p.parse_args()))
