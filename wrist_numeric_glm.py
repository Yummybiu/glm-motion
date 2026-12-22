"""Follow-up with input coordinates. Both targets have the same image and numeric payloads."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, sha, text

MODES=("rgb","points")
PREFIX="\n<tool_call>bind_wrist\n<arg_key>choice</arg_key>\n<arg_value>"
TOOLS=[
    dict(type="function",function=dict(name="inspect",description="取回前后两帧和关节候选",
          parameters=dict(type="object",properties={}))),
    dict(type="function",function=dict(name="bind_wrist",description="给指定的人选择手腕",
          parameters=dict(type="object",properties={"choice":dict(type="string",enum=["A","B"])},
                          required=["choice"],additionalProperties=False)))
]


def unpack(archive):
    bank={}
    with ZipFile(archive) as z:
        jobs=json.loads(z.read("jobs.json"))
        for k,job in jobs.items():
            require(sha(json.dumps(job,sort_keys=True).encode())==k)
            require(set(job)=={"side","pics","numbers"} and job["side"] in ("left","right") and len(job["pics"])==4)
            for h in job["pics"]:
                if h not in bank:
                    b=z.read(h+".png")
                    require(sha(b)==h)
                    im=Image.open(BytesIO(b)).convert("RGB")
                    require(im.size==(392,392))
                    bank[h]=im
        require(len(z.namelist())==len(bank)+1)
    return jobs,bank


def messages(side,target,order,numbers):
    hand=("左" if side=="left" else "右")+"手腕"
    name=("青色","橙色")[target]
    mapping=("A 粉色，B 绿色。","A 绿色，B 粉色。")[order]
    return [
        dict(role="user",content="请在同一段录像的两个人之间辨认手腕归属。先调用 inspect，再调用 bind_wrist。"),
        dict(role="assistant",content="",tool_calls=[dict(function=dict(name="inspect",arguments={}))]),
        dict(role="tool",content=[text("四帧之前"),IMAGE,text("当前帧"),IMAGE,
            text("青色和橙色分别标记两个人，头部有大圈。前图同色折线依次连接肩、肘和腕。"
                 "后图同色线只连接肩和肘。粉圈和绿圈是两位人物各自的"+hand+"，各有一个，颜色没有配对含义。"+numbers)]),
        dict(role="user",content="请看当前帧，从指定人物的肩和肘沿前臂找到手腕，注意人物交叠和前一帧手腕位置。"
             "目标是"+name+"标记的人。这个人的"+hand+"是哪一个圈？"+mapping+"只调用 bind_wrist，填一个选项字母。")]


def decode(logits):
    require(len(logits)==4 and all(len(v)==2 and all(math.isfinite(x) for x in v) for v in logits))
    out=[]
    for i in (0,2):
        a,b=logits[i]
        c,d=logits[i+1]
        # Always positive for green, independent of the order of the two tool arguments.
        out.append(dict(first=b-a,reverse=c-d,margin=((b-a)+(c-d))/2,
                        stable=(b-a)*(c-d)>0))
    return out


def signature(archive):
    return dict(archive=sha(archive.read_bytes()),code={k:sha(Path(__file__).with_name(k+".py").read_bytes())
                for k in ("wrist_numeric_glm","evidence_glm")})


def run(model, archive, output, batch):
    jobs,bank=unpack(archive)
    e=Engine(model)
    p,t=e.p,e.t
    p.tokenizer.padding_side="left"
    meta=dict(**signature(archive),batch=batch)
    data=read(output) if output.exists() else dict(meta=meta,engine=e.meta,rows={},logs=[])
    require(batch in (1,2,4) and data["meta"]==meta)
    for k in ("model","config","template","torch","gpu","attention","transformers"):
        require(e.meta[k]==data["engine"][k])
    lines={}
    for k,job in jobs.items():
        lines[k]=[]
        for target in (0,1):
            for order in (0,1):
                prompt=p.apply_chat_template(messages(job["side"],target,order,job["numbers"]),tools=TOOLS,tokenize=False,
                                             enable_thinking=False,add_generation_prompt=True)
                require(prompt.count("<|begin_of_image|>")==2 and "<tool_response>" in prompt
                        and "<tool_call>inspect" in prompt and "<think></think>" in prompt)
                line=prompt+PREFIX
                enc=lambda x:p.tokenizer.encode(x,add_special_tokens=False)
                require(all(enc(line+x)==enc(line)+[v] for x,v in zip("AB",e.ids)))
                lines[k].append(line)
    for n,mode in enumerate(MODES):
        for step,k in enumerate(sorted(jobs)):
            row=data["rows"].setdefault(k,{})
            if mode in row:
                continue
            spec=jobs[k]
            refs=[spec["pics"][n],spec["pics"][n+2]]
            views=[bank[h] for h in refs]
            prompts=lines[k]
            raw,top=[],[]
            t.cuda.synchronize()
            begin=perf_counter()
            for i in range(0,4,batch):
                x=p(text=prompts[i:i+batch],images=views*batch,padding=True,return_tensors="pt")
                x.pop("token_type_ids",None)
                require(x.image_grid_thw.tolist()==[[1,28,28]]*(2*batch))
                require(((x.input_ids==p.image_token_id).sum(1)==392).all().item())
                with t.inference_mode():
                    y=e.model(**x.to("cuda:0"),use_cache=False,logits_to_keep=1).logits[:,-1].float()
                    raw.extend(y[:,e.ids].tolist())
                    top.extend(y.argmax(-1).tolist())
            t.cuda.synchronize()
            data["logs"].append(dict(mode=mode,key=k,seconds=round(perf_counter()-begin,6)))
            row[mode]=dict(raw=raw,decoded=decode(raw),top=top,images=refs,
                           prompts=[sha(line.encode()) for line in prompts])
            data["peak_mib"]=round(t.cuda.max_memory_allocated()/2**20)
            if step%8==0 or step+1==len(jobs):
                save(output,data)
                print(mode,step+1,len(jobs),data["peak_mib"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","archive","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--batch",type=int,default=4)
    run(**vars(p.parse_args()))
