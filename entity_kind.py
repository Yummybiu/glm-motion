"""Exploratory semantic categories. Reuse the exact marked and neutral image tensors."""
import argparse
from pathlib import Path
from time import perf_counter

from contact_track import require,read,save
from evidence_glm import Engine, IMAGE, text, sha
from entity_glm import MODES, BOX, render, unpack

LABELS = "车纸散外疑"
OPTIONS = ("车代表工人正在装配的实物车本体或已装在其上的部件，包括车轮。",
           "纸代表纸上印出来的示意图或说明书。",
           "散代表尚未装在这辆车上的单独零件、备用件或另一组件。",
           "外代表手指、桌面、空隙或其他背景。",
           "疑代表遮挡或模糊，无法确定。")


def prompt(proc, reverse):
    parts = [text("操作参考图"),IMAGE,text("要检查的画面"),IMAGE,text("圆心附近的放大图"),IMAGE,
             text("观察放大图正中心那个点，在第二张全图中也用青色圆环标出了它。沿着周围物体的边界看，"
                  "判定这个点具体落在什么物体上。"+ "".join(OPTIONS[::-1] if reverse else OPTIONS)+
                  "分类结果只输出对应的一个汉字。")]
    return proc.apply_chat_template([dict(role="user",content=parts)],tokenize=False,
                                   enable_thinking=False,add_generation_prompt=True)


def category(a,b):
    """Positive margin for the rig vs best alternative. Zero rejects."""
    require(len(a)==len(b)==len(LABELS))
    avg = [(x+y)/2 for x,y in zip(a,b)]
    margin = avg[0]-max(avg[1:])
    return margin, (0 if margin>0 else 1+avg[1:].index(max(avg[1:])))


def run(model,archive,out,batch=2):
    jobs,bank=unpack(archive)
    e=Engine(model)
    torch=e.t
    ps=[prompt(e.p,rev) for rev in (False,True)]
    def encode(s):
        return e.p.tokenizer.encode(s,add_special_tokens=False)
    ids=[encode(c)[0] for c in LABELS]
    require(len(encode(BOX))==1)
    box=encode(BOX)[0]
    for p in ps:
        require(p.count("<|begin_of_image|>")==3 and "<think></think>" in p)
        require(encode(p+BOX)==encode(p)+[box])
        for end in ("",BOX):
            require(all(encode(p+end+c)==encode(p+end)+[i] for c,i in zip(LABELS,ids)))
    codes={k:sha(Path(__file__).with_name(k+".py").read_bytes())
           for k in ("entity_glm","entity_kind","evidence_glm")}
    meta=dict(archive=sha(archive.read_bytes()),tokens=ids,box=box,code=codes,prompts=[sha(p.encode()) for p in ps])
    state=read(out) if out.exists() else dict(meta=meta,model=e.meta,rows={},logs=[])
    require(state["meta"]==meta)
    for k in ("gpu","attention","template","config","model","torch","transformers"):
        require(e.meta[k]==state["model"][k])
    e.p.tokenizer.padding_side="left"
    with torch.inference_mode():
        for mode in MODES:
            groups={}
            for h,r in jobs.items():
                groups.setdefault(h if mode=="point" else tuple(r["frames"]),[]).append(h)
            todo=[v for v in groups.values() if mode not in state["rows"].get(v[0],{})]
            for start in range(0,len(todo),batch):
                block=todo[start:start+batch]
                images=[]
                for g in block:
                    images.extend(render(jobs[g[0]],bank,mode)*2)
                torch.cuda.synchronize()
                tic=perf_counter()
                tokens=e.p(text=[p+BOX for p in ps]*len(block),images=images,return_tensors="pt",padding=True)
                tokens.pop("token_type_ids",None)
                require(tokens.image_grid_thw.tolist()==[[1,18,32],[1,18,32],[1,16,16]]*(2*len(block)))
                require(tokens.input_ids[:,-1].tolist()==[box]*(2*len(block)))
                y=e.model(**tokens.to("cuda:0"),use_cache=False,logits_to_keep=2).logits.float()
                top=y.argmax(-1).tolist()
                scores=y[:,:,ids].tolist()
                torch.cuda.synchronize()
                state["logs"].append(dict(mode=mode,n=len(block),seconds=round(perf_counter()-tic,5),
                                          visual=int((tokens.input_ids[0]==e.p.image_token_id).sum())))
                for j,g in enumerate(block):
                    for h in g:
                        state["rows"].setdefault(h,{})[mode]=dict(scores=scores[2*j:2*j+2],top=top[2*j:2*j+2])
                state["peak"]=round(torch.cuda.max_memory_allocated()/2**20)
                if start%(batch*8)==0 or start+batch>=len(todo):
                    save(out,state)
                    print(mode,start+len(block),len(todo),state["peak"],flush=True)
    require(set(state["rows"])==set(jobs) and all(set(r)==set(MODES) for r in state["rows"].values()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("model","archive","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--batch",type=int,default=2)
    run(**vars(cli.parse_args()))
