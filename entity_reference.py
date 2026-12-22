"""Run reference interventions with identically ordered, marked GLM inputs. No labels."""
import argparse
from pathlib import Path
from time import perf_counter

from contact_track import read, require, save
from entity_glm import BOX, render, unpack
from entity_kind import LABELS, prompt
from evidence_glm import Engine, sha

MODES=("repeat","self","donor")


def digest(path):
    return sha(path.read_bytes())


def swap(row, mode, mapping):
    a,b=row["frames"]
    require(mode in MODES)
    if mode=="self":
        a=b
    elif mode=="donor":
        a=mapping[a]
    return dict(frames=[a,b],point=row["point"])


def metadata(archive,refs):
    files=("entity_glm","entity_kind","evidence_glm","entity_reference")
    return dict(code={n:digest(Path(__file__).with_name(n+".py")) for n in files},
                archive=digest(archive),refs=digest(refs))


def run(model,archive,refs,out,batch=2):
    jobs,bank=unpack(archive)
    mapping=read(refs)
    centers={j["frames"][0] for j in jobs.values()}
    require(set(mapping)==centers and all(a!=b and b in centers for a,b in mapping.items()))
    e=Engine(model)
    torch=e.t
    ps=[prompt(e.p,rev) for rev in (False,True)]
    def encode(s):
        return e.p.tokenizer.encode(s,add_special_tokens=False)
    ids=[encode(c)[0] for c in LABELS]
    box,=encode(BOX)
    for p in ps:
        require(encode(p+BOX)==encode(p)+[box])
        require(all(encode(p+BOX+c)==encode(p+BOX)+[i] for c,i in zip(LABELS,ids)))
    meta=dict(**metadata(archive,refs),tokens=ids,box=box,prompts=[sha(p.encode()) for p in ps],batch=batch)
    state=read(out) if out.exists() else dict(meta=meta,model=e.meta,rows={},logs=[])
    require(meta==state["meta"])
    for k in ("gpu","attention","template","config","model","torch","transformers"):
        require(e.meta[k]==state["model"][k])
    e.p.tokenizer.padding_side="left"
    with torch.inference_mode():
        for mode in MODES:
            for start in range(0,len(jobs),batch):
                block=list(jobs)[start:start+batch]
                if all(mode in state["rows"].get(k,{}) for k in block):
                    continue
                require(not any(mode in state["rows"].get(k,{}) for k in block))
                images=[]
                for key in block:
                    images.extend(render(swap(jobs[key],mode,mapping),bank,"point")*2)
                torch.cuda.synchronize()
                tic=perf_counter()
                t=e.p(text=[p+BOX for p in ps]*len(block),images=images,return_tensors="pt",padding=True)
                t.pop("token_type_ids",None)
                require(t.image_grid_thw.tolist()==[[1,18,32],[1,18,32],[1,16,16]]*(2*len(block)))
                require(t.input_ids[:,-1].tolist()==[box]*(2*len(block)))
                y=e.model(**t.to("cuda:0"),use_cache=False,logits_to_keep=2).logits.float()
                top=y.argmax(-1).tolist()
                scores=y[:,:,ids].tolist()
                torch.cuda.synchronize()
                state["logs"].append(dict(mode=mode,n=len(block),seconds=round(perf_counter()-tic,5),
                                          visual=int((t.input_ids[0]==e.p.image_token_id).sum())))
                for j,k in enumerate(block):
                    state["rows"].setdefault(k,{})[mode]=dict(scores=scores[2*j:2*j+2],top=top[2*j:2*j+2])
                state["peak"]=round(torch.cuda.max_memory_allocated()/2**20)
                if start%(batch*8)==0 or start+batch>=len(jobs):
                    save(out,state)
                    print(mode,start+len(block),len(jobs),state["peak"],flush=True)
    require(set(state["rows"])==set(jobs) and all(set(r)==set(MODES) for r in state["rows"].values()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("model","archive","refs","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--batch",type=int,default=2)
    run(**vars(cli.parse_args()))
