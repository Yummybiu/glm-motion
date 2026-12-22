"""Counterfactual reference controls on the same anonymous three pictures."""
import argparse
from pathlib import Path
from time import perf_counter
from motion_pair import histogram,match
from motion_pool import check,digest,load,write
from motion_review import donors,inputs,unpack
from relay_cv import resnet


def run(folders,weights):
    images={}
    ids={}
    for f in folders:
        pairs=load(f/"pairs.json")
        check(pairs["meta"]["weights"]==digest(weights))
        jobs,bank=unpack(f/"review.zip")
        for job,pics in jobs.items():
            for name,pic in zip(pics,inputs(jobs,bank,job,False,"real")):
                images[name]=pic
            images["gray"]=inputs(jobs,bank,job,False,"gray")[0]
        ids[f]=jobs
    print(len(images),"crops",flush=True)
    tic=perf_counter()
    hist={k:histogram(v) for k,v in images.items()}
    vec=resnet(images,weights)
    print("timing",round(perf_counter()-tic,2),flush=True)
    for f,jobs in ids.items():
        pairs=load(f/"pairs.json")
        d=donors(jobs)
        out={}
        for k,r in pairs["rows"].items():
            h=r["job"]
            a,b,c=r["ids"]
            check(jobs[h]==[a]+[[b,c][i] for i in r["order"]])
            out[k]={}
            for name,feat in (("resnet",vec),("color",hist)):
                m0,m1=match([a,b,c],feat)
                check(abs(m0-r[name][0])<1.e-4 and abs(m1-r[name][1+r["competitor"]])<1.e-4)
                for mode,ref in (("gray","gray"),("donor",jobs[d[h]][0])):
                    x,y=match([ref,b,c],feat)
                    out[k][name+"_"+mode]=y-x
        write(f/"appearance.json",dict(pair=digest(f/"pairs.json"),code=digest(Path(__file__)),rows=out),True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("folders",nargs="+",type=Path)
    run(**vars(p.parse_args()))
