"""Extra dense optical flow baseline. Use exactly the two given views, no intermediate frames."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from motion_pool import check, digest, load, write
from wrist_tools import distances, margins, read_pair


def sample(flow, points):
    # HWC flow in pixels. The observed prior wrist is near the center of a small patch.
    out=[]
    for x,y in points:
        i,j=round(x),round(y)
        out.append(np.median(flow[max(j-2,0):j+3,max(i-2,0):i+3].reshape(-1,2),axis=0))
    return np.asarray(out)


def run(work,weights):
    import torch
    from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
    from torchvision.transforms.functional import pil_to_tensor
    torch.set_num_threads(2)
    check(digest(weights).startswith("01064c6d"))
    model=raft_small(weights=None).eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    tf=Raft_Small_Weights.C_T_V2.transforms()
    write(work/"dense_meta.json",dict(code=digest(Path(__file__)),weights=digest(weights),
          inputs=digest(work/"tasks.json")),True)
    start=perf_counter()
    with torch.inference_mode():
        for i,(key,q) in enumerate(load(work/"tasks.json").items()):
            path=work/"dense"/(key+".json")
            if path.exists():
                continue
            frames=read_pair(work,q)
            a,b=tf(*(pil_to_tensor(im).unsqueeze(0) for im in frames))
            t=perf_counter()
            y=model(a,b,num_flow_updates=12)[-1][0].permute(1,2,0).numpy()
            check(y.shape==(392,392,2) and np.isfinite(y).all())
            old=np.asarray(q["prior"])[:,3]
            nxt=old+sample(y,old)
            out=dict(raft=margins(-distances(nxt,q["candidates"])),tracked=nxt.tolist(),
                     seconds=perf_counter()-t)
            write(path,out,True)
            if i%12==0 or i==95:
                print(i+1,round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","weights"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
