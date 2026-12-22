"""No-fit controls on the same two frames and point as GLM, with no external sensor."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from contact_anchor import skin
from contact_track import pink, require, save
from entity_glm import unpack
from reveal_cv import digest


def components(mask, size):
    import cv2
    n,l,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    ok = stats[:,4] >= size
    ok[0] = False
    return ok[l]


def near(mask):
    import cv2
    if not mask.any():
        return np.full(mask.shape,np.inf,dtype=np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)


def field(img):
    import cv2
    # Find a bright connected beam with nearby magenta fasteners. Plain desk
    # pixels are excluded by local contrast or a large region's compactness.
    rgb = np.asarray(img)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    light = ((rgb.max(2)-rgb.min(2))<62) & (gray>=126)
    contrast = gray.astype(np.float32)-cv2.blur(gray.astype(np.float32),(43,43))
    white = light & ((contrast>5)|(gray>223))
    mask = cv2.morphologyEx(white.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,lab,stats,_ = cv2.connectedComponentsWithStats(mask)
    rail = np.zeros_like(mask)
    for i,(x,y,w,h,a) in enumerate(stats[1:],1):
        if a>=360 and max(w,h)>=45 and a < 38000:
            roi = rail[y:y+h,x:x+w]
            roi[lab[y:y+h,x:x+w]==i] = 1
    fast = components(pink(rgb),38)
    hand = components(skin(rgb) & ~pink(rgb),450)
    flat = (rgb.max(2)-rgb.min(2))<42
    dark = (gray<149) & flat
    n,_,boxes,cents = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    spots = np.zeros_like(mask)
    for i,(x,y,w,h,a) in enumerate(boxes[1:],1):
        if 12<=a<=600 and 5<=max(w,h)<=37 and min(w,h)*3>=max(w,h):
            u,v = np.rint(cents[i]).astype(int)
            spots[v,u]=1
    rail=rail.astype(bool)
    fastdist = near(fast)
    hands = near(hand)
    link = cv2.dilate((rail|fast).astype(np.uint8),np.ones((13,13),np.uint8))
    n,labels,sizes,_=cv2.connectedComponentsWithStats(link)
    weights=np.bincount(labels.ravel(),weights=fast.ravel(),minlength=n)
    joined=(sizes[:,4]>=2600)&(weights>=65)
    joined[0]=False
    good=joined[labels]
    return dict(gray=gray, rail=near(rail), fast=fastdist, hand=hands,
                link=near(good), spots=np.argwhere(spots & (near(rail)<13))[:,::-1])


def landmarks(a,b):
    """Track local visual landmarks in both directions, discount static page matches."""
    import cv2
    q=cv2.goodFeaturesToTrack(b["gray"],maxCorners=500,qualityLevel=.008,minDistance=6)
    if q is None:
        return np.empty((0,2))
    pars=dict(winSize=(25,25),maxLevel=3)
    p,ok,e=cv2.calcOpticalFlowPyrLK(b["gray"],a["gray"],q,None,**pars)
    v,back,_=cv2.calcOpticalFlowPyrLK(a["gray"],b["gray"],p,None,**pars)
    delta=np.linalg.norm((v-q)[:,0],axis=1)
    ix=np.flatnonzero((ok[:,0]>0)&(back[:,0]>0)&(delta<=2)&(e[:,0]<22))
    if len(ix)<3:
        return np.empty((0,2))
    xy=q[ix,0]
    uv=p[ix,0]
    move=uv-xy
    centered=move-np.median(move,axis=0)
    out=[]
    for i,(x,y) in enumerate(np.rint(uv).astype(int)):
        if not (0<=x<560 and 0<=y<315 and a["link"][y,x]<24):
            continue
        friends=(np.linalg.norm(xy-xy[i],axis=1)<60)&(np.linalg.norm(move-move[i],axis=1)<7)
        if friends.sum()>=3 and np.linalg.norm(centered[i])>=2.5:
            out.append(xy[i])
    return np.asarray(out).reshape(-1,2)


def repeats(pts, point):
    # A chain of near-periodic dark holes within a narrow corridor.
    z=pts[np.linalg.norm(pts-point,axis=1)<92]
    for x in z:
        if np.linalg.norm(x-point)>53:
            continue
        for y in z:
            d=np.linalg.norm(y-x)
            if 14<=d<=47 and np.min(np.linalg.norm(z-(2*y-x),axis=1))<.32*d:
                return 1.
    return 0.


def cues(point,b,tracks):
    x,y=point
    def strength(name,scale):
        return float(np.exp(-.5*(b[name][y,x]/scale)**2))
    motion=float(np.exp(-.5*(np.min(np.linalg.norm(tracks-point,axis=1))/38)**2)) if len(tracks) else 0.
    rail=strength("rail",16)
    fast=strength("fast",42)
    hand=strength("hand",80)
    linked=strength("link",23)
    holes=repeats(b["spots"],point)
    center=1.-np.hypot((x-280)/280,(y-195)/180)
    beam=.40*linked+.30*rail+.20*fast+.10*holes
    cv=.78*beam+.12*hand+.10*motion
    return dict(center=float(center-.24),hand=hand-.5, pink=fast-.5, rail=rail-.5,
                beam=beam-.5, cv=cv-.5, motion=motion-.5)


def patch(pic,point):
    x,y=point
    return pic.crop((x-72,y-72,x+72,y+72))


def anchor(info):
    # Choose a hand-adjacent pink/beam reference from the operation frame alone.
    a=info
    c = a["fast"]+.60*a["rail"]+.50*a["hand"]+.08*np.hypot(*np.ogrid[-198:117,-280:280])
    return tuple(map(int,np.unravel_index(np.argmin(c),c.shape)[::-1]))


def run(archive,dest,weights=None):
    import cv2
    cv2.setNumThreads(1)
    jobs,bank=unpack(archive)
    require(bool(jobs))
    rows={}
    cache={}
    crops={}
    tic=perf_counter()
    groups={}
    for k,j in jobs.items():
        groups.setdefault(tuple(j["frames"]),[]).append(k)
    for t,(pair,ids) in enumerate(groups.items()):
        f,g=pair
        a,b=map(field,[bank[f],bank[g]])
        motion=landmarks(a,b)
        if weights and f not in cache:
            u,v=anchor(a)
            cache[f]=[f+"_"+str(i) for i in range(5)]
            for key,pt in zip(cache[f],[(u,v),(65,65),(495,65),(65,250),(495,250)]):
                crops[key]=patch(bank[f],pt)
        for k in ids:
            pt=jobs[k]["point"]
            rows[k]=cues(pt,b,motion)
            if weights:
                crops[k]=patch(bank[g],pt)
        if t%50==0:
            print(t,len(groups),flush=True)
    cost=perf_counter()-tic
    meta=dict(archive=digest(archive), code=digest(Path(__file__)),cv2=cv2.__version__,
              cv_seconds=round(cost,3))
    if weights:
        from relay_cv import resnet
        tic=perf_counter()
        meta["weights"]=digest(weights)
        meta["extractor"]=digest(Path(__file__).with_name("relay_cv.py"))
        vectors=resnet(crops,weights)
        for k,j in jobs.items():
            keys=cache[j["frames"][0]]
            s=[float(vectors[k]@vectors[item]) for item in keys]
            rows[k]["resnet"]=s[0]-max(s[1:])
            rows[k]["fusion"]=rows[k]["cv"]+.5*rows[k]["resnet"]
        meta["net_seconds"]=round(perf_counter()-tic,3)
    save(dest,dict(meta=meta,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--weights",type=Path)
    run(**vars(p.parse_args()))
