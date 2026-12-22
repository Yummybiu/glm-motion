"""Exploratory structural baseline. Fixed local contrast, holes, magenta plastic and hand proximity."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from contact_track import save
from contact_anchor import skin
from entity_cv import near, components
from entity_glm import unpack
from reveal_cv import digest


def describe(pic):
    import cv2
    x = np.array(pic)
    r,g,b = x.astype(float).transpose(2,0,1)
    magenta = components((r-g>45)&(b-g>20)&(r>82)&(r<242),45)
    gray = cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    hand = components(skin(x) & ~magenta,520)
    # Allow warm highlights. Avoid joining the entire desk when it is nearly white.
    white = (gray>134)&(x.max(-1)-x.min(-1)<64)
    edges=cv2.Canny(gray,42,92)>0
    near_edge=near(edges)<6
    rim=white&near_edge
    d=near(magenta)
    # Look for compact darker interiors protected by a white rim.
    shade = (cv2.blur(gray,(29,29)).astype(float)-gray>22)&(gray<163)&~hand
    cs,_ = cv2.findContours(shade.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    holes = []
    for contour in cs:
        x0,y0,w,h = cv2.boundingRect(contour)
        if not (6<=max(w,h)<=41 and min(w,h)*3>=max(w,h) and cv2.contourArea(contour)>26):
            continue
        rect=np.s_[max(y0-5,0):y0+h+5,max(x0-5,0):x0+w+5]
        if rim[rect].mean()>.18:
            holes.append([x0+w/2,y0+h/2])
    return d,near(hand),rim,gray,magenta,np.array(holes).reshape(-1,2)


def local(desc,xy):
    import cv2
    d,hand,rim,gray,magenta,holes=desc
    x,y=xy
    Y,X=np.ogrid[-y:315-y,-x:560-x]
    radius=X*X+Y*Y
    crop=radius<57**2
    border=float(rim[crop].mean())
    area=int((magenta&crop).sum())
    nearby=int((np.linalg.norm(holes-xy,axis=1)<79).sum())
    # Longitudinal support by light beam edges through the neighbourhood.
    r = rim[max(y-70,0):y+71,max(x-70,0):x+71]
    hits=cv2.HoughLinesP(r.astype(np.uint8),1,np.pi/90,36,minLineLength=50,maxLineGap=9)
    beam=0 if hits is None else min(1., len(hits)/10.)
    pink=np.exp(-.5*(float(d[y,x])/45.)**2)
    contact=np.exp(-.5*(float(hand[y,x])/82.)**2)
    location=np.exp(-.5*(((x-280)/184)**2+((y-207)/111)**2))
    structure=.28*min(border/.20,1.)+.14*beam+.22*min(nearby/3.,1.)+.20*pink+.16*min(area/260.,1.)
    return dict(structure=float(structure-.50),
                shape=float(.72*structure+.13*contact+.15*location-.50))


def run(archive,out):
    import cv2
    cv2.setNumThreads(1)
    jobs, bank=unpack(archive)
    tic=perf_counter()
    scores={}
    grouped={}
    for h,j in jobs.items():
        grouped.setdefault(j["frames"][1],[]).append(h)
    for k,ids in grouped.items():
        feat=describe(bank[k])
        for h in ids:
            scores[h]=local(feat,jobs[h]["point"])
    save(out,dict(meta=dict(code=digest(Path(__file__)),archive=digest(archive),
                            cv2=cv2.__version__,seconds=round(perf_counter()-tic,3)),rows=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
