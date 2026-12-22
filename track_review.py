"""An offline geometry-only replay for human video audits. No model or video required."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

COLUMNS = ("t", "shot", "id", "key", "x", "y")
EDGES = [("ls","rs"),("lh","rh"),("ls","lh"),("rs","rh")]
for side in "lr":
    EDGES.extend((side+a, side+b) for a,b in ("se","ew","hk","ka"))
BODY = {joint for edge in EDGES for joint in edge}
COURT = {"net_l","net_r","floor_l","floor_r","top_l","top_r"}
STATIC = {"ball":{"center"}, "court":COURT}


def geometric_view(rows, *, require_points=True):
    """Remove even internal track names. Break associations between shots."""
    shots = []
    names = {}
    prev = -1
    frames = []
    for line,row in enumerate(rows,2):
        if set(row) != set(COLUMNS) or any(v is None for v in row.values()):
            raise ValueError(f"bad columns at row {line}")
        t = float(row["t"])
        shot,tid,key = row["shot"],row["id"],row["key"]
        if not math.isfinite(t) or t < prev or t < 0:
            raise ValueError(f"non-monotone timestamps at row {line}")
        if not re.fullmatch(r"S[1-9]\d*",shot):
            raise ValueError(f"invalid shot at row {line}")
        if not shots or shot != shots[-1]:
            if shot in shots or t == prev:
                raise ValueError("a shot cannot resume or overlap")
            shots.append(shot)
            names = {}
        if prev != t:
            frames.append({"t":t,"s":len(shots),"p":{}})
            prev=t
        if tid == "frame" and key == "tick" and row["x"] == row["y"] == "":
            continue
        if tid not in STATIC and not re.fullmatch(r"P[1-9]\d*",tid):
            raise ValueError(f"invalid track id at row {line}")
        if key not in STATIC.get(tid,BODY):
            raise ValueError(f"unknown point at row {line}")
        x,y = float(row["x"]),float(row["y"])
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"outside unit square at row {line}")
        if tid in STATIC:
            name=tid
        else:
            name=names.setdefault(tid,f"S{len(shots)}P{len(names)+1}")
        points=frames[-1]["p"].setdefault(name,{})
        if key in points:
            raise ValueError(f"duplicate point at row {line}")
        points[key]=[x,y]
    if not frames or (require_points and not any(f["p"] for f in frames)):
        raise ValueError("no observations")
    return frames


def load(path, *, require_points=True):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        r=csv.DictReader(f)
        if r.fieldnames != list(COLUMNS):
            raise ValueError("use the exact columns t,shot,id,key,x,y")
        return geometric_view(r,require_points=require_points)


def render(rows, aspect=16/9):
    frames=geometric_view(rows)
    return page(frames,aspect)


def page(frames,aspect):
    if not .2 <= aspect <= 6:
        raise ValueError("invalid source aspect ratio")
    payload=json.dumps([frames,EDGES,aspect],allow_nan=False,separators=(",",":"))
    return TEMPLATE.replace("__OBSERVATIONS__",payload.replace("<",r"\u003c"))


TEMPLATE="""<!doctype html><html lang=zh-CN><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<meta http-equiv=Content-Security-Policy content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>匿名姿态与球路复核</title>
<style>
body{background:#101929;color:#eff5ff;font:16px system-ui;margin:2vh auto;width:min(94vw,1150px)}
header,footer{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:14px 0}
b{margin-right:auto}output{font:17px monospace;font-variant-numeric:tabular-nums}
canvas{display:block;width:100%;max-height:72vh;object-fit:contain;margin:0 auto}
button{border-radius:6px;padding:7px 13px;font:inherit;cursor:pointer;border:1px solid #60758e;background:#1c3048;color:white}
input{flex:auto;accent-color:#45dad8;min-width:128px}small{color:#bed0e0}
</style><header><b>匿名姿态与球路复核</b><output></output></header>
<canvas></canvas>
<footer><button id=left>上一帧</button><button id=run>播放</button><button id=right>下一帧</button>
<input type=range min=0 value=0 step=1 aria-label=采样帧>
<select aria-label=播放速度><option value=0.25>0.25×</option><option value=0.5>0.5×</option><option value=1 selected>1×</option></select></footer>
<small>← → 逐帧查看，空格播放。黄色为球。每次切镜后重新编号。空缺代表未标或不可见，点间不插值。</small>
<script>
const [F,E,A]=__OBSERVATIONS__;
const $=s=>document.querySelector(s), c=$('canvas'), g=c.getContext('2d');
const w=c.width=1440,h=c.height=Math.round(w/A), bar=$('input'), play=$('#run');
bar.max=F.length-1;
let i=0,timer=null;
function line(p,q,col,wide=3){
 if(!p||!q)return;
 g.beginPath();g.lineWidth=wide;g.strokeStyle=col;g.moveTo(w*p[0],h*p[1]);g.lineTo(w*q[0],h*q[1]);g.stroke()
}
function dot(p,col,r){
 g.beginPath();g.fillStyle=col;g.arc(w*p[0],h*p[1],r,0,2*Math.PI);g.fill()
}
function show(k){
 i=Math.max(0,Math.min(k,F.length-1));bar.value=i;
 const f=F[i],p=f.p,d=p.court||{};
 g.fillStyle='#07111f';g.fillRect(0,0,w,h);
 for(const k of ['net','floor','top'])line(d[k+'_l'],d[k+'_r'],'#8493a9',2);
 for(const point of Object.values(d))dot(point,'#8493a9',3);
 for(const [id,j] of Object.entries(p)){
  if(id==='ball'||id==='court')continue;
  const color='hsl('+((Number(id.split('P')[1])*137+36)%360)+' 72% 70%)';
  for(const [a,b] of E)line(j[a],j[b],color,4);
  const points=Object.values(j);for(const q of points)dot(q,color,5);
  const x=points.reduce((a,v)=>a+v[0],0)/points.length*w;
  const y=Math.min(...points.map(v=>v[1]))*h;
  g.textAlign='center';g.font='bold 18px monospace';g.fillStyle=color;
  g.fillText(id,Math.max(34,Math.min(w-34,x)),Math.max(18,y-13));
 }
 if(p.ball)dot(p.ball.center,'#ffe066',8);
 $('output').textContent='S'+f.s+'   '+f.t.toFixed(3)+' s   '+(i+1)+' / '+F.length;
}
function stop(){clearTimeout(timer);timer=null;play.textContent='播放'}
function advance(){
 if(i>=F.length-1){stop();return}
 const delay=1000*(F[i+1].t-F[i].t)/Number($('select').value);
 timer=setTimeout(()=>{show(i+1);advance()},delay)
}
function step(k){stop();show(k)}
play.onclick=()=>{if(timer!==null){stop();return}if(i===F.length-1)show(0);play.textContent='暂停';advance()};
$('#left').onclick=()=>step(i-1);$('#right').onclick=()=>step(i+1);bar.oninput=()=>step(Number(bar.value));
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT')return;
 if(e.code==='ArrowLeft'||e.code==='ArrowRight'){e.preventDefault();step(i+(e.code==='ArrowLeft'?-1:1))}
 if(e.code==='Space'){e.preventDefault();play.click()}
});
show(0)
</script></html>"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("points",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--aspect",type=float,default=16/9,help="source width divided by height")
    args=p.parse_args()
    if not .2 <= args.aspect <= 6:
        p.error("invalid source aspect ratio")
    frames=load(args.points)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf-8") as f:
        f.write(page(frames,args.aspect))
    print(f"{len(frames)} sampled timestamps across {frames[-1]['s']} shots")


if __name__ == "__main__":
    main()
