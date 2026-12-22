"""Mark body, court and ball points on an authorized local video without any model."""
import argparse
from bisect import bisect_left
import csv
from functools import lru_cache
import math
import os
from pathlib import Path
import tempfile
from track_review import COLUMNS, COURT, load

JOINTS = ("ls","rs","le","re","lw","rw","lh","rh","lk","rk","la","ra")
KEYS = ("center",) + JOINTS + tuple(sorted(COURT))


def timestamps(path,start,end,render=False):
    """Seek back to a real keyframe and discard the decoded prefix."""
    import av
    if not 0 <= start < end or not math.isfinite(end):
        raise ValueError("invalid source interval")
    with av.open(str(path)) as source:
        stream=source.streams.video[0]
        stream.codec_context.thread_count=2
        origin=stream.start_time or 0
        tb=stream.time_base
        if start:
            source.seek(origin + int(start/tb),stream=stream,any_frame=False,backward=True)
        prev=-1
        for f in source.decode(stream):
            if f.pts is None:
                raise ValueError("missing display timestamp")
            t=round(float((f.pts-origin)*tb),9)
            if t >= end:
                break
            if t < start:
                continue
            if t<=prev:
                raise ValueError("non-monotone display timestamp")
            prev=t
            yield t,(f.to_image() if render else (f.width,f.height))


class Marks:
    def __init__(self,times,out):
        if not times or any(x<0 or not math.isfinite(x) for x in times) or times!=sorted(set(times)):
            raise ValueError("invalid timestamps")
        self.times=times
        self.out=Path(out)
        self.cuts={0}
        self.points=[{} for _ in times]
        self.history=[]
        self.version=None
        if self.out.exists():
            self.version=self.out.stat().st_mtime_ns
            frames=load(self.out,require_points=False)
            if times != [f["t"] for f in frames]:
                raise ValueError("this CSV belongs to another time interval")
            # Restore original local IDs, not the anonymized replay IDs.
            with self.out.open(encoding="utf-8-sig",newline="") as f:
                prior=None
                for row in csv.DictReader(f):
                    i=bisect_left(times,float(row["t"]))
                    if row["shot"] != prior:
                        self.cuts.add(i)
                        prior=row["shot"]
                    if row["id"]!="frame":
                        self.points[i][row["id"],row["key"]]=(float(row["x"]),float(row["y"]))

    def shot(self,i):
        return sum(x<=i for x in self.cuts)

    def cut(self,i):
        if i>0:
            self.cuts.symmetric_difference_update({i})
            self.history.append((i,None,None))
            self.save()

    def point(self,i,person,key,xy):
        if key not in KEYS or not all(0<=v<=1 for v in xy):
            raise ValueError("invalid annotation")
        if not isinstance(person,int) or not 1<=person<=999:
            raise ValueError("invalid track")
        name="ball" if key=="center" else ("court" if key in COURT else f"P{person}")
        label=(name,key)
        self.history.append((i,label,self.points[i].get(label)))
        self.points[i][label]=xy
        self.save()

    def undo(self):
        if not self.history:
            return None
        i,label,old=self.history.pop()
        if label is None:
            self.cuts.symmetric_difference_update({i})
        elif old is None:
            del self.points[i][label]
        else:
            self.points[i][label]=old
        self.save()
        return i

    def save(self):
        actual=self.out.stat().st_mtime_ns if self.out.exists() else None
        if actual!=self.version:
            raise RuntimeError("CSV changed outside the marker")
        self.out.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile("w",dir=self.out.parent,delete=False,encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(COLUMNS)
            shot=0
            for i,t in enumerate(self.times):
                shot+=int(i in self.cuts)
                w.writerow((t,f"S{shot}","frame","tick","",""))
                for (who,key),(x,y) in sorted(self.points[i].items()):
                    w.writerow((t,f"S{shot}",who,key,x,y))
        os.replace(f.name,self.out)
        self.version=self.out.stat().st_mtime_ns


def run(path,start,end,out):
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk
    meta=list(timestamps(path,start,end))
    if not meta or len(set(d for t,d in meta)) != 1:
        raise ValueError("empty interval or changing dimensions")
    times=[t for t,_ in meta]
    sw,sh=meta[0][1]
    root=tk.Tk()
    root.title("逐帧点选 · 只记录实见坐标")
    w=max(1,int(min(1320,root.winfo_screenwidth()-70,sw,
                    min(735,root.winfo_screenheight()-220)*sw/sh)))
    h=max(1,round(w*sh/sw))
    marks=Marks(times,out)
    @lru_cache(maxsize=3)
    def batch(first):
        a=times[first]
        b=times[first+12] if first+12<len(times) else end
        return {t:im.resize((w,h)) for t,im in timestamps(path,a,b,True)}

    canvas=tk.Canvas(root,width=w,height=h,highlightthickness=0)
    canvas.pack()
    status=ttk.Label(root)
    status.pack()
    bar=ttk.Frame(root)
    bar.pack()
    current=0
    key=tk.StringVar(value="center")
    person=tk.StringVar(value="1")

    def show(i):
        nonlocal current
        current=max(0,min(len(times)-1,i))
        t=times[current]
        im=batch(current//12*12)[t]
        canvas.photo=ImageTk.PhotoImage(im)
        canvas.delete("all")
        canvas.create_image(0,0,image=canvas.photo,anchor="nw")
        for (name,k),(x,y) in marks.points[current].items():
            color="#ffdf48" if name=="ball" else "#41eee0"
            x,y=x*w,y*h
            canvas.create_oval(x-3,y-3,x+3,y+3,fill=color,outline="black")
            canvas.create_text(x+4,y-8,text=f"{name}.{k}",fill=color,anchor="w")
        status.config(text=f"S{marks.shot(current)}   {t:.6f} s    {current+1}/{len(times)}    "
                           f"{sw}×{sh}    帧内点数 {len(marks.points[current])}   "
                           +("镜头开始" if current in marks.cuts else ""))

    def click(e):
        if not (0<=e.x<w and 0<=e.y<h):
            return
        marks.point(current,int(person.get()),key.get(),((e.x+.5)/w,(e.y+.5)/h))
        show(current)

    def undo():
        i=marks.undo()
        if i is not None:
            show(i)

    def split():
        marks.cut(current)
        show(current)

    def step(d):
        show(current+d)

    ttk.Label(bar,text="局部人物").pack(side="left")
    ttk.Spinbox(bar,from_=1,to=999,textvariable=person,width=4,state="readonly").pack(side="left")
    ttk.Label(bar,text="关节或球").pack(side="left")
    ttk.Combobox(bar,values=KEYS,textvariable=key,width=11,state="readonly").pack(side="left")
    for title,cmd in (("上一帧",lambda:step(-1)),("下一帧",lambda:step(1)),
                      ("切镜分界",split),("撤销",undo)):
        ttk.Button(bar,text=title,command=cmd).pack(side="left")
    ttk.Label(root,text="← → 逐帧   英文逗号与句号跳 10 帧   Ctrl+Z 撤销   点击自动保存   center 为球心").pack()
    root.bind("<Left>",lambda e:step(-1))
    root.bind("<Right>",lambda e:step(1))
    root.bind("<comma>",lambda e:step(-10))
    root.bind("<period>",lambda e:step(10))
    root.bind("<Control-z>",lambda e:undo())
    canvas.bind("<Button-1>",click)
    show(0)
    root.mainloop()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("start",type=float)
    parser.add_argument("end",type=float)
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    if a.out.suffix.lower()!=".csv" or a.video.resolve()==a.out.resolve():
        parser.error("output must be a separate CSV file")
    if a.out.exists() and not a.resume:
        parser.error("choose another file or explicitly resume the same source and interval")
    run(a.video,a.start,a.end,a.out)


if __name__=="__main__":
    main()
