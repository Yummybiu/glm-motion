"""Visible support surface and wrist context at a fixed instant."""
import math
import numpy as np


def support_boxes(hands,width,height):
    """Two competing square regions. All coordinates refer to the unscaled source."""
    if (type(width) is not int or type(height) is not int or height<32 or width<height
            or type(hands) is not dict or not hands or set(hands)-{'0','1'}):
        raise ValueError('expected wrist locations in a landscape frame')
    boxes=[]
    for arm in hands.values():
        b=arm.get('box') if type(arm) is dict else None
        if type(b) not in (tuple,list) or len(b)!=4 or any(type(t) is not int for t in b):
            raise ValueError('missing wrist box')
        a,t,c,d=b
        if not (0<=a<c<=width and 0<=t<d<=height and c-a==d-t):
            raise ValueError('invalid wrist box')
        boxes.append(b)
    x=sum((a+c)/2 for a,_,c,_ in boxes)/len(boxes)
    def clip(v,lo,hi):return max(lo,min(hi,round(v)))
    left=clip(x-height/2,0,width-height)
    wide=(left,0,left+height,height)
    a=min(box[0]for box in boxes)
    t=min(box[1]for box in boxes)
    c=max(box[2]for box in boxes)
    d=max(box[3]for box in boxes)
    n=min(height,max(448,math.ceil(max(c-a,d-t)*1.4)))
    if max(c-a,d-t)>n:
        return wide,wide
    # Position the wrist centroid roughly one third of the way down.
    # Clamp so that the original wrist rectangles remain inside.
    left=clip(x-n/2,max(0,c-n),min(a,width-n))
    top=clip((t+d)/2-n/3,max(0,d-n),min(t,height-n))
    return wide,(left,top,left+n,top+n)


def contexts(bgr,hands):
    import cv2
    if (not isinstance(bgr,np.ndarray) or bgr.dtype!=np.uint8
            or bgr.ndim!=3 or bgr.shape[2]!=3):
        raise ValueError('uint8 BGR frame required')
    h,w=bgr.shape[:2]
    boxes=support_boxes(hands,w,h)
    def make(box):
        x,y,u,v=box
        return cv2.resize(bgr[y:v,x:u,::-1],(280,280),
                          interpolation=cv2.INTER_AREA if u-x>=280 else cv2.INTER_LINEAR)
    return tuple((box,make(box))for box in boxes)
