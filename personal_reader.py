"""Bind a personal-search check to one picture, a claim and its four answer rows.

The controller can replay a cached observation, or use a local GLM-4.6V-Flash.
Each question is independent; the only shared state is visual embeddings.
"""
from __future__ import annotations

from action_or_edge import Request
from claim_reader import key,template
from relation_choice import ask
from request_journal import signature,dumps
from wrist_pair import INTRO,BINARY,REQUESTS


def questions(claim,task):
    Request(0,claim,task)
    def pair(role,text):
        for j,suffix in enumerate(BINARY):
            yield role+'0'+str(j),INTRO+'只判断这张照片。以下说法成立吗？'+text+suffix+'看不清选否。只输出一个字母。'
    empty='能清楚看见两只手都没有抓着训练哑铃或哑铃杆。拿手机或碰头也要看清另一只手。任一只手的握持情况无法确认，就不能说成立。'
    extra=pair('empty',empty) if task=='grip' else template(claim,'binary')
    return tuple(pair('hold',REQUESTS['hold']))+tuple(extra)


def _sha(s):
    return type(s) is str and len(s)==64 and all(c in '0123456789abcdef' for c in s)


def _id(s):
    return type(s) is str and bool(s.strip())


def capture(producer,pixels,claim,task,rows):
    """Build a question-specific record from a trusted source."""
    if not _id(producer) or not _sha(pixels):
        raise ValueError('missing model revision or image digest')
    req=Request(0,claim,task)
    req.accept(rows)
    body=dict(schema='four-row-v1',model=producer,picture=pixels,claim=claim,
              task=task,prompts=signature(questions(claim,task)),rows=[list(r)for r in rows])
    return dict(body=body,checksum=signature(body))


def unpack(producer,pixels,claim,task,record):
    if (type(record) is not dict or type(record.get('body')) is not dict or
        type(record['body'].get('rows')) is not list):
        raise ValueError('missing model response')
    rows=record['body']['rows']
    fresh=capture(producer,pixels,claim,task,rows)
    if dumps(fresh)!=dumps(record):
        raise ValueError('different view, request or model')
    return fresh['body']['rows']


class Reader:
    def __init__(self,model,processor,revision,*,check=False):
        if not _id(revision) or type(check) is not bool:
            raise ValueError('model revision and verification flag required')
        self.model=model
        self.processor=processor
        self.revision=revision
        self.check=check
        self.cost=[]

    def __call__(self,rgb,claim,task):
        img=key(rgb)
        prompts=questions(claim,task)
        rows,cost=ask(self.model,self.processor,rgb,prompts,check=self.check)
        record=capture(self.revision,img,claim,task,rows)
        if key(rgb)!=img or cost['prompts']!=record['body']['prompts'] or cost['rows']!=4:
            raise ValueError('picture or questions changed')
        self.cost.append(dict(cost,checksum=record['checksum']))
        return record
