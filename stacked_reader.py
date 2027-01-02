"""Independent GLM-4.6V-Flash questions on the same RGB view in one prefill.

A worker holds only immutable question templates. No projected image or
language state is carried over to a different question or request.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from glm_visual_bank import BankReader,prompt_text
from personal_reader import capture,key,questions
from wrist_index import ASK
from wrist_reader import Bill,WristReader


@dataclass(frozen=True)
class Rows:
    real: int
    padded: int
    prompts: int
    pictures: int
    vision: int
    native: int
    mismatched: int
    flipped: int
    max_error: float


def _format(p, q):
    chat=[dict(role='user',content=[dict(type='image'),dict(type='text',text=q)])]
    return p.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,
                                 enable_thinking=False)+'<|begin_of_box|>'


def regroup(rows,prompts,pictures):
    """Prompt-major layout to picture-major layout. Preserve both A and B."""
    if (type(prompts) is not int or type(pictures) is not int or
            prompts<=0 or pictures<=0 or len(rows)!=prompts*pictures):
        raise ValueError('incomplete group')
    out=[[]for _ in range(pictures)]
    for i,r in enumerate(rows):
        if (type(r) not in (tuple,list) or len(r)!=3 or
            any(type(v) not in (int,float) or not isfinite(v) for v in r)
            or type(r[2]) is not int or r[2]<0 or
            r[2]==32 and r[0]<r[1] or r[2]==33 and r[1]<r[0]):
            raise ValueError('bad option scores')
        out[i%pictures].append(list(r))
    return out


class Stacked:
    """One CUDA worker and a fixed set of service templates.

    Verification also computes the full multimodal native batch with the
    pictures repeated. Its image batch shape differs. Record drift separately.
    """
    def __init__(self,reader,check=False):
        if not isinstance(reader,BankReader) or type(check) is not bool:
            raise ValueError('expected a GLM reader and a boolean check flag')
        self.reader=reader
        if reader.processor.tokenizer.padding_side!='left':
            raise ValueError('left padding required')
        self.check=check
        self.templates={}
        self.bills=[]

    def _layout(self,side,n,texts):
        from PIL import Image
        b=self.reader
        count=n*len(texts)
        prompts=[s for s in texts for _ in range(n)]
        x=b.processor(text=prompts,images=[Image.new('RGB',(side,side))]*count,
                      padding=True,return_tensors='pt').to(b.device)
        ids=x.input_ids
        attn=x.attention_mask
        nv=(side//28)**2
        if (x.image_grid_thw.tolist()!=[[1,side//14,side//14]]*count or
                (ids==b.processor.image_token_id).sum(-1).tolist()!=[nv]*count or
                ids[:,-1].tolist()!=[151361]*count or
                attn[:,-1].tolist()!=[1]*count or (attn[:,:-1]>attn[:,1:]).any()):
            raise ValueError('unexpected image, answer position or padding')
        net=b.model.model
        pos=net.get_rope_index(ids,image_grid_thw=x.image_grid_thw,
                attention_mask=attn,mm_token_type_ids=x.mm_token_type_ids)[0]
        emb=net.get_input_embeddings()(ids)
        mask=net.get_placeholder_mask(ids,emb)[0]
        if (mask.expand_as(emb).sum().item()!=count*nv*4096 or emb.dtype!=b.torch.bfloat16):
            raise ValueError('unexpected number of placeholders or dtype')
        return ids,attn,pos,emb,mask,int(attn.sum().item())

    def _apply(self,photos,side,texts):
        b=self.reader
        torch=b.torch
        n=len(photos)
        if side==112:
            _,tokens=b.encode(photos,side)
        else:
            if len(photos)!=1 or photos[0].size!=(280,280) or photos[0].mode!='RGB':
                raise ValueError('expected one high resolution RGB frame')
            x=b.processor.image_processor(images=list(photos),return_tensors='pt').to(b.device)
            if x.image_grid_thw.tolist()!=[[1,20,20]]:
                raise ValueError('unexpected image processing')
            z=b.model.model.get_image_features(x.pixel_values,x.image_grid_thw,return_dict=True)
            tokens=torch.stack(tuple(z.pooler_output))
        if tokens.dtype!=torch.bfloat16 or tuple(tokens.shape)!=(n,(side//28)**2,4096):
            raise ValueError('unexpected vision features')
        tag=side,n,texts
        if tag not in self.templates:
            self.templates[tag]=self._layout(side,n,texts)
        ids,attn,pos,emb,mask,real=self.templates[tag]
        src=tokens.repeat(len(texts),1,1)
        packed=emb.masked_scatter(mask,src)
        logits=b.model(inputs_embeds=packed,attention_mask=attn,position_ids=pos,
                       use_cache=False,logits_to_keep=2).logits[:,-1].float()
        if not torch.isfinite(logits).all():
            raise ValueError('nonfinite model output')
        top=logits.argmax(-1)
        ab=logits[:,32:34]
        mismatched=flipped=0
        error=0.
        if self.check:
            x=b.processor(text=[t for t in texts for _ in range(n)],images=list(photos)*len(texts),
                          padding=True,return_tensors='pt').to(b.device)
            if not torch.equal(x.input_ids,ids) or not torch.equal(x.attention_mask,attn):
                raise ValueError('cached and live template mismatch')
            # Isolate visual-batch changes from language-batch changes.
            ref=b.model(**x,use_cache=False,logits_to_keep=2).logits[:,-1].float()
            if not torch.isfinite(ref).all():
                raise ValueError('nonfinite reference output')
            gap=(ref[:,32:34]-ab).abs()
            mismatched=int((gap>0).any(-1).sum())
            flipped=int((ref.argmax(-1)!=top).sum())
            error=float(gap.max())
            if mismatched or flipped:
                actual=b.model.model.get_image_features(x.pixel_values,x.image_grid_thw,return_dict=True)
                probe=torch.stack(tuple(actual.pooler_output))
                if torch.equal(probe,src):
                    raise ValueError('native logits changed on identical visual tokens')
                restored=b.model(inputs_embeds=emb.masked_scatter(mask,probe),attention_mask=attn,
                    position_ids=pos,use_cache=False,logits_to_keep=2).logits[:,-1].float()
                if not torch.equal(restored,ref):
                    raise ValueError('mismatch cannot be explained by visual batch')
        bill=Rows(real,ids.numel(),len(texts),n,tokens.shape[1]*n,
                  ids.shape[0] if self.check else 0,mismatched,flipped,error)
        x=regroup([[a,v,w]for (a,v),w in zip(ab.tolist(),top.tolist())],len(texts),n)
        self.bills.append(bill)
        return x,bill

    def read(self,photos,side,texts):
        if (type(side) is not int or side not in (112,280)
                or not 1<=len(photos)<= (16 if side==112 else 1)
                or type(texts) is not tuple or len(texts)!=(2 if side==112 else 4)
                or any(type(t) is not str or not t.endswith('<|begin_of_box|>') for t in texts)
                or len(set(texts))!=len(texts) or self.reader.model.training):
            raise ValueError('invalid stacked batch')
        with self.reader.torch.inference_mode():
            return self._apply(photos,side,texts)


class Low(WristReader):
    def __init__(self,model,processor,revision,lookup,*,check=False):
        super().__init__(model,processor,revision,lookup,check=check)
        self.engine=Stacked(self.reader,check)

    def _chunk(self,keys,claim):
        from PIL import Image
        photos=[]
        for k,t in keys:
            rgb=self.lookup(k,t)
            if (not isinstance(rgb,(tuple,list)) or len(rgb)!=2 or
                    not all(isinstance(z,np.ndarray) and z.dtype==np.uint8
                            and z.shape==(112,112,3)for z in rgb)):
                raise ValueError('two RGB wrists required at each low-res address')
            photos.extend(Image.fromarray(z)for z in rgb)
        texts=tuple(prompt_text(self.reader.processor,ASK[claim],flip)for flip in (False,True))
        rows,bill=self.engine.read(photos,112,texts)
        invalid=sum(r[2] not in (32,33) for p in rows for r in p)
        tied=sum(r[0]==r[1] for p in rows for r in p)
        self.cost.append(Bill(len(keys),len(photos),2*len(photos),bill.real,bill.vision,
                            bill.native,bill.real if self.check else 0,invalid,tied))
        return [(k,t,rows[2*i:2*i+2])for i,(k,t)in enumerate(keys)]


class High:
    def __init__(self,model,processor,revision,*,check=False):
        self.engine=Stacked(BankReader(model,processor,revision),check)
        self.cost=[]
        self.revision=revision

    def __call__(self,rgb,claim,task):
        from PIL import Image
        sig=key(rgb)
        texts=tuple(_format(self.engine.reader.processor,text)for _,text in questions(claim,task))
        (rows,),bill=self.engine.read([Image.fromarray(rgb)],280,texts)
        rec=capture(self.revision,sig,claim,task,rows)
        if key(rgb)!=sig:
            raise ValueError('pixels changed during query')
        self.cost.append(dict(images=1,vision=100,rows=4,input_tokens=bill.real,
                 prompts=rec['body']['prompts'],native_rows=bill.native,
                 native_tokens=bill.real if self.engine.check else 0,checksum=rec['checksum']))
        return rec
