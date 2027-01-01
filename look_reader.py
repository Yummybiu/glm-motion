"""Read a paid 280-pixel GLM-4.6V-Flash crop, on demand, with an explicit ledger.

The single, grouped and prefix execution paths have different numerical
schedules. They must be validated independently. No attention state
is copied between different images or different prefix token sequences.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import re
import numpy as np

from contact_check import questions, margins
from episode_video import digest
from region_index import requests, aligned, read_views
from request_journal import signature


def _pixel(picture):
    if (not isinstance(picture,np.ndarray) or picture.shape!=(280,280,3)
            or picture.dtype!=np.uint8):
        raise ValueError('expected one 280x280 RGB uint8 frame')
    return sha256(picture.tobytes()).hexdigest()


def common_prefix(rows):
    if not rows or any(not row for row in rows):
        raise ValueError('empty prompt')
    return next((i for i,seq in enumerate(zip(*rows)) if len(set(seq))>1),
                min(map(len,rows)))


def _template(processor, question):
    msg = [dict(role='user',content=[dict(type='image'),dict(type='text',text=question)])]
    text = processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,
                                         enable_thinking=False)
    return text+'<|begin_of_box|>'


def _columns(y,torch):
    if not torch.isfinite(y).all():
        raise ValueError('nonfinite GLM logits')
    return torch.cat((y[:,32:37],y.argmax(-1,keepdim=True).float()),1)


@dataclass
class _Batch:
    text: list
    tokens: object
    pos: object
    mask: object
    embeddings: object
    attention: object


class Decoder:
    """One local model and processor per device. Use serially, in eval mode."""
    def __init__(self,model,processor,producer,*,mode='single'):
        import torch
        if not isinstance(producer,str) or not re.fullmatch('[a-f0-9]{64}',producer):
            raise ValueError('supply the hash from glm_visual_bank.bind')
        param = next(model.parameters())
        if (mode not in ('single','grouped','prefix') or model.training
                or param.device.type!='cuda' or param.dtype!=torch.bfloat16
                or [processor.tokenizer.encode(a,add_special_tokens=False) for a in
                    [*'ABCDE','<|begin_of_box|>']]!=[[32],[33],[34],[35],[36],[151361]]):
            raise ValueError('CUDA BF16 GLM evaluation and the expected vocabulary are required')
        self.model, self.proc, self.device, self.mode = model, processor, param.device, mode
        self.torch = torch
        self.cards = {'rank':list(requests()), **{c:list(questions((c,))) for c in 'ABCD'}}
        self.templates = {}
        for tag,group in self.cards.items():
            text = [_template(processor,q) for _,q in group]
            self.templates[tag] = ([self._prepare([s]) for s in text]
                                   if mode=='single' else [self._prepare(text)])
        units = [v for options in self.templates.values() for v in options]
        tokens = [s for q in units for s in q.tokens.tolist()]
        self.prefix = common_prefix(tokens)
        ref = units[0]
        if self.prefix<=0 or self.prefix>=min(map(len,tokens)):
            raise ValueError('no shared prefix followed by a question')
        for q in units:
            n = len(q.text)
            if (not torch.equal(q.pos[:,:,:self.prefix],
                    ref.pos[:,:1,:self.prefix].expand(-1,n,-1)) or
                    not torch.equal(q.mask[:,:self.prefix],
                    ref.mask[:1,:self.prefix].expand(n,-1,-1)) or
                    (q.tokens[:,:self.prefix]==processor.image_token_id).sum(1).tolist()!=[100]*n):
                raise ValueError('unshared multimodal prefix')
        self.revision = signature([digest(__file__),producer,mode,tokens,self.prefix])
        self.cost = Counter()

    def _prepare(self,text):
        from PIL import Image
        torch,p,trunk = self.torch,self.proc,self.model.model
        n = len(text)
        a = p(text=text,images=[Image.new('RGB',(280,280)) for _ in text],
              padding=True,return_tensors='pt').to(self.device)
        ids = a.input_ids
        if (a.image_grid_thw.tolist()!=[[1,20,20]]*n or ids[:,-1].tolist()!=[151361]*n
                or int(a.attention_mask.min())!=1
                or (ids==p.image_token_id).sum(1).tolist()!=[100]*n):
            raise ValueError('prompt must have the complete grid, equal lengths and expected marker')
        with torch.inference_mode():
            emb = trunk.get_input_embeddings()(ids)
            pos = trunk.get_rope_index(ids,image_grid_thw=a.image_grid_thw,
                attention_mask=a.attention_mask,mm_token_type_ids=a.mm_token_type_ids)[0]
            m = trunk.get_placeholder_mask(ids,emb)[0]
            if (m.expand_as(emb).sum().item()!=n*100*4096 or
                    tuple(emb.shape)!=(n,ids.shape[1],4096) or
                    tuple(pos.shape)!=(3,n,ids.shape[1])):
                raise ValueError('unexpected multimodal layout')
        return _Batch(text,ids,pos,m,emb,a.attention_mask)

    def image(self,rgb):
        from PIL import Image
        _pixel(rgb)
        torch = self.torch
        with torch.inference_mode():
            if self.model.training:
                raise ValueError('evaluation mode changed')
            q = self.proc.image_processor(images=[Image.fromarray(rgb)],return_tensors='pt').to(self.device)
            if q.image_grid_thw.tolist()!=[[1,20,20]]:
                raise ValueError('image layout mismatch')
            v = self.model.model.get_image_features(q.pixel_values,q.image_grid_thw,return_dict=True)
            bank = torch.stack(tuple(v.pooler_output))
            if tuple(bank.shape)!=(1,100,4096) or bank.dtype!=torch.bfloat16:
                raise ValueError('unexpected merger output')
            self.cost.update(images=1,vision=100)
            if self.mode!='prefix':
                return bank
            ref = self.templates['rank'][0]
            cut = self.prefix
            masks = ref.mask[:1,:cut]
            x = ref.embeddings[:1,:cut].masked_scatter(masks,bank)
            a = self.model.model.language_model(inputs_embeds=x,position_ids=ref.pos[:,:1,:cut],
                            attention_mask=ref.attention[:1,:cut],use_cache=True)
            cache = a.past_key_values
            if cache.get_seq_length()!=cut:
                raise ValueError('incorrect prefix length')
            layers = tuple((u.keys,u.values) for u in cache.layers)
            if not layers or any(k.shape[0]!=1 or k.shape[-2]!=cut or k.shape!=v.shape
                                   for k,v in layers):
                raise ValueError('unexpected GLM KV layout')
            self.cost.update(prefill=cut,prefixes=1,model_calls=1)
            return layers

    def _forward(self,img,q):
        n = len(q.text)
        if self.mode=='prefix':
            from transformers import DynamicCache
            # The private snapshot remains at exactly "prefix" positions.
            # Concatenation and updates happen only inside this temporary cache.
            pairs = [(k.expand(n,-1,-1,-1).clone(),v.expand(n,-1,-1,-1).clone())
                      for k,v in img]
            cache = DynamicCache(pairs)
            x = q.embeddings[:,self.prefix:]
            p = q.pos[:,:,self.prefix:]
        else:
            cache = None
            x = q.embeddings.masked_scatter(q.mask,img.expand(n,-1,-1))
            p = q.pos
        y = self.model(inputs_embeds=x,position_ids=p,attention_mask=q.attention,
                       past_key_values=cache,use_cache=cache is not None,logits_to_keep=2)
        self.cost.update(model_calls=1,rows=n,input_tokens=q.tokens.numel(),prefill=n*x.shape[1])
        return _columns(y.logits[:,-1].float(),self.torch)

    def _native(self,rgb,q):
        from PIL import Image
        n = len(q.text)
        a = self.proc(text=q.text,images=[Image.fromarray(rgb)]*n,
                      padding=True,return_tensors='pt').to(self.device)
        if not self.torch.equal(a.input_ids,q.tokens) or not self.torch.equal(a.attention_mask,q.attention):
            raise ValueError('native template changed')
        self.cost.update(native_rows=n,native_tokens=a.input_ids.numel())
        return _columns(self.model(**a,use_cache=False,logits_to_keep=2).logits[:,-1].float(),self.torch)

    def evaluate(self,encoded,tag):
        if self.model.training or tag not in self.templates:
            raise ValueError('invalid reader state')
        with self.torch.inference_mode():
            raw = self.torch.cat([self._forward(encoded,u) for u in self.templates[tag]],0)
        return raw.cpu().tolist()

    def audit(self,rgb,*,exact=True):
        """One paired test against processor-to-logits, separate from query costs."""
        torch = self.torch
        if type(exact) is not bool:
            raise ValueError('specify exact comparison explicitly')
        encoded = self.image(rgb)
        out = {}
        with torch.inference_mode():
            for tag,groups in self.templates.items():
                a = torch.cat([self._forward(encoded,q) for q in groups],0)
                b = torch.cat([self._native(rgb,q) for q in groups],0)
                out[tag] = dict(rows=len(a),maximum=float((a[:,:5]-b[:,:5]).abs().max()),
                    different=int((a[:,-1]!=b[:,-1]).sum()),same=torch.equal(a,b))
                if exact and not out[tag]['same']:
                    raise ValueError('scores differ from the native path')
        return out


class ReadCache:
    """Per-user serial LRU. A binary call needs a paid rank on the same image."""
    def __init__(self,decoder,*,capacity=4):
        if (type(capacity) is not int or not 4<=capacity<=256 or
                not isinstance(decoder.revision,str) or not re.fullmatch('[a-f0-9]{64}',decoder.revision)):
            raise ValueError('capacity must hold at least one full four-view request')
        self.decoder, self.capacity = decoder,capacity
        self._rev = decoder.revision
        self._entries = OrderedDict()
        self.cost = Counter()

    def clear(self):
        self._entries.clear()

    def pull(self,rgb,tag,*,expected):
        if (_pixel(rgb)!=expected or self._rev!=self.decoder.revision
                or type(tag) is not str or tag not in ('rank',*'ABCD')):
            raise ValueError('different crop, decoder, or request')
        if expected not in self._entries:
            if tag!='rank':
                raise ValueError('unpaid image')
            encoded = self.decoder.image(rgb)
            if len(self._entries)>=self.capacity:
                self._entries.popitem(last=False)
            self._entries[expected] = (encoded,{})
            self.cost['image_misses']+=1
        self._entries.move_to_end(expected)
        encoded,seen = self._entries[expected]
        if tag in seen:
            self.cost['rank_hits' if tag=='rank' else 'binary_hits']+=1
        else:
            if tag!='rank' and 'rank' not in seen:
                raise ValueError('only ranked observations may be checked')
            raw = self.decoder.evaluate(encoded,tag)
            ans = aligned(raw) if tag=='rank' else margins(raw)
            seen[tag] = (ans,tuple(tuple(v) for v in raw))
            self.cost['rank_misses' if tag=='rank' else 'binary_misses']+=1
        return seen[tag]


class OnDemand:
    """Bind a read cache to one private file of region views."""
    def __init__(self,reel,path,cache):
        self.reel,self.cache = reel,cache
        meta,photos = read_views(path,reel)
        self.crops = tuple(r[3] for r in meta['timeline'])
        self.revision = signature(['motion-look-views-v1',meta,cache.decoder.revision])
        self._photos = {i:x for i,x in zip((i for i,u in enumerate(self.crops) if u),photos,strict=True)}

    def rank(self,i):
        return self.cache.pull(self._photos[i],'rank',expected=self.crops[i])[0]

    def check(self,i,c):
        return self.cache.pull(self._photos[i],c,expected=self.crops[i])[0]
