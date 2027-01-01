"""Read the same physical pair in two orders, optionally testing position bias.

For GLM-4.6V-Flash, transformers 5.8.0 and fixed 280 x 280 RGBs. The
intervention modes own the entire model for the duration of a call. Never
install these hooks on a model shared with another request or worker.
"""
from __future__ import annotations

from contextlib import nullcontext
import numpy as np

from wrist_routes import Layout, NATIVE, ROUTES, question, route
from wrist_pair import Decision, unpack


def _images(rgb):
    if (not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=5
            or rgb.shape[1:]!=(2,280,280,3) or not 1<=len(rgb)<=8):
        raise ValueError('expected 1 to 8 ordered pairs of 280x280 RGB photos')


def read(model, processor, rgb, *, modes=('base',), check=True, isolate=False, memo=None):
    """Four decisions per mode and pair. Output columns are A,B,argmax.

    A and B have reversed meanings in alternating rows. Only the two
    photographed moments are used. memo is optional and must be private
    to one readout run. Native checks include full input reconstruction.
    """
    from PIL import Image
    import torch

    _images(rgb)
    if (not isinstance(modes,tuple) or not modes
            or any(type(k) is not str or k not in NATIVE+ROUTES for k in modes)
            or len(modes)!=len(set(modes)) or type(isolate) is not bool
            or type(check) is not bool or (memo is not None and type(memo) is not dict)
            or (isolate and 'no_other' not in modes)):
        raise ValueError('invalid comparison options')
    if model.training or next(model.parameters()).dtype!=torch.bfloat16:
        raise ValueError('expected an eval-mode BF16 checkpoint')
    trunk = model.model
    text_model = trunk.language_model
    if text_model.config._attn_implementation!='sdpa' or len(text_model.layers)!=40:
        raise ValueError('requires the tested GLM decoder and SDPA')
    p = processor
    if [p.tokenizer.encode(x,add_special_tokens=False) for x in
            ['A','B','<|begin_of_box|>']]!=[[32],[33],[151361]]:
        raise ValueError('incompatible output vocabulary')
    count = len(rgb)
    images = [Image.fromarray(a) for a in rgb.reshape(-1,280,280,3)]
    device = next(model.parameters()).device
    cache = {} if memo is None else memo
    stats = dict(images=2*count,vision_tokens=200*count,rows=0,tokens=0,
                 native_rows=0,native_tokens=0,isolated_rows=0,isolated_tokens=0)
    layout = {}
    out = {}
    with torch.inference_mode():
        inp = p.image_processor(images=images,return_tensors='pt').to(device)
        if inp.image_grid_thw.tolist()!=[[1,20,20]]*(2*count):
            raise ValueError('incompatible resolution')
        v = trunk.get_image_features(inp.pixel_values,inp.image_grid_thw,return_dict=True)
        bank = torch.stack(tuple(v.pooler_output))
        if bank.shape!=(2*count,100,4096) or bank.dtype!=torch.bfloat16:
            raise ValueError('incompatible merged tokens')
        del v

        def template(style,slot,version):
            key = ('template',id(model),id(p),count,style,slot,version)
            if key not in cache:
                messages = [dict(role='user',content=question(style,slot,version))]
                text = p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                             enable_thinking=False)+'<|begin_of_box|>'
                a = p(text=[text]*count,images=images,padding=True,return_tensors='pt').to(device)
                ids = a.input_ids
                info = Layout.parse(ids[0].tolist(),p.image_token_id)
                if (not torch.equal(a.pixel_values,inp.pixel_values) or
                        not torch.equal(a.image_grid_thw,inp.image_grid_thw)
                        or not (ids==ids[0]).all() or int(a.attention_mask.min())!=1):
                    raise ValueError('processor/template alignment')
                emb = trunk.get_input_embeddings()(ids)
                pos = trunk.get_rope_index(ids,image_grid_thw=a.image_grid_thw,
                            attention_mask=a.attention_mask,mm_token_type_ids=a.mm_token_type_ids)[0]
                mask = trunk.get_placeholder_mask(ids,emb)[0]
                if int(mask.expand_as(emb).sum())!=bank.numel():
                    raise ValueError('visual placeholder length')
                cache[key] = (text,info,ids,emb,mask,pos,a.attention_mask)
            return cache[key]

        for mode in modes:
            rows = []
            style = mode if mode in NATIVE else 'base'
            for slot in (0,1):
                for version in (0,1):
                    text,info,ids,emb,mask,pos,att = template(style,slot,version)
                    layout.setdefault(style, {})[str(slot)+str(version)] = (
                        info.length, info.left, info.right)

                    def fire(visual):
                        manager = nullcontext()
                        if mode in ROUTES:
                            key = ('matrix',id(model),str(device),info,slot,mode)
                            if key not in cache:
                                cache[key] = tuple(torch.as_tensor(a,device=device,
                                    dtype=visual.dtype)[None,None] for a in info.matrices(slot,mode))
                            manager = route(text_model.layers,*cache[key],mode)
                        with manager:
                            z = model(inputs_embeds=emb.masked_scatter(mask,visual),
                                      position_ids=pos,attention_mask=att,use_cache=False,
                                      logits_to_keep=2).logits[:,-1].float()
                        if not torch.isfinite(z).all():
                            raise ValueError('nonfinite logits')
                        return z
                    y = fire(bank)
                    stats['rows'] += count
                    stats['tokens'] += ids.numel()
                    if check and mode in NATIVE:
                        a = p(text=[text]*count,images=images,padding=True,return_tensors='pt').to(device)
                        if (not torch.equal(a.input_ids,ids) or not torch.equal(a.pixel_values,inp.pixel_values)
                                or not torch.equal(a.image_grid_thw,inp.image_grid_thw)
                                or not torch.equal(a.attention_mask,att)):
                            raise ValueError('reference pixel or token difference')
                        z = model(**a,use_cache=False,logits_to_keep=2).logits[:,-1].float()
                        if not torch.equal(z[:,32:34],y[:,32:34]) or not torch.equal(z.argmax(1),y.argmax(1)):
                            raise ValueError('native read differs from visual bank')
                        stats['native_rows'] += count
                        stats['native_tokens'] += ids.numel()
                    if isolate and mode=='no_other':
                        # An exact test with arbitrary changes to withheld features.
                        fake = bank.clone()
                        fake[1-slot::2] = 0.
                        z = fire(fake)
                        if not torch.equal(z,y):
                            raise ValueError('the withheld image still changes logits')
                        stats['isolated_rows'] += count
                        stats['isolated_tokens'] += ids.numel()
                    rows.append(torch.cat([y[:,32:34], y.argmax(-1,keepdim=True).float()],-1))
            out[mode] = torch.stack(rows,1).cpu().numpy()
    return out,stats,layout


def decode(matrix):
    """Restore both answer orders on both target slots for the hold question."""
    a = np.asarray(matrix)
    if a.shape!=(4,3) or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError('expected four rows of finite scores')
    if np.any((a[:,2]==32)&(a[:,0]<a[:,1])|(a[:,2]==33)&(a[:,0]>a[:,1])):
        raise ValueError('winning option contradicts score')
    # Use the same letter-order checks as the full two-relation questionnaire.
    rows = a.tolist()
    result = unpack(rows+rows,two=True)
    return result['hold0'],result['hold1']


def physical(forward,backward):
    """One position per physical image. Both displays contribute one vote."""
    a,b = decode(forward),decode(backward)
    return tuple(None if u is None or v is None else Decision(u.support,v.support)
                 for u,v in zip(a,b[::-1]))
