"""Run physical-pair readings under explicit caption and path controls on GLM-4.6V-Flash.

Requires an exclusively owned eval-mode BF16 checkpoint. Inference only.
No packed examples, KV cache, adapters or concurrent users are supported.
"""
from collections import Counter
from contextlib import nullcontext
import numpy as np
from moment_pair import Blocks,BRIEF,MODES,content,restrict
from wrist_routes import Layout


def read(model,processor,rgb,*,modes=('bare',),check=True,isolate=False,memo=None):
    """Output six rows with logits A through D and the overall winning token ID."""
    import torch
    from PIL import Image
    if (not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=5
            or rgb.shape[1:]!=(2,280,280,3) or not 1<=len(rgb)<=8):
        raise ValueError('expect 1 to 8 ordered pairs of square 280px RGBs')
    if (not isinstance(modes,tuple) or not modes
            or any(type(k) is not str or k not in MODES for k in modes)
            or len(modes)!=len(set(modes)) or type(isolate) is not bool
            or type(check) is not bool or (memo is not None and type(memo) is not dict)
            or (isolate and not {'drop1','drop2'}<=set(modes))):
        raise ValueError('invalid comparison')
    trunk=model.model
    text_model=trunk.language_model
    if (model.training or next(model.parameters()).dtype!=torch.bfloat16 or
            text_model.config._attn_implementation!='sdpa' or len(text_model.layers)!=40):
        raise ValueError('requires the tested 40-layer BF16 SDPA decoder in eval mode')
    p=processor
    if [p.tokenizer.encode(x,add_special_tokens=False)for x in
            ['A','B','C','D','<|begin_of_box|>']]!=[[32],[33],[34],[35],[151361]]:
        raise ValueError('unexpected tokenizer')
    delimiter=p.tokenizer.encode(BRIEF,add_special_tokens=False)
    count=len(rgb)
    images=[Image.fromarray(row)for row in rgb.reshape(-1,280,280,3)]
    device=next(model.parameters()).device
    cache={}if memo is None else memo
    stats=Counter(images=2*count,vision_tokens=200*count,rows=0,tokens=0,
                  native_rows=0,native_tokens=0,isolated_rows=0,isolated_tokens=0)
    layout={}
    out={}
    with torch.inference_mode():
        inp=p.image_processor(images=images,return_tensors='pt').to(device)
        if inp.image_grid_thw.tolist()!=[[1,20,20]]*(2*count):
            raise ValueError('unexpected grid')
        v=trunk.get_image_features(inp.pixel_values,inp.image_grid_thw,return_dict=True)
        bank=torch.stack(tuple(v.pooler_output))
        if bank.shape!=(2*count,100,4096) or bank.dtype!=torch.bfloat16:
            raise ValueError('unexpected merger shape')
        del v

        def template(padded,version):
            key=('moment.text',id(model),id(p),count,padded,version)
            if key not in cache:
                messages=[dict(role='user',content=content(padded,version))]
                text=p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                           enable_thinking=False)+'<|begin_of_box|>'
                a=p(text=[text]*count,images=images,padding=True,return_tensors='pt').to(device)
                ids=a.input_ids
                info=Layout.parse(ids[0].tolist(),p.image_token_id)
                blocks=Blocks.locate(ids[0].tolist(),p.image_token_id,delimiter)if padded else None
                if (not torch.equal(a.pixel_values,inp.pixel_values) or
                        not torch.equal(a.image_grid_thw,inp.image_grid_thw) or
                        not (ids==ids[0]).all() or int(a.attention_mask.min())!=1):
                    raise ValueError('processor/template alignment')
                emb=trunk.get_input_embeddings()(ids)
                pos=trunk.get_rope_index(ids,image_grid_thw=a.image_grid_thw,
                       attention_mask=a.attention_mask,mm_token_type_ids=a.mm_token_type_ids)[0]
                mask=trunk.get_placeholder_mask(ids,emb)[0]
                if int(mask.expand_as(emb).sum())!=bank.numel():
                    raise ValueError('unexpected placeholder length')
                cache[key]=(text,info,blocks,ids,emb,mask,pos,a.attention_mask)
            return cache[key]
        for mode in modes:
            rows=[]
            for version in range(6):
                text,info,blocks,ids,emb,mask,pos,att=template(mode!='bare',version)
                layout.setdefault('bare' if mode=='bare' else 'pad',{})[str(version)]=[
                    info.length,info.left,info.right,blocks.end if blocks else -1]

                def fire(visual):
                    manager=nullcontext()
                    if mode not in ('bare','pad'):
                        key=('moment.mask',id(model),str(device),blocks,mode)
                        if key not in cache:
                            cache[key]=tuple(torch.as_tensor(mat,device=device,
                                dtype=visual.dtype)[None,None]for mat in blocks.matrices(mode))
                        manager=restrict(text_model.layers,cache[key],mode)
                    with manager:
                        x=model(inputs_embeds=emb.masked_scatter(mask,visual),
                                position_ids=pos,attention_mask=att,use_cache=False,
                                logits_to_keep=2).logits[:,-1].float()
                    if not torch.isfinite(x).all():
                        raise ValueError('nonfinite logits')
                    return x
                y=fire(bank)
                stats.update(rows=count,tokens=ids.numel())
                if check and mode in ('bare','pad'):
                    a=p(text=[text]*count,images=images,padding=True,return_tensors='pt').to(device)
                    if (not torch.equal(a.input_ids,ids) or not torch.equal(a.pixel_values,inp.pixel_values)
                            or not torch.equal(a.image_grid_thw,inp.image_grid_thw)
                            or not torch.equal(a.attention_mask,att)):
                        raise ValueError('reference pixel or token difference')
                    z=model(**a,use_cache=False,logits_to_keep=2).logits[:,-1].float()
                    if not torch.equal(z[:,32:36],y[:,32:36]) or not torch.equal(z.argmax(1),y.argmax(1)):
                        raise ValueError('native read differs from visual bank')
                    stats.update(native_rows=count,native_tokens=ids.numel())
                if isolate and mode in ('drop1','drop2'):
                    fake=bank.clone()
                    fake[int(mode=='drop2')::2]=0.
                    if not torch.equal(fire(fake),y):
                        raise ValueError('withheld image still influences the output')
                    stats.update(isolated_rows=count,isolated_tokens=ids.numel())
                rows.append(torch.cat([y[:,32:36],y.argmax(-1,keepdim=True).float()],-1))
            out[mode]=torch.stack(rows,1).cpu().numpy()
    return out,dict(stats),layout
