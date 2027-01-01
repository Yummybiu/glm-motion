"""Evaluate per-region spatial attention controls on a private GLM-4.6V-Flash.

Inputs contain only RGB and anatomical location maps. No target label, time,
subject or trajectory metadata belongs in this reader.
"""
from collections import Counter
from contextlib import nullcontext
import numpy as np
from contact_check import questions
from contact_focus import ROUTES, Picture, apply_bias, contact_bias


def read(model,processor,rgb,mesh,pose,*,modes=("native","causal","target"),
         check=True,memo=None):
    """Eight one-question, one-image forward passes per route and photo."""
    import torch
    from PIL import Image
    if (not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=4
            or rgb.shape[1:]!=(280,280,3) or not 1<=len(rgb)<=12):
        raise ValueError("use at most twelve RGB crops of 280 pixels per side")
    if (type(modes) not in (list,tuple) or not modes or type(check) is not bool
            or not all(type(k) is str and k in ROUTES for k in modes)
            or len(modes)!=len(set(modes)) or (memo is not None and type(memo) is not dict)):
        raise ValueError("invalid inference specification")
    if np.shape(mesh)!=(len(rgb),4,100) or np.shape(pose)!=np.shape(mesh):
        raise ValueError("unmatched maps")
    trunk=model.model
    text_model=trunk.language_model
    if (model.training or next(model.parameters()).dtype!=torch.bfloat16 or
            text_model.config._attn_implementation!="sdpa" or len(text_model.layers)!=40):
        raise ValueError("requires GLM-4.6V-Flash BF16 SDPA eval mode")
    p=processor
    if [p.tokenizer.encode(x,add_special_tokens=False)for x in
            ["A","B","C","D","E","<|begin_of_box|>","<|end_of_image|>"]]!=[
            [32],[33],[34],[35],[36],[151361],[151340]]:
        raise ValueError("unexpected tokenizer")
    images=[Image.fromarray(row)for row in rgb]
    n=len(images)
    device=next(model.parameters()).device
    cache={}if memo is None else memo
    stats=Counter(images=n,vision_tokens=n*100,rows=0,tokens=0,native_rows=0,native_tokens=0)
    layout={}
    out={name:[]for name in modes}

    with torch.inference_mode():
        inp=p.image_processor(images=images,return_tensors="pt").to(device)
        if inp.image_grid_thw.tolist()!=[[1,20,20]]*n:
            raise ValueError("unexpected grid")
        if check:
            grid=torch.as_tensor([[1,20,20]],device=device)
            pos=trunk.visual.rot_pos_emb(grid)[1].reshape(100,4,2)
            cells=pos//2
            if (not torch.equal(cells,cells[:,:1].expand_as(cells)) or
                    (cells[:,0,0]*10+cells[:,0,1]).tolist()!=list(range(100))):
                raise ValueError("merger spatial order changed")
        v=trunk.get_image_features(inp.pixel_values,inp.image_grid_thw,return_dict=True)
        bank=torch.stack(tuple(v.pooler_output))
        if bank.shape!=(n,100,4096) or bank.dtype!=torch.bfloat16:
            raise ValueError("unexpected merger layout")
        del v

        for version,question in questions():
            key=("region.text",id(model),id(p),n,question)
            if key not in cache:
                messages=[dict(role="user",content=[dict(type="image"),dict(type="text",text=question)])]
                text=p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                           enable_thinking=False)+"<|begin_of_box|>"
                a=p(text=[text]*n,images=images,padding=True,return_tensors="pt").to(device)
                ids=a.input_ids
                info=Picture.parse(ids[0].tolist(),p.image_token_id,151340)
                if (not torch.equal(inp.pixel_values,a.pixel_values) or
                        not torch.equal(inp.image_grid_thw,a.image_grid_thw) or
                        not (ids==ids[0]).all() or int(a.attention_mask.min())!=1):
                    raise ValueError("processor and template differ")
                emb=trunk.get_input_embeddings()(ids)
                axes=trunk.get_rope_index(ids,image_grid_thw=a.image_grid_thw,
                       attention_mask=a.attention_mask,mm_token_type_ids=a.mm_token_type_ids)[0]
                mask=trunk.get_placeholder_mask(ids,emb)[0]
                if int(mask.expand_as(emb).sum())!=bank.numel():
                    raise ValueError("visual placeholder mismatch")
                cache[key]=(text,info,ids,emb,mask,axes,a.attention_mask)
            text,info,ids,emb,mask,axes,att=cache[key]
            layout[version]=[info.length,info.start,info.text]
            for mode in modes:
                beta=contact_bias(mesh,pose,version[0],mode)
                manager=nullcontext()
                if mode!="native":
                    masks=tuple(torch.as_tensor(mat,device=device,dtype=bank.dtype)
                                for mat in info.matrices(beta))
                    manager=apply_bias(text_model.layers,masks,mode)
                with manager:
                    y=model(inputs_embeds=emb.masked_scatter(mask,bank),position_ids=axes,
                            attention_mask=att,use_cache=False,logits_to_keep=2).logits[:,-1].float()
                if not torch.isfinite(y).all():
                    raise ValueError("nonfinite logits")
                stats.update(rows=n,tokens=ids.numel())
                if check and mode=="native":
                    a=p(text=[text]*n,images=images,padding=True,return_tensors="pt").to(device)
                    if (not torch.equal(a.input_ids,ids) or not torch.equal(a.pixel_values,inp.pixel_values)
                            or not torch.equal(a.image_grid_thw,inp.image_grid_thw)
                            or not torch.equal(a.attention_mask,att)):
                        raise ValueError("reference pixel or token difference")
                    z=model(**a,use_cache=False,logits_to_keep=2).logits[:,-1].float()
                    if not torch.equal(z[:,32:37],y[:,32:37]) or not torch.equal(z.argmax(1),y.argmax(1)):
                        raise ValueError("native validation failed")
                    stats.update(native_rows=n,native_tokens=ids.numel())
                out[mode].append(torch.cat([y[:,32:37],y.argmax(-1,keepdim=True).float()],-1))
    return {k:torch.stack(t,1).cpu().numpy()for k,t in out.items()},dict(stats),layout
