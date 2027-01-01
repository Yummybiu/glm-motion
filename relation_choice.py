"""Read several fixed A/B questions on a single 280-pixel GLM-4.6V-Flash view.

The image is encoded once. Only the merged visual embeddings are shared.
Rebuild text embeddings and three-axis positions for every independent query.
"""
from __future__ import annotations

from request_journal import signature


def _check_questions(q):
    if (type(q) is not tuple or not 1<=len(q)<=64 or any(type(r) is not tuple or
            len(r)!=2 or not all(type(v) is str and v.strip() for v in r) for r in q)
            or len(set(k for k,_ in q))!=len(q)):
        raise ValueError('need ordered unique question keys')
    return q


def ask(model,processor,rgb,questions,*,check=True):
    """Output [A logit, B logit, winning vocabulary id]. Never force an invalid winner."""
    import numpy as np
    if (type(check) is not bool or not isinstance(rgb,np.ndarray)
            or rgb.dtype!=np.uint8 or rgb.shape!=(280,280,3)):
        raise ValueError('expected one square RGB picture and a check flag')
    prompts=_check_questions(questions)
    from PIL import Image
    import torch

    device=next(model.parameters()).device
    if model.training or next(model.parameters()).dtype!=torch.bfloat16:
        raise ValueError('need frozen BF16 model')
    ids=[processor.tokenizer.encode(k,add_special_tokens=False) for k in ('A','B','<|begin_of_box|>')]
    if ids!=[[32],[33],[151361]]:raise ValueError('unexpected tokenizer')
    photo=Image.fromarray(rgb)
    costs=dict(images=1,vision=100,rows=len(prompts),prompts=signature(prompts),
               input_tokens=0,native_rows=0,native_tokens=0)
    net=model.model
    output=[]
    with torch.inference_mode():
        previous=None
        for _,q in prompts:
            content=[dict(type='image'),dict(type='text',text=q)]
            chat=[dict(role='user',content=content)]
            text=processor.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,
                                               enable_thinking=False)+'<|begin_of_box|>'
            x=processor(text=[text],images=[photo],padding=True,return_tensors='pt').to(device)
            seq=x.input_ids
            if (x.image_grid_thw.tolist()!=[[1,20,20]] or seq.shape[0]!=1 or
                    int((seq==processor.image_token_id).sum())!=100 or int(seq[0,-1])!=151361
                    or int(x.attention_mask.min())!=1):
                raise ValueError('changed image grid or answer position')
            if previous is None:
                visual=net.get_image_features(x.pixel_values,x.image_grid_thw,return_dict=True)
                previous=x.pixel_values
                bank=torch.stack(tuple(visual.pooler_output))
                if bank.shape!=(1,100,4096) or bank.dtype!=torch.bfloat16:
                    raise ValueError('unexpected visual token layout')
            elif not torch.equal(previous,x.pixel_values):
                raise ValueError('inconsistent image processing')
            emb=net.get_input_embeddings()(seq)
            mask=net.get_placeholder_mask(seq,emb)[0]
            if int(mask.expand_as(emb).sum())!=bank.numel():
                raise ValueError('missing visual placeholders')
            pos=net.get_rope_index(seq,image_grid_thw=x.image_grid_thw,
                attention_mask=x.attention_mask,mm_token_type_ids=x.mm_token_type_ids)[0]
            y=model(inputs_embeds=emb.masked_scatter(mask,bank),position_ids=pos,
                    attention_mask=x.attention_mask,use_cache=False,logits_to_keep=2).logits[:,-1].float()
            if not torch.isfinite(y).all():raise ValueError('nonfinite logits')
            if check:
                z=model(**x,use_cache=False,logits_to_keep=2).logits[:,-1].float()
                if not torch.equal(y[:,32:34],z[:,32:34]) or not torch.equal(y.argmax(1),z.argmax(1)):
                    raise ValueError('native read differs')
                costs['native_rows']+=1
                costs['native_tokens']+=seq.numel()
            costs['input_tokens']+=seq.numel()
            output.append([*y[0,32:34].tolist(),int(y.argmax(1)[0])])
    return output,costs
