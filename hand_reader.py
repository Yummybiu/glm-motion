"""Score GLM-4.6V-Flash hand verification pictures once, reusing merged visual tokens."""
from __future__ import annotations

import numpy as np
from hand_evidence import SIDE, align, prompts
from request_journal import signature


def select(prompts_to_run):
    names = tuple(prompts_to_run)
    choices = dict(prompts())
    if not names or len(set(names))!=len(names) or not set(names)<=set(choices):
        raise ValueError('unknown, repeated or empty hand question')
    return [(key,choices[key]) for key in names]


def read(model, processor, pictures, *, batch=12, only=None, check=True, tap=None):
    """Call tap(layer, batch_start, tensor) for optional descriptors. No hooks persist.

    The default path includes full native checks for the first batch. All callers
    must keep the original output order. Only the complete set supports align().
    """
    import torch
    from PIL import Image
    if (model.training or next(model.parameters()).dtype!=torch.bfloat16
            or type(batch) is not int or not 1<=batch<=16 or type(check) is not bool
            or (tap is not None and not callable(tap))):
        raise ValueError('need a frozen BF16 model and a fixed batch')
    if (not isinstance(pictures,np.ndarray) or pictures.ndim!=4
            or pictures.dtype!=np.uint8 or pictures.shape[1:]!=(SIDE,SIDE,3) or not len(pictures)):
        raise ValueError('expected nonempty 280 square RGB inputs')
    p,trunk = processor,model.model
    device = next(model.parameters()).device
    if [p.tokenizer.encode(x,add_special_tokens=False) for x in
            [*'ABCDE','<|begin_of_box|>']]!=[[32],[33],[34],[35],[36],[151361]]:
        raise ValueError('unsupported option vocabulary')
    instructions = list(prompts()) if only is None else select(only)
    texts = []
    for key,q in instructions:
        content = [dict(type='image'),dict(type='text',text=q)]
        msg = [dict(role='user',content=content)]
        texts.append(p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,
                                            enable_thinking=False)+'<|begin_of_box|>')
    stats = dict(images=len(pictures),rows=len(pictures)*len(texts),input_tokens=0,vision=0,
                 native_rows=0,native_inputs=0,prompts=signature(instructions),batch=batch)
    results,cache = [],{}
    with torch.inference_mode():
        for start in range(0,len(pictures),batch):
            photos = [Image.fromarray(row) for row in pictures[start:start+batch]]
            n = len(photos)
            q = p.image_processor(images=photos,return_tensors='pt').to(device)
            if q.image_grid_thw.tolist()!=[[1,20,20]]*n:
                raise ValueError('unexpected image token grid')
            out = trunk.get_image_features(q.pixel_values,q.image_grid_thw,return_dict=True)
            bank = torch.stack(tuple(out.pooler_output))
            if bank.shape!=(n,100,4096) or bank.dtype!=torch.bfloat16:
                raise ValueError('unexpected merger output')
            if tap is not None:
                tap('merger',start,bank.detach().clone())
            stats['vision'] += n*100
            values = []
            for h,text in enumerate(texts):
                full = check and start==0
                if (n,h) not in cache:
                    a = p(text=[text]*n,images=photos,padding=True,return_tensors='pt').to(device)
                    ids = a.input_ids
                    if ((ids==p.image_token_id).sum(1).tolist()!=[100]*n
                            or a.image_grid_thw.tolist()!=q.image_grid_thw.tolist()
                            or ids[:,-1].tolist()!=[151361]*n or int(a.attention_mask.min())!=1):
                        raise ValueError('invalid visual layout')
                    emb = trunk.get_input_embeddings()(ids)
                    pos = trunk.get_rope_index(ids,image_grid_thw=a.image_grid_thw,attention_mask=a.attention_mask,
                                               mm_token_type_ids=a.mm_token_type_ids)[0]
                    mask = trunk.get_placeholder_mask(ids,emb)[0]
                    if int(mask.expand_as(emb).sum())!=bank.numel():
                        raise ValueError('unexpected visual input length')
                    cache[n,h] = emb,mask,pos,a.attention_mask
                emb,mask,pos,att = cache[n,h]
                y = model(inputs_embeds=emb.masked_scatter(mask,bank),position_ids=pos,
                          attention_mask=att,use_cache=False,logits_to_keep=2).logits[:,-1].float()
                if not torch.isfinite(y).all():
                    raise ValueError('invalid GLM output')
                stats['input_tokens'] += att.numel()
                if full:
                    z = model(**a,use_cache=False,logits_to_keep=2).logits[:,-1].float()
                    if not torch.equal(z[:,32:37],y[:,32:37]) or not torch.equal(z.argmax(1),y.argmax(1)):
                        raise ValueError('cached and native inference disagree')
                    stats['native_inputs'] += att.numel()
                    stats['native_rows'] += n
                values.append(torch.cat([y[:,32:37],y.argmax(1,keepdim=True).float()],1))
            results.extend(torch.stack(values,1).cpu().tolist())
    return results,stats


def verify(model, processor, picture):
    """Reference verification of one previously selected, charged photo."""
    if picture is None:
        return None,dict(images=0,rows=0)
    rows,cost = read(model,processor,picture[None],batch=1)
    return align(rows[0]),cost
