"""Local interventions on one question token and the residual stream before decoding.

Experimental GLM-4.6V-Flash diagnostic. No human labels, video or model files
are bundled. Use only a local checkpoint whose tokenizer and block layout
pass the checks below. Each supplied image must already be a 280x280 crop.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from region_session import AREAS


ORDINALS = '一二三四'
SITES = ('base', 'repeat', 'before', 'id', 'mark', 'last', 'query', 'after',
         'except_mark', 'except_last', 'all', 'mark_cross', 'last_cross',
         'mark_local', 'last_local', 'mark_mean', 'last_mean')


def questions():
    """Each ordinal means a different region in each rotation."""
    labels = tuple(AREAS.values())
    for r in range(4):
        header = '图中人的四组部位。' + ''.join(
            '第'+i+'组为'+labels[(j+r) % 4]+'。' for j, i in enumerate(ORDINALS))
        for j, name in enumerate(ORDINALS):
            request = header+'只问第'+name+'组。手指或手掌有碰到这组包含的部位吗？'
            for order, suffix in enumerate(('A=是。B=否。', 'A=否。B=是。')):
                yield (r, j, order), request+suffix+'只输出一个选项字母。'


@dataclass(frozen=True)
class Sites:
    ordinal: int
    mark: int
    last: int

    def __post_init__(self):
        if (any(type(i) is not int for i in (self.ordinal, self.mark, self.last))
                or not 1 <= self.ordinal < self.mark < self.last):
            raise ValueError('bad question token positions')


def validate_ids(rows, question_mark):
    """IDs have shape [rotation, ordinal, answer order, position]."""
    ids = np.asarray(rows)
    if (type(question_mark) is not int or question_mark < 0 or ids.ndim != 4
            or ids.shape[:3] != (4, 4, 2) or ids.shape[-1] < 4
            or ids.dtype.kind not in 'ui' or np.any(ids < 0)):
        raise ValueError('expected complete unpadded token IDs')
    if not np.all((ids == question_mark).sum(-1) == 1):
        raise ValueError('expected one question mark')
    marks = (ids == question_mark).argmax(-1)
    if marks.min() != marks.max():
        raise ValueError('unaligned question marks')
    pos = int(marks.min())
    if not np.array_equal(ids[:, :, 0, :pos+1], ids[:, :, 1, :pos+1]):
        raise ValueError('the answer order affected the prompt before the options')
    if not np.all((ids[:, :, 0, pos+1:] != ids[:, :, 1, pos+1:]).any(-1)):
        raise ValueError('answer order was not reversed')
    differs = (ids != ids[:, :1]).any(1)
    cols = np.where(differs.any((0, 1)))[0]
    if len(cols) != 1 or not np.all(differs[..., cols[0]]):
        raise ValueError('each change of target must affect exactly one token')
    j = int(cols[0])
    target = ids[0, :, 0, j]
    if len(set(target)) != 4 or not np.all(ids[..., j] == target[None, :, None]):
        raise ValueError('ordinal codes disagree')
    return Sites(j, pos, int(ids.shape[-1])-1)


def splice(states, source, site, locations):
    """Take a state from the next question, holding the image and option order fixed.

    Only cross/local controls use an independently shifted *image* in
    the batch. They require at least two unique images in a fixed order.
    """
    import torch

    if (site not in SITES or type(source) is not int or source not in range(4)
            or not isinstance(locations, Sites) or len(states) != 4):
        raise ValueError('bad intervention')
    a = states[source]
    if (not isinstance(a, torch.Tensor) or a.ndim != 3 or not a.is_floating_point()
            or min(a.shape) < 1 or a.size(1) != locations.last+1
            or any(not isinstance(s, torch.Tensor) or s.shape != a.shape
                   or s.dtype != a.dtype or s.device != a.device for s in states)):
        raise ValueError('incompatible residual streams')
    b = states[(source+1) % 4]
    i, q, end = locations.ordinal, locations.mark, locations.last
    if not torch.equal(a[:, :i], b[:, :i]):
        raise ValueError('prefix changed before the target')
    out = a.clone()
    if site in ('base', 'repeat'):
        return out
    parts = {'before': i-1, 'id': i, 'mark': q, 'last': end, 'query': slice(i, q+1),
             'after': slice(q+1, end+1), 'all': slice(i, end+1)}
    if site in parts:
        pos = parts[site]
        out[:, pos] = b[:, pos]
    elif site.startswith('except_'):
        pos = q if site == 'except_mark' else end
        out[:, i:] = b[:, i:]
        out[:, pos] = a[:, pos]
    else:
        where, how = site.split('_')
        pos = q if where == 'mark' else end
        if how == 'mean':
            v = torch.stack([x[:, pos].float() for x in states]).mean(0)
        else:
            if a.size(0) < 2:
                raise ValueError('cross-image control needs a second image')
            left, right = a[:, pos].float(), b[:, pos].float()
            difference = (right-left).roll(1, 0)
            v = left+difference if how == 'cross' else right-difference
        out[:, pos] = v.to(out.dtype)
    return out


def _metrics(left, donor, changed):
    diff = donor-left
    denom = float(np.sum(diff**2))
    switches = (left*donor) < 0.
    return dict(n=int(left.size), disagree=int(switches.sum()),
                adopt=int(((changed*donor > 0) & switches).sum()),
                stay=int(((changed*left > 0) & switches).sum()),
                undecided=int(((changed == 0) & switches).sum()),
                slope=float(np.sum(diff*(changed-left))/denom) if denom else None)


def evaluate(rows, sites=SITES):
    """Four logged columns are logit A, logit B, vocabulary argmax ID and its logit.

    The first 32 rows per image run over layout, ordinal, then option order.
    A non-option winner gives zero support. Exact ties remain ties.
    """
    names = tuple(sites)
    if (len(set(names)) != len(names) or not set(names).issubset(SITES)
            or not {'base', 'repeat', 'before', 'all'}.issubset(names)):
        raise ValueError('need the reference, repeat, prefix and total transfer controls')
    z = np.asarray(rows)
    if (z.ndim != 4 or z.shape[1:] != (32, len(names), 4) or not len(z)
            or z.dtype.kind not in 'ufi' or not np.isfinite(z).all()):
        raise ValueError('incomplete or non-finite score table')
    a, b, top, value = np.moveaxis(z.astype(float), -1, 0)
    if (np.any(top != np.floor(top)) or np.any(top < 0)
            or np.any(np.maximum(a, b) > value)
            or np.any((top == 32) & (value != a)) or np.any((top == 33) & (value != b))):
        raise ValueError('inconsistent full vocabulary winner')
    base = z[:, :, names.index('base')]
    donor = np.roll(base.reshape(len(z), 4, 4, 2, 4), -1, 2).reshape(base.shape)
    for k, expected in (('repeat', base), ('before', base), ('all', donor)):
        if not np.array_equal(z[:, :, names.index(k)], expected):
            raise ValueError('failed control '+k)
    valid = (top == 32) | (top == 33)
    gap = np.where(valid, a-b, 0.).reshape(len(z), 4, 4, 2, len(names))
    gap[:, :, :, 1] *= -1.
    # Rotate to semantic labels before averaging. A change of question
    # always goes to the next semantic region in the fixed cyclic order.
    named = np.stack([np.roll(gap[:, r], r, axis=1) for r in range(4)], axis=1)
    scores = named.mean((1, 3))
    if not np.isfinite(scores).all():
        raise ValueError('score overflow')
    origin = scores[..., names.index('base')]
    target = np.roll(origin, -1, axis=1)
    return dict(images=len(z), rows=int(a.size), invalid=int((~valid).sum()),
                ties=int((a == b).sum()),
                effects={name:_metrics(origin, target, scores[..., i])
                         for i, name in enumerate(names)})


def run(model, processor, images, *, depth=30, sites=SITES):
    """One batch. Reuse hidden states only between matched forward passes.

    Call in eval mode with local 280px PIL images. The selected position
    is at the input of block [depth], after exactly depth decoder blocks.
    Each site's intervention runs the entire remaining suffix. The original
    model receives the pixels directly as an independent reference.
    """
    import torch

    sites = tuple(sites)
    if (type(depth) is not int or not 1 <= depth < 40 or model.training
            or not sites or len(set(sites)) != len(sites)
            or not set(sites).issubset(SITES)
            or not {'base', 'repeat', 'before', 'all'}.issubset(sites)):
        raise ValueError('invalid depth, sites, or model in training mode')
    if (not images or any(v.mode != 'RGB' or v.size != (280, 280) for v in images)
            or len({v.tobytes() for v in images}) != len(images)
            or (len(images) < 2 and any(s.endswith(('_local', '_cross')) for s in sites))):
        raise ValueError('use distinct 280px RGB crops, at least two for cross-image tests')
    device = next(model.parameters()).device
    language = model.model.language_model
    if (len(language.layers) != 40 or len({id(t) for t in language.layers}) != 40
            or [processor.tokenizer.encode(q, add_special_tokens=False) for q in 'AB'] != [[32], [33]]):
        raise ValueError('unsupported GLM checkpoint')
    mark, = processor.tokenizer.encode('？', add_special_tokens=False)
    cards = {}
    batch = len(images)
    with torch.inference_mode():
        for key, text in questions():
            msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=text)])]
            rendered = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False)+'<|begin_of_box|>'
            p = processor(text=[rendered]*batch, images=images, padding=True, return_tensors='pt').to(device)
            if (not torch.equal(p.input_ids, p.input_ids[:1].expand_as(p.input_ids))
                    or not bool(p.attention_mask.all()) or p.image_grid_thw.tolist() != [[1, 20, 20]]*batch):
                raise ValueError('unexpected image layout')
            pos = model.model.get_rope_index(p.input_ids, image_grid_thw=p.image_grid_thw,
                attention_mask=p.attention_mask, mm_token_type_ids=p.mm_token_type_ids)[0]
            if cards:
                previous, first = cards[0, 0, 0]
                if not torch.equal(pos, first) or not torch.equal(p.pixel_values, previous.pixel_values):
                    raise ValueError('different visual input or position IDs')
            cards[key] = (p, pos)
        ids = np.stack([cards[key][0].input_ids[0].cpu().numpy() for key in cards])
        positions = validate_ids(ids.reshape(4, 4, 2, -1), mark)
        result = np.empty((batch, 32, len(sites), 4), dtype=np.float32)

        def read(logits):
            z = logits[:, -1].float()
            return torch.cat([z[:, 32:34], z.argmax(-1, keepdim=True).float(),
                              z.amax(-1, keepdim=True)], dim=-1).cpu().numpy()

        for r in range(4):
            for o in range(2):
                inputs, args, outputs = [], [], []

                def capture(_block, values, controls):
                    if (len(values) != 1 or controls.get('use_cache')
                            or controls.get('past_key_values') is not None):
                        raise RuntimeError('captured unexpected decoder arguments')
                    inputs.append(values[0].clone())
                    args.append(dict(controls))

                for j in range(4):
                    p, pos = cards[r, j, o]
                    hook = language.layers[depth].register_forward_pre_hook(capture, with_kwargs=True)
                    try:
                        output = model(**p, use_cache=False, logits_to_keep=2)
                        outputs.append(read(output.logits))
                    finally:
                        hook.remove()
                    if len(inputs) != j+1:
                        raise RuntimeError('expected one decoder activation per prompt')
                    if 'position_ids' in args[-1] and args[-1]['position_ids'] is not None:
                        if not torch.equal(args[-1]['position_ids'], args[0]['position_ids']):
                            raise RuntimeError('position IDs changed across questions')
                for j in range(4):
                    for col, site in enumerate(sites):
                        if site == 'base':
                            value = outputs[j]
                        else:
                            z = splice(inputs, j, site, positions)
                            for block in language.layers[depth:]:
                                z = block(z, **args[j])
                            value = read(model.lm_head(language.norm(z)[:, -2:]))
                        result[:, 8*r+2*j+o, col] = value
        evaluate(result, sites)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='*')
    parser.add_argument('--model', help='local GLM-4.6V-Flash directory')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--depth', type=int, default=30)
    parser.add_argument('--scores', help='existing [images,32,17,4] .npy from this protocol')
    parser.add_argument('--save', help='save new scores to a new .npy file')
    opts = parser.parse_args()
    if opts.scores:
        if opts.images or opts.model or opts.save:
            parser.error('pass either --scores or a local model and images')
        z = np.load(opts.scores, allow_pickle=False)
    else:
        if not opts.images or not opts.model:
            parser.error('supply --model and local 280px crops')
        from PIL import Image
        import torch
        import transformers

        pictures = []
        for path in opts.images:
            with Image.open(path) as image:
                pictures.append(image.convert('RGB'))
        processor = transformers.AutoProcessor.from_pretrained(opts.model, local_files_only=True)
        processor.tokenizer.padding_side = 'left'
        model = transformers.Glm4vForConditionalGeneration.from_pretrained(
            opts.model, dtype=torch.bfloat16, device_map={'': opts.device}, local_files_only=True).eval()
        z = run(model, processor, pictures, depth=opts.depth)
        if opts.save:
            with Path(opts.save).open('xb') as f:
                np.save(f, z, allow_pickle=False)
    print(json.dumps(evaluate(z), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
