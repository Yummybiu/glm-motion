"""Frozen GLM-4.6V-Flash relation readout for one person, two wrists and a scene.

A single RGB layout is encoded once per batch. The decoder sees each question
and answer mapping independently. The caller must track provenance and budget.
"""
from dataclasses import dataclass
import math


LABELS = 'ABCD'
LAYOUT = '左图为全景，右侧两格为同一时刻双手附近，位置可能偏。'
GRIP = '至少一手还握着或托着哑铃'
GOALS = {
    'phone': '手中握有手机',
    'head': '手实际碰到自己头部、脸、耳或头发',
    'visible': '画面里能看到手机',
    'near': '手靠近自己的头或脸',
}
PRIMARY = ('phone', 'head')
CONTROLS = ('visible', 'near', 'fixed')


def options(role):
    if role == 'fixed':
        return (GRIP, '没拿哑铃，手中握有手机',
                '没拿哑铃，手实际碰到自己头部、脸、耳或头发', '其他或看不清')
    goal = GOALS[role]
    return ('没拿哑铃且' + goal, GRIP, '没拿哑铃且不符合所查动作', '证据不足看不清')


def prompts(role):
    opts = options(role)
    body = '选最符合的一项。' if role == 'fixed' else '要核实的动作是“' + GOALS[role] + '”。'
    text = LAYOUT + body + '若仍拿着哑铃，优先选持哑铃。'
    for k in range(4):
        order = opts[k:] + opts[:k]
        yield text + '。'.join(c + '=' + s for c, s in zip(LABELS, order)) + '。只输出一个字母。'


def margins(logits):
    """Align the four option orders before comparing classes, without softmax.

    The fifth value in every row is the full-vocabulary argmax token ID.
    Refuse to treat a matrix whose model chose outside A-D as verified.
    """
    if len(logits) != 4 or any(len(row) != 5 for row in logits):
        raise ValueError('four answer permutations are required')
    acc = [0.] * 4
    invalid = 0
    for rotation, row in enumerate(logits):
        if not all(type(v) in (float, int) and math.isfinite(v) for v in row):
            raise ValueError('invalid score')
        token = row[-1]
        if token < 0 or int(token) != token:
            raise ValueError('invalid token')
        if not 32 <= token < 36:
            invalid += 1
        elif row[int(token)-32] != max(row[:4]):
            raise ValueError('inconsistent full vocabulary winner')
        for index, value in enumerate(row[:4]):
            acc[(index + rotation) % 4] += value / 4.
    if not all(math.isfinite(x) for x in acc):
        raise ValueError('unrepresentable score')
    return tuple(acc), invalid


@dataclass(frozen=True)
class Decision:
    target: float
    holding: float
    state: str
    invalid: int


def decide(logits, *, fixed=None):
    """Signed competition with the best other class. Not a calibrated probability."""
    values, invalid = margins(logits)
    if fixed is not None and fixed not in PRIMARY:
        raise ValueError('choose one candidate action')
    target, grip = (0, 1) if fixed is None else (PRIMARY.index(fixed) + 1, 0)
    def gap(j):
        return values[j] - max(v for i, v in enumerate(values) if i != j)
    t, h = gap(target), gap(grip)
    if not math.isfinite(t) or not math.isfinite(h):
        raise ValueError('unrepresentable margin')
    best = values.index(max(values))
    if invalid or values.count(values[best]) > 1 or best == 3:
        state = 'unknown'
    else:
        state = 'held' if best == grip else 'free'
    return Decision(t, h, state, invalid)


class GLMReader:
    """One local GLM in eval mode. Inputs must be 336x224 RGB PIL images."""

    def __init__(self, model, processor):
        import torch
        if model.training or next(model.parameters()).dtype != torch.bfloat16:
            raise ValueError('expected frozen BF16 inference')
        if [processor.tokenizer.encode(x, add_special_tokens=False)
                for x in [*LABELS, '<|begin_of_box|>']] != [[32], [33], [34], [35], [151361]]:
            raise ValueError('unsupported option vocabulary')
        self.p, self.m, self.torch = processor, model, torch
        self.device = next(model.parameters()).device
        self.layouts = {}

    def _layout(self, prompt, n):
        if (prompt, n) in self.layouts:
            return self.layouts[prompt, n]
        from PIL import Image
        p, trunk = self.p, self.m.model
        msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=prompt)])]
        text = p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) + '<|begin_of_box|>'
        q = p(text=[text]*n, images=[Image.new('RGB', (336, 224))]*n,
              padding=True, return_tensors='pt').to(self.device)
        ids, attn = q.input_ids, q.attention_mask
        if (q.image_grid_thw.tolist() != [[1, 16, 24]]*n or ids[:, -1].tolist() != [151361]*n
                or int(attn.min()) != 1 or (ids == p.image_token_id).sum(1).tolist() != [96]*n):
            raise ValueError('unexpected image placeholder layout')
        emb = trunk.get_input_embeddings()(ids)
        pos = trunk.get_rope_index(ids, image_grid_thw=q.image_grid_thw, attention_mask=attn,
                                   mm_token_type_ids=q.mm_token_type_ids)[0]
        mask = trunk.get_placeholder_mask(ids, emb)[0]
        if emb.shape[-1] != 4096 or mask.expand_as(emb).sum().item() != n*96*4096:
            raise ValueError('unexpected GLM embedding shape')
        self.layouts[prompt, n] = text, ids, attn, pos, mask, emb
        return self.layouts[prompt, n]

    def encode(self, images):
        if (not 1 <= len(images) <= 16 or self.m.training or
                any(im.mode != 'RGB' or im.size != (336, 224) for im in images)):
            raise ValueError('expected up to 16 aligned RGB scenes')
        with self.torch.inference_mode():
            x = self.p.image_processor(images=list(images), return_tensors='pt').to(self.device)
            if x.image_grid_thw.tolist() != [[1, 16, 24]] * len(images):
                raise ValueError('unexpected visual input')
            blocks = self.m.model.get_image_features(x.pixel_values, x.image_grid_thw,
                                                     return_dict=True).pooler_output
            token = self.torch.stack(tuple(blocks))
            if token.shape != (len(images), 96, 4096) or token.dtype != self.torch.bfloat16:
                raise ValueError('unexpected merger output')
            return token

    def read(self, token, role, *, check=None):
        """Return [image][rotation][A,B,C,D,argmax] and the physical input token count."""
        n, torch = len(token), self.torch
        if (not 1 <= n <= 16 or token.shape != (n, 96, 4096) or
                token.dtype != torch.bfloat16 or self.m.training or token.device != self.device):
            raise ValueError('expected a matching batch of visual tokens')
        total, result = 0, []
        with torch.inference_mode():
            for prompt in prompts(role):
                text, ids, attn, pos, mask, emb = self._layout(prompt, n)
                data = self.m(inputs_embeds=emb.masked_scatter(mask, token), position_ids=pos,
                              attention_mask=attn, use_cache=False, logits_to_keep=2).logits[:, -1].float()
                if not torch.isfinite(data).all():
                    raise ValueError('invalid decoder output')
                if check is not None:
                    native = self.p(text=[text]*n, images=list(check), padding=True,
                                    return_tensors='pt').to(self.device)
                    direct = self.m(**native, use_cache=False, logits_to_keep=2).logits[:, -1].float()
                    if not (torch.equal(native.input_ids, ids) and
                            torch.equal(direct[:, 32:36], data[:, 32:36]) and
                            torch.equal(direct.argmax(1), data.argmax(1))):
                        raise ValueError('native GLM did not agree with the shared visual input')
                total += ids.numel()
                result.append(torch.cat((data[:, 32:36], data.argmax(1, keepdim=True).float()), 1))
            return torch.stack(result, dim=1).cpu().tolist(), total
