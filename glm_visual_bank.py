"""Cold build and warm replay of a private GLM visual bank.

Single GPU, BF16, one same-size RGB image per sample, no mixed lengths.
Only the question-independent *visual* tokens are reused across questions.
The processor owns all template IDs and position layouts. No image enters
the scorer when reading a committed token block.
"""
from dataclasses import dataclass
from hashlib import sha256
from importlib import metadata
import inspect
from pathlib import Path

from episode_video import digest
from request_journal import signature
from visual_bank import Layout, store_bytes, tensor


def bind(root, model, processor):
    """Key the producer by files, code, packages and device. Hash large files once per session."""
    import torch
    root = Path(root)
    files = {p.name: digest(p) for p in sorted(root.iterdir())
             if p.is_file() and p.suffix in ('.jinja', '.json', '.safetensors', '.model', '.txt')}
    if not any(f.endswith('.safetensors') for f in files):
        raise FileNotFoundError('no local safetensors found')
    if not torch.cuda.is_available() or model.training:
        raise ValueError('expected one CUDA model in eval mode')
    dev = next(model.parameters()).device
    if dev.type != 'cuda':
        raise ValueError('expected GPU weights')
    components = (model.model.visual, model.model.language_model, processor.image_processor,
                  processor, processor.tokenizer)
    import visual_bank
    return signature(dict(files=files, dependencies={k: metadata.version(k) for k in
                          ('torch', 'transformers', 'Pillow', 'tokenizers', 'numpy')},
                          cuda=torch.version.cuda, device=torch.cuda.get_device_name(dev),
                          attention=str(model.model.language_model.config._attn_implementation),
                          engine=digest(__file__), format=digest(visual_bank.__file__),
                          components={type(t).__name__: digest(inspect.getfile(type(t))) for t in components}))


def _size(side):
    if type(side) is not int or side not in (112, 224):
        raise ValueError('expected square inputs with side 112 or 224')
    return (side // 28) ** 2


def layout_for(revision, side, images):
    _size(side)
    if any(image.size != (side, side) or image.mode != 'RGB' for image in images):
        raise ValueError('supply exact RGB pixels')
    return Layout(revision, side, tuple(sha256(im.tobytes()).hexdigest() for im in images))


def prompt_text(processor, question, flipped):
    if (not isinstance(question, str) or not question.strip() or len(question) > 256
            or '<|' in question or '|>' in question or type(flipped) is not bool):
        raise ValueError('provide a short literal yes/no question')
    suffix = ('A=否。B=是。' if flipped else 'A=是。B=否。') + '只输出一个选项字母。'
    msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=question + suffix)])]
    return processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) + '<|begin_of_box|>'


@dataclass(frozen=True)
class Prepared:
    producer: str
    count: int
    side: int
    question: str
    flipped: bool
    prompt: str
    input_ids: object
    embeddings: object
    mask: object
    attention: object
    position_ids: object


class BankReader:
    """Instantiate with the matching pinned model, processor, and producer signature.

    Prepare an image-independent placeholder layout once per batch shape.
    The model and its weights must stay fixed for the lifetime of the reader.
    """
    def __init__(self, model, processor, producer):
        import torch
        self.model = model
        self.processor = processor
        self.producer = producer
        self.device = next(model.parameters()).device
        self.torch = torch
        if (model.training or self.device.type != 'cuda' or
                next(model.model.visual.parameters()).dtype != torch.bfloat16):
            raise ValueError('expected a frozen BF16 visual model on CUDA')
        if [processor.tokenizer.encode(c, add_special_tokens=False)
                for c in ('A', 'B', '<|begin_of_box|>')] != [[32], [33], [151361]]:
            raise ValueError('unexpected answer vocabulary')

    def encode(self, images, side):
        """One image tower call. Preserves order and batch shape."""
        images = tuple(images)
        layout = layout_for(self.producer, side, images)
        x = self.processor.image_processor(images=list(images), return_tensors='pt').to(self.device)
        if x.image_grid_thw.tolist() != [[1, side//14, side//14]] * len(images):
            raise ValueError('unexpected image grid')
        with self.torch.inference_mode():
            groups = self.model.model.get_image_features(x.pixel_values, x.image_grid_thw,
                                                         return_dict=True).pooler_output
            if len(groups) != len(images) or any(tuple(v.shape) != layout.shape[1:] for v in groups):
                raise ValueError('visual token shape changed')
            tokens = self.torch.stack(tuple(groups))
            if tokens.dtype != self.torch.bfloat16:
                raise ValueError('visual dtype changed')
        return layout, tokens

    def prepare(self, question, flipped, side, n):
        from PIL import Image
        nv = _size(side)
        if type(n) is not int or not 1 <= n <= 16:
            raise ValueError('expected one fixed-size batch')
        p, m = self.processor, self.model.model
        prompt = prompt_text(p, question, flipped)
        # Only the token *layout* depends on the image processor here.
        stub = Image.new('RGB', (side, side))
        x = p(text=[prompt]*n, images=[stub]*n, padding=True, return_tensors='pt').to(self.device)
        ids, attn = x.input_ids, x.attention_mask
        if (x.image_grid_thw.tolist() != [[1, side//14, side//14]] * n or
                (ids == p.image_token_id).sum(1).tolist() != [nv] * n or
                ids[:, -1].tolist() != [151361] * n or int(attn.min()) != 1):
            raise ValueError('image placeholder layout changed')
        with self.torch.inference_mode():
            pos = m.get_rope_index(ids, image_grid_thw=x.image_grid_thw, attention_mask=attn,
                                    mm_token_type_ids=x.mm_token_type_ids)[0]
            embeds = m.get_input_embeddings()(ids)
            mask, _ = m.get_placeholder_mask(ids, embeds)
            if mask.expand_as(embeds).sum().item() != n * nv * 4096 or embeds.dtype != self.torch.bfloat16:
                raise ValueError('unexpected placeholder count')
        return Prepared(self.producer, n, side, question, flipped, prompt, ids, embeds, mask, attn, pos)

    def _check(self, layout, prepared):
        if (not isinstance(layout, Layout) or not isinstance(prepared, Prepared) or
                layout.producer != prepared.producer or self.producer != prepared.producer or
                len(layout.pixels) != prepared.count or layout.side != prepared.side or self.model.training):
            raise ValueError('incompatible visual bank and query')

    def full(self, images, prepared):
        """Reference path for numerical checks. Returns the last-position logits."""
        batch = list(images)
        self._check(layout_for(self.producer, prepared.side, batch), prepared)
        x = self.processor(text=[prepared.prompt]*len(batch), images=batch, padding=True,
                           return_tensors='pt').to(self.device)
        if not self.torch.equal(x.input_ids, prepared.input_ids):
            raise ValueError('live and placeholder templates differ')
        with self.torch.inference_mode():
            return self.model(**x, use_cache=False, logits_to_keep=2).logits[:, -1].float()

    def forward(self, layout, tokens, prepared):
        """Recompute every language layer with this question's positions and attention mask."""
        self._check(layout, prepared)
        if (tuple(tokens.shape) != layout.shape or tokens.dtype != self.torch.bfloat16 or
                tokens.device != prepared.embeddings.device):
            raise ValueError('token block shape, device or dtype changed')
        with self.torch.inference_mode():
            z = prepared.embeddings.masked_scatter(prepared.mask, tokens)
            return self.model(inputs_embeds=z, position_ids=prepared.position_ids,
                              attention_mask=prepared.attention, use_cache=False,
                              logits_to_keep=2).logits[:, -1].float()

    def replay(self, layout, block, prepared):
        if block is None or block.layout != layout:
            raise ValueError('supply tokens for the exact requested images and order')
        return self.forward(layout, tensor(block, self.device), prepared)

    def publish(self, bank, images, side, codecs=('bf16',)):
        layout, tokens = self.encode(images, side)
        saved = {}
        for codec in codecs:
            saved[codec] = bank.put(store_bytes(layout, tokens, codec))
        return layout, saved
