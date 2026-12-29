"""Frozen local GLM-4.6V-Flash, one question per RGB patch. No downloading."""
from pathlib import Path
import hashlib
from importlib import metadata
import json
import math
from time import perf_counter

from episode_video import SIZE, digest
from request_journal import signature


QUESTIONS = {
    "holding": "看图中靠近中心的那只手。它现在有没有抓着训练用的哑铃？忽略手表、水杯和手机，只有靠近而没抓住不算。",
    "visible": "图中有没有出现训练用的哑铃？不管手抓没抓住，只要能看到就算。忽略手表、水杯和手机。",
}


def version(root, task):
    """Strong content key. Hash each local weight shard once per CLI session."""
    if task not in QUESTIONS:
        raise ValueError("unknown visual question")
    root = Path(root)
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix in
                   ('.json', '.jinja', '.safetensors', '.model', '.txt'))
    if not any(p.suffix == '.safetensors' for p in files):
        raise FileNotFoundError('provide a full local GLM checkpoint')
    manifests = [p for p in files if p.name.endswith('.safetensors.index.json')]
    for index in manifests:
        shards = set(json.loads(index.read_bytes())['weight_map'].values())
        if not shards <= {p.name for p in files if p.suffix == '.safetensors'}:
            raise ValueError('missing model shard')
    return signature(dict(files={p.name: digest(p) for p in files}, question=QUESTIONS[task],
                          code=digest(__file__), dtype='bfloat16', edge=SIZE,
                          deps={k: metadata.version(k) for k in ('transformers', 'torch', 'Pillow')}))


class LocalGLM:
    """Delayed GPU loading permits CPU-only operations on a sealed index."""
    def __init__(self, root, task='holding'):
        self.root = Path(root)
        self.task = task
        self.version = version(root, task)
        self.model = None
        self.seen = 0
        self.stats = []

    def _load(self):
        import torch
        from transformers import AutoProcessor, Glm4vForConditionalGeneration
        if not torch.cuda.is_available():
            raise RuntimeError('requested fresh GLM evidence, but CUDA is unavailable')
        self.processor = AutoProcessor.from_pretrained(self.root, local_files_only=True)
        p = self.processor
        p.tokenizer.padding_side = "left"
        self.letters = [p.tokenizer.encode(s, add_special_tokens=False) for s in ('A', 'B')]
        if self.letters != [[32], [33]]:
            raise ValueError('unexpected GLM answer vocabulary')
        sentence = QUESTIONS[self.task] + 'A=是。B=否。只输出一个选项字母。'
        message = [dict(role='user', content=[dict(type='image'), dict(type='text', text=sentence)])]
        self.prompt = p.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False) + '<|begin_of_box|>'
        if self.prompt.count('<|begin_of_image|>') != 1 or '<think></think>' not in self.prompt:
            raise ValueError('unexpected GLM chat template')
        self.model = Glm4vForConditionalGeneration.from_pretrained(
            self.root, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
            use_safetensors=True, local_files_only=True).eval()

    def __call__(self, patches):
        import torch
        from PIL import Image
        if not 1 <= len(patches) <= 16:
            raise ValueError('expected 1 to 16 views')
        if self.model is None:
            self._load()
        images = []
        for key, raw in patches:
            if hashlib.sha256(raw).hexdigest() != key or len(raw) != 3 * SIZE**2:
                raise ValueError('view does not match the request')
            images.append(Image.frombytes('RGB', (SIZE, SIZE), raw))
        inputs = self.processor(text=[self.prompt] * len(images), images=images,
                                return_tensors='pt', padding=True)
        n = len(images)
        if (inputs.image_grid_thw.tolist() != [[1, 8, 8]] * n or
                (inputs.input_ids == self.processor.image_token_id).sum(1).tolist() != [16] * n or
                inputs.input_ids[:, -1].tolist() != [151361] * n or
                int(inputs.attention_mask.min()) != 1):
            raise ValueError('unexpected token or grid layout')
        inputs = inputs.to('cuda:0')
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            value = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            pair = value[:, 32:34].tolist()
            first = value.argmax(1).tolist()
        torch.cuda.synchronize()
        self.stats.append(dict(images=n, visual_tokens=16 * n, inputs=inputs.input_ids.numel(),
                               forward_seconds=perf_counter() - start))
        self.seen += n
        if not all(math.isfinite(v) for ab in pair for v in ab):
            raise RuntimeError('invalid score')
        return [dict(key=patches[i][0], yes=ab[0], no=ab[1], argmax=first[i])
                for i, ab in enumerate(pair)]
