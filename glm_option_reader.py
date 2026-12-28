"""Local GLM-4.6V-Flash adapter for cached or online multiple-choice scoring.

Pass an already loaded eval-mode model and its matching processor. This module
does not download weights, initialize a GPU or open a video by itself.
"""
from dataclasses import dataclass

from rotation_reader import canonical


def make_prompt(processor, question, names, offset, num_images=3):
    names = tuple(names)
    if (type(offset) is not int or not 0 <= offset < len(names) or not 2 <= len(names) <= 26
            or not isinstance(question, str) or not question.strip() or not all(
                isinstance(v, str) and v.strip() for v in names) or len(set(names)) != len(names)
            or type(num_images) is not int or num_images < 1):
        raise ValueError("Invalid multiple-choice prompt")
    shifted = names[offset:] + names[:offset]
    text = question + "".join(chr(65+i) + "=" + v for i, v in enumerate(shifted))
    content = [{"type": "image"} for _ in range(num_images)]
    content.append({"type": "text", "text": text + "只输出一个选项字母。"})
    prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    if "<think></think>" not in prompt or prompt.count("<|begin_of_image|>") != num_images:
        raise ValueError("Unexpected chat template for this checkpoint")
    return prompt + "<|begin_of_box|>"


def letter_ids(processor, classes):
    if type(classes) is not int or not 2 <= classes <= 26:
        raise ValueError("Expected 2 to 26 letters")
    enc = processor.tokenizer.encode
    ids = [enc(chr(65+i), add_special_tokens=False) for i in range(classes)]
    if any(len(v) != 1 for v in ids) or len({v[0] for v in ids}) != classes:
        raise ValueError("Answer letters must be unique single tokens")
    return tuple(v[0] for v in ids)


@dataclass(frozen=True)
class ScoredRow:
    offset: int
    logits: tuple
    visual_tokens: int
    input_tokens: int


class GLMOptions:
    def __init__(self, model, processor, question, names, device):
        self.model = model
        self.p = processor
        self.question = question
        self.names = tuple(names)
        self.device = device
        self.ids = letter_ids(processor, len(self.names))
        self.box = processor.tokenizer.encode("<|begin_of_box|>", add_special_tokens=False)
        if len(self.box) != 1 or model.training:
            raise ValueError("Expected eval mode and GLM box prefix")

    def score(self, images, offsets):
        """One batched forward. Returns A..F logits in the displayed order."""
        import torch
        images, offsets = tuple(images), tuple(offsets)
        if not offsets or len(set(offsets)) != len(offsets):
            raise ValueError("Provide distinct rotation offsets")
        prompts = [make_prompt(self.p, self.question, self.names, o, len(images)) for o in offsets]
        inputs = self.p(text=prompts, images=list(images) * len(offsets),
                        padding=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        ids = inputs["input_ids"]
        if not (ids[:, -1] == self.box[0]).all().item():
            raise ValueError("Right padding or missing box prefix")
        nv = (ids == self.p.image_token_id).sum(1).tolist()
        nt = inputs["attention_mask"].sum(1).tolist()
        if not min(nv) or len(set(nv)) != 1 or len(nv) != len(offsets):
            raise ValueError("Image tokens missing or inconsistent")
        with torch.inference_mode():
            logits = self.model(**inputs.to(self.device), use_cache=False, logits_to_keep=2).logits
            scores = logits[:, -1, list(self.ids)].float().tolist()
        if len(scores) != len(offsets):
            raise ValueError("Missing GLM rotation")
        rows = []
        for i, o in enumerate(offsets):
            if len(scores[i]) != len(self.names):
                raise ValueError("Wrong number of class scores")
            canonical(scores[i], o)  # fail fast on non-finite values
            rows.append(ScoredRow(o, tuple(scores[i]), nv[i], nt[i]))
        return tuple(rows)
