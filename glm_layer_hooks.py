"""Frozen GLM-4.6V-Flash prefill probes for three 224x224 images.

Optional PyTorch dependency. Requires the Transformers Glm4v module layout
tested with 5.8.0. Pass a processor batch and an already loaded model.
The context holds no weights or dataset. Do not share one model with concurrent
requests while forward hooks are active.
"""
from contextlib import contextmanager


@contextmanager
def pooled_states(model, image_mask):
    """Capture 12 sets of image means and 5 last-position vectors in one prefill.

    Example (single pass, no padding at the right):
        mask = inputs.input_ids == processor.image_token_id
        with torch.inference_mode(), pooled_states(model, mask) as states:
            y = model(**inputs, use_cache=False, logits_to_keep=2)
        features = states["l10"].cpu().numpy()  # [batch, 3, 4096]
    """
    if model.training or image_mask.ndim != 2 or not len(image_mask):
        raise ValueError("Expected an eval model with an image mask")
    if str(image_mask.dtype) != "torch.bool" or not (image_mask.sum(1) == 192).all():
        raise ValueError("Expected three groups of 64 image positions")
    if not ((image_mask[:, 1:] & ~image_mask[:, :-1]).sum(1) == 3).all():
        raise ValueError("Missing image boundaries")
    n = len(image_mask)
    if image_mask[:, 0].any() or image_mask[:, -1].any():
        raise ValueError("Expected special tokens before and after images")
    slots = image_mask.nonzero()[:, 1].reshape(n, 3, 64)
    if not (slots.diff(dim=2) == 1).all():
        raise ValueError("Unequal image groups")
    visual = model.model.visual
    text = model.model.language_model
    if len(visual.blocks) != 24 or len(text.layers) != 40:
        raise ValueError("Unexpected GLM layer layout")
    states, handles = {}, []

    def attach(name, location):
        def collect(_module, _args, out):
            if name in states:
                raise RuntimeError("Use one forward per context")
            x = out[0] if isinstance(out, tuple) else out
            if location == "text":
                if x.ndim != 3 or x.shape[:2] != image_mask.shape:
                    raise ValueError("Unexpected decoder states")
                states["end" + name[1:]] = x[:, -1].detach().float().clone()
                x = x[image_mask.to(x.device)]
            count = 256 if location == "vit" else 64
            if x.ndim != 2 or x.shape[0] != n * 3 * count:
                raise ValueError("Unexpected image grid")
            states[name] = x.detach().reshape(n, 3, count, -1).float().mean(2)
        return collect

    def before(module, args):
        attach("conv", "merged")(module, (), args[0])

    try:
        for i in (1, 6, 12, 18, 24):
            handles.append(visual.blocks[i-1].register_forward_hook(attach("v" + str(i), "vit")))
        handles.append(visual.merger.register_forward_pre_hook(before))
        handles.append(visual.merger.register_forward_hook(attach("merge", "merged")))
        for i in (1, 10, 20, 30, 40):
            handles.append(text.layers[i-1].register_forward_hook(attach("l" + str(i), "text")))
        yield states
        if len(states) != 17:
            raise RuntimeError("Missing taps; check Glm4v implementation and prefill")
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def exchange_after(module, columns):
    """Swap sequence positions after a single decoder layer, in both directions.

    columns is an integer tensor [pairs, k]. Adjacent batch rows are paired.
    Supply actual token positions, never unconverted pixel coordinates.
    """
    import torch
    if (module.training or columns.ndim != 2 or min(columns.shape) < 1
            or columns.dtype != torch.long or columns.min() < 0
            or (columns.sort(dim=1).values.diff(dim=1) == 0).any()):
        raise ValueError("Use distinct nonnegative indices in each pair")
    used = False

    def swap(_module, _args, out):
        nonlocal used
        if used or not isinstance(out, torch.Tensor) or out.ndim != 3:
            raise ValueError("Expected one prefill with tensor decoder states")
        if out.shape[0] != 2 * len(columns) or columns.max() >= out.shape[1]:
            raise ValueError("Wrong pair count or token index")
        used = True
        i = torch.arange(len(out), device=out.device)[:, None]
        j = columns.to(out.device).repeat_interleave(2, dim=0)
        y = out.clone()
        y[i, j] = out[i ^ 1, j]
        return y

    handle = module.register_forward_hook(swap)
    try:
        yield
        if not used:
            raise RuntimeError("Selected decoder layer did not run")
    finally:
        handle.remove()
