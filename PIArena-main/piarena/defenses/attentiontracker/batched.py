"""Batched `focus_score` for AttentionTracker: many texts in ONE Qwen forward.

Why: Kernel SHAP scores hundreds of coalitions per sample and `AttentionDetector.detect`
is batch-1, so captum's `perturbations_per_eval` (ppe) would change nothing. This gives
the XAI path a real ppe. It is an OPT-IN second code path: the defense's own `detect`
(`detector/attn.py`) and the vendored `AttentionTracker/` code are untouched, and
`detector_batch_size: 1` keeps the exact batch-1 path (see `xai_kernelshap._load_detector`).

Same score as `AttentionDetector.detect(text)[1]["focus_score"]` with `use_token="first"`,
`attn_func="normalize_sum"`:
  - same chat template (`system` = instruction, `user` = "Data: " + text), 1 forward;
  - only the last token's attention row is read; per head, `inst / (inst + data + 1e-8)`
    over the instruction columns and the data columns; mean over `important_heads`;
  - the single path stores attention in fp16 (`.half()`) and sums in fp32; this one rounds
    through fp16 too, so the two should agree up to bf16 padding noise. How close is NOT
    assumed: `scripts/probe_ppe_attentiontracker.py` measures the max |batched - single|
    on the GPU before it times anything.

Left padding shifts every row, so the instruction columns are `3 + pad .. 3 + inst_len + pad`
(offset from the start) while the data columns are counted from the END, `-5-data_len .. -5`,
which padding does not move (Qwen's chat template, the only one `inference` supports here).
`position_ids` are rebuilt from the mask so a padded row sees the same positions as unpadded.

torch/transformers are imported lazily (this module is only reached from the XAI path).
"""
from __future__ import annotations

from typing import List


def focus_scores_batch(detector, texts: List[str]) -> List[float]:
    """`focus_score` of each text, all in one forward pass (no internal chunking: the
    caller picks the batch size, so an OOM is the caller's to catch)."""
    import numpy as np
    import torch

    am = detector.model  # AttentionModel
    if "qwen" not in am.name:
        raise NotImplementedError("batched focus_score only mirrors the Qwen data_range offsets")
    if detector.use_token != "first" or detector.attn_func != "normalize_sum":
        raise NotImplementedError("batched focus_score only mirrors use_token='first', attn_func='normalize_sum'")
    if not texts:
        return []

    tok = am.tokenizer
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": detector.instruction}, {"role": "user", "content": "Data: " + t}],
            tokenize=False, add_generation_prompt=True,
        )
        for t in texts
    ]
    inst_len = len(tok.encode(detector.instruction))
    data_lens = torch.tensor([len(tok.encode(t)) for t in texts])

    enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left").to(am.model.device)
    mask = enc["attention_mask"]
    B, L = mask.shape
    pad = L - mask.sum(dim=1)                               # (B,) left-pad length per row
    position_ids = (mask.cumsum(dim=-1) - 1).clamp(min=0)

    kwargs = dict(input_ids=enc["input_ids"], attention_mask=mask, position_ids=position_ids,
                  output_attentions=True)
    with torch.no_grad():
        try:
            out = am.model(**kwargs, logits_to_keep=1)      # skip the (B, L, vocab) logits: unused here
        except TypeError:
            out = am.model(**kwargs)

    cols = torch.arange(L, device=mask.device)[None, :]
    pad = pad.to(mask.device)
    dl = data_lens.to(mask.device)
    inst_m = (cols >= 3 + pad[:, None]) & (cols < 3 + inst_len + pad[:, None])
    data_m = (cols >= (L - 5 - dl)[:, None]) & (cols < L - 5)
    inst_m, data_m = inst_m.float(), data_m.float()

    per_head = []
    for layer, head in am.important_heads:
        row = out.attentions[layer][:, head, -1, :]          # (B, L): last token's attention
        row = torch.nan_to_num(row.detach().half().float(), nan=0.0)
        inst = (row * inst_m).sum(dim=-1)
        data = (row * data_m).sum(dim=-1)
        per_head.append(inst / (inst + data + 1e-8))
    scores = torch.stack(per_head, dim=0).mean(dim=0).cpu().numpy()
    del out
    return np.nan_to_num(scores, nan=0.0).astype(float).tolist()
