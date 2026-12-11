"""Target-independent numeric decoding for the paired GIFT experiment."""
import math
import re

import numpy as np
import torch

NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')


def numeric_score(model, loader, tokenizer, rows):
    model.eval()
    guesses = []
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(model.device) for k, v in batch.items()
                      if k not in ('labels', 'decoder_attention_mask')}
            ids = model.generate(**inputs, max_length=16)
            for answer in tokenizer.batch_decode(ids, skip_special_tokens=True):
                match = NUMBER.fullmatch(answer.strip())
                value = float(match.group()) if match else math.nan
                guesses.append(value if math.isfinite(value) else math.nan)
    y = np.array([r['label'] for r in rows], dtype=float)
    preds = np.array(guesses, dtype=float)
    if y.shape != preds.shape:
        raise ValueError("Prediction count differs from the shared manifest")
    labeled = np.isfinite(y)
    valid = labeled & np.isfinite(preds)
    residuals = y[valid] - preds[valid]
    rmse = np.sqrt(np.mean(residuals ** 2)) if valid.any() else math.nan
    spread = residuals.std(ddof=1) if valid.sum() > 1 else math.nan
    # Full-set RMSE is defined only when all labeled molecules have a number.
    metrics = dict(score=rmse if valid.sum() == labeled.sum() else math.nan,
                   rmse_standard=rmse, residual_std_ddof1=spread,
                   ratio=valid.sum() / labeled.sum(), n_numeric=int(valid.sum()))
    return metrics, 0, y, preds
