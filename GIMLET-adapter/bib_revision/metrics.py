"""Prediction-only generation and full-denominator scoring for the revision."""
import math
import re
import numpy as np
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')
MAX_NEW_TOKENS = 16

def predict_text(model, tokenizer, batch):
    inputs = {k: batch[k] for k in ('input_ids', 'graph', 'attention_mask')}
    ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)
    return tokenizer.batch_decode(ids, skip_special_tokens=True)

def parse_number(raw):
    text = raw.strip()
    if not NUMBER.fullmatch(text):
        return None
    value = float(text)
    return value if math.isfinite(value) else None

def regression_row(molecule_id, raw, truth, fallback):
    parsed = parse_number(raw)
    return dict(molecule_id=molecule_id, raw=raw, parsed=parsed, truth=truth,
                status='ok' if parsed is not None else 'invalid', fallback=fallback,
                prediction=fallback if parsed is None else parsed)

def score(rows, regression):
    y = np.array([float(r['truth']) for r in rows])
    p = np.array([float(r['prediction']) for r in rows])
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('empty or non-finite scored predictions')
    if not regression:
        if not set(y).issubset({0, 1}):
            raise ValueError('invalid class')
        two = len(np.unique(y)) == 2
        return dict(n=len(y), positives=int(sum(y)), prevalence=float(y.mean()),
                    roc_auc=float(roc_auc_score(y,p)) if two else None,
                    average_precision=float(average_precision_score(y,p)) if two else None)
    e = p-y
    bias = float(e.mean())
    rmse = float(np.sqrt(np.mean(e**2)))
    sd = float(e.std(ddof=1)) if len(e)>1 else None
    if sd is not None:
        assert math.isclose(rmse**2, (len(e)-1)/len(e)*sd**2+bias**2, abs_tol=1e-10,rel_tol=1e-10)
    failures = sum(r['status'] != 'ok' for r in rows)
    return dict(n=len(e), rmse=rmse, mae=float(np.abs(e).mean()), bias=bias, residual_sd=sd,
                r2=float(r2_score(y,p)) if len(np.unique(y))>1 else None,
                parse_failures=failures, failure_rate=failures/len(e))
