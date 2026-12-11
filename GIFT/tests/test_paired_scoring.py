from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alignment_study.scoring import numeric_score


class NumericDecoder(nn.Module):
    device = torch.device("cpu")

    def generate(self, **inputs):
        assert inputs["max_length"] == 16
        assert "labels" not in inputs
        assert "decoder_attention_mask" not in inputs
        return inputs["input_ids"]


class Tokenizer:
    def __init__(self, responses):
        self.responses = responses

    def batch_decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return self.responses


def evaluate(responses):
    batch = {"input_ids": torch.ones(2, 4), "labels": torch.ones(2, 7),
             "decoder_attention_mask": torch.ones(2, 7)}
    rows = [{"label": 1.5}, {"label": -2.}]
    return numeric_score(NumericDecoder(), [batch], Tokenizer(responses), rows)[0]


def test_full_rmse_retains_systematic_bias():
    metrics = evaluate(["3.5", "0e+00"])
    assert metrics["score"] == metrics["rmse_standard"] == 2
    assert metrics["residual_std_ddof1"] == 0
    assert metrics["ratio"] == 1


def test_missing_numeric_output_keeps_coverage_and_invalidates_full_score():
    metrics = evaluate(["-1.5", "not a number 12"])
    assert np.isnan(metrics["score"])
    assert metrics["rmse_standard"] == 3
    assert metrics["ratio"] == .5
