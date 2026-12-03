"""Unit tests for unified-diff hunk-header span weighting and v4 loss reduction defaults."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from bifocalgemma import config
from bifocalgemma.training.objectives import (
    DEFAULT_DIFF_ADD_TOKEN_IDS,
    DEFAULT_DIFF_DEL_TOKEN_IDS,
    DEFAULT_DIFF_HUNK_CLOSE_TOKEN_IDS,
    DEFAULT_DIFF_HUNK_OPEN_TOKEN_IDS,
    DEFAULT_DIFF_NEWLINE_TOKEN_IDS,
    compute_diff_token_weights,
    compute_step_loss,
    resolve_diff_token_ids,
)


def test_resolve_diff_token_ids_includes_hunk_span_and_newline_tokens():
    defaults = resolve_diff_token_ids(None)
    assert defaults["hunk_open_token_ids"] == DEFAULT_DIFF_HUNK_OPEN_TOKEN_IDS
    assert defaults["hunk_close_token_ids"] == DEFAULT_DIFF_HUNK_CLOSE_TOKEN_IDS
    assert defaults["newline_token_ids"] == DEFAULT_DIFF_NEWLINE_TOKEN_IDS

    mapping = {
        "+": [11],
        " +": [12],
        "-": [21],
        " -": [22],
        "diff": [31],
        "---": [32],
        "+++": [33],
        "@@": [34],
        " @@": [35],
        " --": [36],
        "git": [37],
        "\n": [40],
    }

    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return mapping.get(text, [99, 100])

    resolved = resolve_diff_token_ids(_FakeTok())
    assert resolved["hunk_open_token_ids"] == (34,)
    assert resolved["hunk_close_token_ids"] == (35, 34)
    assert resolved["newline_token_ids"] == (40,)


def test_hunk_span_weight_boosts_hunk_header_counts_without_leaking_to_code_body():
    open_id = DEFAULT_DIFF_HUNK_OPEN_TOKEN_IDS[0]  # 10379 ('@@')
    close_id = DEFAULT_DIFF_HUNK_CLOSE_TOKEN_IDS[0]  # 15338 (' @@')
    nl_id = DEFAULT_DIFF_NEWLINE_TOKEN_IDS[0]  # 107 ('\n')
    add_id = DEFAULT_DIFF_ADD_TOKEN_IDS[0]
    inline_add_id = DEFAULT_DIFF_ADD_TOKEN_IDS[1]  # ' +'
    del_id = DEFAULT_DIFF_DEL_TOKEN_IDS[0]
    inline_del_id = DEFAULT_DIFF_DEL_TOKEN_IDS[1]  # ' -'
    digit_1, digit_2, comma, digit_5, digit_6 = 236770, 236778, 236764, 236810, 236825
    code_tok = 5000

    # Prefix (-100, -100) + `@@ -12,5 +12,6 @@\n-old\n+new\n x = "@@ 1 @@"`
    labels = torch.tensor(
        [
            [
                -100,
                -100,
                open_id,
                inline_del_id,
                digit_1,
                digit_2,
                comma,
                digit_5,
                inline_add_id,
                digit_1,
                digit_2,
                comma,
                digit_6,
                close_id,
                nl_id,
                del_id,
                code_tok,
                nl_id,
                add_id,
                code_tok,
                nl_id,
                code_tok,
                open_id,
                digit_1,
                close_id,
            ]
        ],
        dtype=torch.long,
    )
    weights = compute_diff_token_weights(labels, task_types=["repair"])
    valid = labels != -100
    assert float(weights[valid].mean().item()) == pytest.approx(1.0, rel=1e-5)
    assert float(weights[0, 0]) == 0.0
    assert float(weights[0, 1]) == 0.0

    # Every token inside the start-of-target `@@ -12,5 +12,6 @@` span (indices 2..13),
    # including ` -`, ` +`, digits, comma, opening `@@`, and closing ` @@`, gets identical
    # highest weight (`hunk_span_weight=2.0` pre-normalization).
    hunk_span = weights[0, 2:14]
    torch.testing.assert_close(hunk_span, torch.full_like(hunk_span, float(hunk_span[0])))

    add_w = float(weights[0, 18])
    del_w = float(weights[0, 15])
    ctx_w = float(weights[0, 16])
    assert float(hunk_span[0]) > add_w > del_w > ctx_w

    # Mid-line `@@ 1 @@` at indices 22..24 must NOT trigger hunk_span_weight!
    assert float(weights[0, 23]) == pytest.approx(ctx_w, rel=1e-6)
    assert float(weights[0, 22]) < del_w  # hdr_weight (1.1) < del_weight (1.2)

    # Non-repair tasks stay strictly uniform 1.0 even with identical tokens
    qa_weights = compute_diff_token_weights(labels, task_types=["qa"])
    torch.testing.assert_close(
        qa_weights[valid], torch.ones_like(qa_weights[valid]), rtol=0, atol=0
    )


def test_hunk_span_weight_requires_same_line_close_and_computes_step_loss_with_length_cap():
    open_id = DEFAULT_DIFF_HUNK_OPEN_TOKEN_IDS[0]
    close_id = DEFAULT_DIFF_HUNK_CLOSE_TOKEN_IDS[0]
    nl_id = DEFAULT_DIFF_NEWLINE_TOKEN_IDS[0]
    add_id = DEFAULT_DIFF_ADD_TOKEN_IDS[0]
    del_id = DEFAULT_DIFF_DEL_TOKEN_IDS[0]
    digit_tok = 236770

    # Cross-newline `@@ ... \n ...  @@` must NOT be treated as a hunk header span.
    labels = torch.tensor(
        [[open_id, digit_tok, nl_id, close_id, add_id, del_id]],
        dtype=torch.long,
    )
    weights = compute_diff_token_weights(labels, task_types=["repair"])
    assert float(weights[0, 4]) > float(weights[0, 5]) > float(weights[0, 0]) > float(weights[0, 1])

    # Default config wires length_capped (cap=256) into compute_step_loss.
    assert config.LOSS_REDUCTION == "length_capped"
    assert config.LOSS_LENGTH_CAP == 256

    class _TinyLossStub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = None
            self.lm_head = torch.nn.Linear(8, 32, bias=False)
            self.loss_chunk_size = 4
            self.diff_token_ids = resolve_diff_token_ids(None)

        def _decode_hidden(self, dec_ids, dec_mask, enc_states, enc_mask):
            return torch.randn(dec_ids.shape[0], dec_ids.shape[1], 8, dtype=torch.float32)

    stub = _TinyLossStub()
    batch = SimpleNamespace(
        decoder_input_ids=torch.zeros((1, 6), dtype=torch.long),
        decoder_attention_mask=torch.ones((1, 6), dtype=torch.bool),
        labels=torch.tensor([[1, 2, 3, 4, 5, -100]], dtype=torch.long),
        task_types=["repair"],
        is_unified_diff=[False],
    )
    loss = compute_step_loss(stub, batch)
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
