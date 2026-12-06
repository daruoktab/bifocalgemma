import importlib.util
from collections.abc import Callable
from typing import NoReturn, cast

import pytest
import torch

from bifocalgemma.models.memory_efficient import (
    attention_tile,
    build_joint_visibility,
    tiled_attention,
)


@pytest.mark.parametrize("width", [256, 512])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_joint_gqa_output_and_gradients_at_native_head_widths(width, dtype):
    torch.manual_seed(19)
    q = torch.randn(1, 4, 7, width, dtype=dtype, requires_grad=True)
    k = torch.randn(1, 1, 12, width, dtype=dtype, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    enc_valid = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
    dec_valid = torch.tensor([[0, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)

    mask = build_joint_visibility(enc_valid, dec_valid, 3)
    # Match native Gemma eager's BF16 score/probability rounding. SDPA accumulates
    # differently and is not the numerical reference for this custom backward.
    expected = attention_tile(q, k, v, mask, width**-0.5, 0.0, True)
    actual = tiled_attention(
        q,
        k,
        v,
        chunk_size=3,
        scaling=width**-0.5,
        encoder_valid=enc_valid,
        decoder_valid=dec_valid,
        window=3,
    )
    tolerance = 0.02 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    expected_grads = torch.autograd.grad(
        expected.float().square().sum(), (q, k, v), retain_graph=True
    )
    grads = torch.autograd.grad(actual.float().square().sum(), (q, k, v))
    for left, right in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(left, right, atol=tolerance, rtol=tolerance)


def test_flex_block_mask_cache_is_scoped_by_batch_and_window(monkeypatch):
    from torch.nn.attention.flex_attention import create_block_mask, create_mask

    from bifocalgemma.models import flex_attention as flex
    from bifocalgemma.models.memory_efficient import mask_tile

    monkeypatch.setattr(flex, "_compiled_mask", create_block_mask)
    device = torch.device("cpu")
    valid = torch.tensor([[True, False, True, True], [False, False, False, False]])
    cache = flex.FlexBlockMaskCache()

    def block_mask(validity, window, cache):
        return flex._get_block_mask(
            2,
            4,
            4,
            device,
            attention_mask={"valid": validity, "bidirectional": False},
            encoder_valid=None,
            decoder_valid=None,
            window=window,
            cache=cache,
        )

    local = block_mask(valid, 2, cache)
    assert local is block_mask(valid, 2, cache)
    assert local is not block_mask(valid, 2, flex.FlexBlockMaskCache())
    assert local is not block_mask(valid, None, cache)
    other_valid = valid.roll(1, dims=-1)
    other = block_mask(other_valid, 2, cache)
    assert local is not other
    for block, validity in ((local, valid), (other, other_valid)):
        actual = create_mask(block.mask_mod, 2, 1, 4, 4, device=device)
        expected = mask_tile({"valid": validity, "bidirectional": False}, None, None, 0, 4, 2)
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="CUDA Triton toolchain required for fused-kernel validation; target Molab preflight also checks this.",
)
@pytest.mark.parametrize("width", [256, 512])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flex_joint_gqa_matches_reference_on_cuda(width, dtype):
    from bifocalgemma.models.flex_attention import fused_attention

    torch.manual_seed(19)
    q = torch.randn(1, 4, 17, width, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(1, 1, 30, width, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    enc = torch.ones(1, 13, device="cuda", dtype=torch.bool)
    dec = torch.ones(1, 17, device="cuda", dtype=torch.bool)
    reference = tiled_attention(
        q, k, v, chunk_size=8, scaling=width**-0.5, encoder_valid=enc, decoder_valid=dec, window=5
    )
    actual = fused_attention(
        q, k, v, scaling=width**-0.5, encoder_valid=enc, decoder_valid=dec, window=5
    )
    tolerance = 0.03 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
    reference_grads = torch.autograd.grad(
        reference.float().square().sum(), (q, k, v), retain_graph=True
    )
    try:
        gradients = torch.autograd.grad(actual.float().square().sum(), (q, k, v))
    except RuntimeError as error:
        if (
            width == 512
            and torch.cuda.get_device_capability() == (8, 6)
            and "out of resource" in str(error)
        ):
            # pytest's outcome decorator loses this signature in ty.
            cast(Callable[[str], NoReturn], pytest.xfail)(
                "Ampere sm86 shared-memory limit: hybrid backend tiles head512."
            )
        raise
    if dtype == torch.bfloat16:
        # Native BF16 rounds scores and probabilities; fused attention accumulates
        # them differently. Check BOTH against FP32 rather than relaxing an
        # elementwise tolerance around near-zero BF16 gradients.
        fp_inputs = [x.detach().float().requires_grad_() for x in (q, k, v)]
        fp_output = attention_tile(
            fp_inputs[0],
            fp_inputs[1],
            fp_inputs[2],
            build_joint_visibility(enc, dec, 5),
            width**-0.5,
            0.0,
            True,
        )
        fp_grads = torch.autograd.grad(fp_output.square().sum(), fp_inputs)
        for candidate in (gradients, reference_grads):
            for grad, truth in zip(candidate, fp_grads, strict=True):
                relative_error = (grad.float() - truth).norm() / truth.norm().clamp_min(1e-8)
                assert torch.isfinite(grad).all() and float(relative_error) < 0.03
    else:
        for left, right in zip(gradients, reference_grads, strict=True):
            torch.testing.assert_close(left, right, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="CUDA Triton toolchain required.",
)
@pytest.mark.parametrize("bidirectional", [False, True])
def test_flex_structured_native_masks_across_sequence_lengths(bidirectional):
    from bifocalgemma.models.flex_attention import fused_attention

    torch.manual_seed(17)
    for length in (7, 35, 17):
        q = torch.randn(1, 4, length, 256, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 1, length, 256, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        valid = torch.ones(1, length, device="cuda", dtype=torch.bool)
        valid[:, :2] = False
        mask = {"valid": valid, "bidirectional": bidirectional}
        reference = tiled_attention(
            q, k, v, chunk_size=8, scaling=256**-0.5, attention_mask=mask, window=5
        )
        actual = fused_attention(q, k, v, scaling=256**-0.5, attention_mask=mask, window=5)
        torch.testing.assert_close(actual, reference, atol=0.03, rtol=0.03)


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="CUDA Triton toolchain required.",
)
def test_flex_backward_head256_sequence_above_small_sequence_branch():
    """Regression: qlen>=32 previously used oversized default backward tiles."""
    from torch.utils.checkpoint import checkpoint

    from bifocalgemma.models.flex_attention import FlexBlockMaskCache, fused_attention

    torch.manual_seed(29)
    tensors = [
        torch.randn(1, heads, 35, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for heads in (4, 1, 1)
    ]
    valid = torch.ones((1, 35), device="cuda", dtype=torch.bool)
    mask = {"valid": valid, "bidirectional": False}
    cache = FlexBlockMaskCache()

    def attention(q, k, v):
        return fused_attention(
            q, k, v, scaling=256**-0.5, attention_mask=mask, window=8, block_mask_cache=cache
        )

    result = checkpoint(attention, *tensors, use_reentrant=False)
    gradients = torch.autograd.grad(result.float().square().sum(), tensors)
    assert len(cache) == 1
    fp = [t.detach().float().requires_grad_() for t in tensors]
    from bifocalgemma.models.memory_efficient import mask_tile

    reference = attention_tile(
        fp[0], fp[1], fp[2], mask_tile(mask, None, None, 0, 35, 8), 256**-0.5, 0.0, True
    )
    truth = torch.autograd.grad(reference.square().sum(), fp)
    for actual, expected in zip(gradients, truth, strict=True):
        error = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-8)
        assert torch.isfinite(actual).all() and float(error) < 0.03


def test_flex_kernel_options_sm120_99kib_tile_contract_and_mutation_cache_invalidation(monkeypatch):
    """Verify exact sm_120 99 KiB FlexAttention tile options and in-place mask mutation safety."""
    from torch.nn.attention.flex_attention import create_block_mask

    from bifocalgemma.models import flex_attention as flex

    opts_256 = flex.flex_kernel_options(256, torch.bfloat16, (12, 0))
    assert opts_256 == {
        "BLOCK_M": 32,
        "BLOCK_N": 32,
        "BLOCK_M1": 32,
        "BLOCK_N1": 32,
        "BLOCK_M2": 32,
        "BLOCK_N2": 32,
        "num_stages": 1,
        "num_warps": 4,
    }
    opts_512 = flex.flex_kernel_options(512, torch.bfloat16, (12, 0))
    assert opts_512 == {
        "BLOCK_M": 32,
        "BLOCK_N": 16,
        "BLOCK_M1": 16,
        "BLOCK_N1": 16,
        "BLOCK_M2": 16,
        "BLOCK_N2": 16,
        "num_stages": 1,
        "num_warps": 4,
    }

    monkeypatch.setattr(flex, "_compiled_mask", create_block_mask)
    cache = flex.FlexBlockMaskCache()
    valid = torch.ones((2, 8), dtype=torch.bool)
    bm_default = flex._get_block_mask(
        2,
        8,
        8,
        torch.device("cpu"),
        attention_mask={"valid": valid, "bidirectional": True},
        encoder_valid=None,
        decoder_valid=None,
        window=4,
        cache=cache,
    )
    assert bm_default.BLOCK_SIZE == (128, 128)
    bm_custom = flex._get_block_mask(
        2,
        8,
        8,
        torch.device("cpu"),
        attention_mask={"valid": valid, "bidirectional": True},
        encoder_valid=None,
        decoder_valid=None,
        window=4,
        cache=cache,
        block_size=(64, 64),
    )
    assert bm_default is not bm_custom
    assert len(cache) == 2

    # In-place mutation increments tensor._version and must miss cache rather than reusing stale mask
    valid[0, :3] = False
    bm_mutated = flex._get_block_mask(
        2,
        8,
        8,
        torch.device("cpu"),
        attention_mask={"valid": valid, "bidirectional": True},
        encoder_valid=None,
        decoder_valid=None,
        window=4,
        cache=cache,
    )
    assert bm_mutated is not bm_default
    assert bm_mutated.BLOCK_SIZE == (128, 128)


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="CUDA Triton toolchain required.",
)
def test_flex_attention_sm120_options_cross_and_dynamic_shapes_zero_recompiles_on_cuda():
    """Compiled dynamic FlexAttention matches _TiledAttention on D=256/512 self+cross masks
    (including wholly masked rows) and stabilizes with zero steady-state Dynamo recompiles.
    """
    from torch._dynamo.utils import counters

    from bifocalgemma.models.flex_attention import FlexBlockMaskCache, fused_attention

    device = torch.device("cuda")
    dtype = torch.bfloat16

    shared_cross_cache = FlexBlockMaskCache()
    q_valid = torch.ones((2, 48), device=device, dtype=torch.bool)
    q_valid[0, :5] = False
    enc_valid = torch.ones((2, 64), device=device, dtype=torch.bool)
    enc_valid[0, :7] = False
    enc_valid[1, :] = False  # wholly masked encoder row
    cross_spec = {"cross": True, "encoder_valid": enc_valid, "query_valid": q_valid}

    for head_dim in (256, 512):
        scale = head_dim**-0.5
        q = torch.randn(2, 4, 48, head_dim, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(2, 2, 64, head_dim, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(2, 2, 64, head_dim, device=device, dtype=dtype, requires_grad=True)

        q_ref = q.detach().clone().requires_grad_(True)
        k_ref = k.detach().clone().requires_grad_(True)
        v_ref = v.detach().clone().requires_grad_(True)
        grad_out = torch.randn_like(q)

        out_flex = fused_attention(
            q, k, v, scaling=scale, attention_mask=cross_spec, block_mask_cache=shared_cross_cache
        )
        out_flex_repeat = fused_attention(
            q, k, v, scaling=scale, attention_mask=cross_spec, block_mask_cache=shared_cross_cache
        )
        # Both D=256 and D=512 share a single (128, 128) BlockMask entry!
        assert len(shared_cross_cache) == 1
        assert next(iter(shared_cross_cache.values())).BLOCK_SIZE == (128, 128)
        torch.testing.assert_close(out_flex, out_flex_repeat, atol=0.0, rtol=0.0)
        assert bool((out_flex[1] == 0.0).all())

        out_ref = tiled_attention(
            q_ref,
            k_ref,
            v_ref,
            chunk_size=16,
            scaling=scale,
            attention_mask=cross_spec,
            backend="tiled_eager_fp32",
        )
        torch.testing.assert_close(out_flex, out_ref, atol=3e-2, rtol=3e-2)
        grads_flex = torch.autograd.grad((out_flex * grad_out).sum(), (q, k, v))
        grads_ref = torch.autograd.grad((out_ref * grad_out).sum(), (q_ref, k_ref, v_ref))
        for gf, gr in zip(grads_flex, grads_ref, strict=True):
            assert bool(torch.isfinite(gf).all())
            torch.testing.assert_close(gf, gr, atol=3e-2, rtol=3e-2)

    # Dynamic shape sweep (qlen > 128, klen > 128 so 128x128 BlockMask has >=2 blocks):
    # after initial B=1 and B>=2 dynamic warmup, unseen shapes execute with zero recompiles.
    warmup_and_steady_shapes = [
        (2, 160, 192),
        (1, 192, 224),
        (3, 173, 291),
        (2, 205, 330),
        (2, 185, 299),
        (1, 227, 343),
        (2, 211, 337),
    ]
    unique_graph_counts: list[int] = []
    for bsz, qlen, klen in warmup_and_steady_shapes:
        mb_cache = FlexBlockMaskCache()
        qv = torch.ones((bsz, qlen), device=device, dtype=torch.bool)
        qv[0, :3] = False
        ev = torch.ones((bsz, klen), device=device, dtype=torch.bool)
        ev[0, :4] = False
        q_dyn = torch.randn(bsz, 4, qlen, 256, device=device, dtype=dtype, requires_grad=True)
        ks_dyn = torch.randn(bsz, 2, qlen, 256, device=device, dtype=dtype, requires_grad=True)
        vs_dyn = torch.randn(bsz, 2, qlen, 256, device=device, dtype=dtype, requires_grad=True)
        kc_dyn = torch.randn(bsz, 2, klen, 256, device=device, dtype=dtype, requires_grad=True)
        vc_dyn = torch.randn(bsz, 2, klen, 256, device=device, dtype=dtype, requires_grad=True)

        self_out = fused_attention(
            q_dyn,
            ks_dyn,
            vs_dyn,
            scaling=256**-0.5,
            attention_mask={"valid": qv, "bidirectional": True},
            window=32,
            block_mask_cache=mb_cache,
        )
        cross_out = fused_attention(
            q_dyn,
            kc_dyn,
            vc_dyn,
            scaling=256**-0.5,
            attention_mask={"cross": True, "encoder_valid": ev, "query_valid": qv},
            block_mask_cache=mb_cache,
        )
        assert len(mb_cache) == 2
        (self_out.sum() + cross_out.sum()).backward()
        unique_graph_counts.append(counters["stats"]["unique_graphs"])

    # Last 3 unseen shapes must execute with zero new Dynamo graphs
    assert unique_graph_counts[-1] == unique_graph_counts[-3]
