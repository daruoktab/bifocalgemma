"""Structured masks and sm_120-safe 99 KiB kernel options for compiled FlexAttention."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask, FlexKernelOptions

FlexBlockMaskCache = dict[tuple[object, ...], "BlockMask"]

_DYNAMO_MIN_CACHE_LIMIT = 64
_MASK_PAD_MULTIPLE = 128
_DEFAULT_BLOCK_MASK_SIZE: tuple[int, int] = (128, 128)

_compiled_flex: Any = None
_compiled_mask: Any = None
_SCALAR_INT32_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _ensure_dynamo_limits() -> None:
    """Ensure torch._dynamo cache limits accommodate all static attention mask patterns."""
    import torch._dynamo as dynamo

    dynamo_cfg: Any = dynamo.config
    if int(getattr(dynamo_cfg, "cache_size_limit", 0)) < _DYNAMO_MIN_CACHE_LIMIT:
        setattr(dynamo_cfg, "cache_size_limit", _DYNAMO_MIN_CACHE_LIMIT)
    if hasattr(dynamo_cfg, "recompile_limit"):
        if int(getattr(dynamo_cfg, "recompile_limit", 0)) < _DYNAMO_MIN_CACHE_LIMIT:
            setattr(dynamo_cfg, "recompile_limit", _DYNAMO_MIN_CACHE_LIMIT)
    if hasattr(dynamo_cfg, "accumulated_cache_size_limit"):
        if int(getattr(dynamo_cfg, "accumulated_cache_size_limit", 0)) < (
            _DYNAMO_MIN_CACHE_LIMIT * 4
        ):
            setattr(dynamo_cfg, "accumulated_cache_size_limit", _DYNAMO_MIN_CACHE_LIMIT * 4)


def _scalar_int32(device: torch.device, value: int) -> torch.Tensor:
    """Return a persistent 0-D int32 tensor on `device` so mask_mod closures capture only tensors."""
    if device.type == "cpu":
        return torch.tensor(value, device=device, dtype=torch.int32)
    key = (device, value)
    cached = _SCALAR_INT32_CACHE.get(key)
    if cached is None:
        cached = torch.tensor(value, device=device, dtype=torch.int32)
        if len(_SCALAR_INT32_CACHE) < 128:
            _SCALAR_INT32_CACHE[key] = cached
    return cached


def _pad_valid_mask(
    valid: torch.Tensor,
    min_len: int,
    *,
    left_pad: int = 0,
    multiple: int = _MASK_PAD_MULTIPLE,
) -> torch.Tensor:
    """Pad a [B, L] validity mask with False to a tile-aligned length so tail indices never OOB."""
    bool_valid = valid if valid.dtype == torch.bool else valid.to(dtype=torch.bool)
    total_len = left_pad + bool_valid.shape[1]
    aligned_len = ((max(total_len, min_len, 1) + multiple - 1) // multiple) * multiple
    right_pad = aligned_len - total_len
    if left_pad > 0 or right_pad > 0:
        return F.pad(bool_valid, (left_pad, right_pad), value=False)
    return bool_valid


def _tensor_cache_token(tensor: torch.Tensor) -> tuple[object, ...]:
    """Build a hash/equality-safe cache identity tuple for a mask tensor, including mutation version."""
    return (
        id(tensor),
        tensor.device,
        tensor.data_ptr(),
        int(tensor.storage_offset()),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor._version,
    )


def flex_kernel_options(
    head_dim: int,
    dtype: torch.dtype,
    capability: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Return 99 KiB SRAM-safe FlexAttention Triton tile options validated for sm_120 Blackwell."""
    _ = capability
    if dtype == torch.float32:
        return {
            "BLOCK_M": 16,
            "BLOCK_N": 16,
            "BLOCK_M1": 16,
            "BLOCK_N1": 16,
            "BLOCK_M2": 16,
            "BLOCK_N2": 16,
            "num_stages": 1,
            "num_warps": 4,
        }
    if head_dim <= 256:
        return {
            "BLOCK_M": 32,
            "BLOCK_N": 32,
            "BLOCK_M1": 32,
            "BLOCK_N1": 32,
            "BLOCK_M2": 32,
            "BLOCK_N2": 32,
            "num_stages": 1,
            "num_warps": 4,
        }
    return {
        "BLOCK_M": 32,
        "BLOCK_N": 16,
        "BLOCK_M1": 16,
        "BLOCK_N1": 16,
        "BLOCK_M2": 16,
        "BLOCK_N2": 16,
        "num_stages": 1,
        "num_warps": 4,
    }


def _make_bi_full_mask_mod(valid_pad: torch.Tensor):
    def _bi_full_mask_mod(
        b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor
    ) -> torch.Tensor:
        return valid_pad[b, q] & valid_pad[b, kv]

    return _bi_full_mask_mod


def _make_bi_slide_mask_mod(valid_pad: torch.Tensor, win_t: torch.Tensor):
    def _bi_slide_mask_mod(
        b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor
    ) -> torch.Tensor:
        return valid_pad[b, q] & valid_pad[b, kv] & ((kv - q).abs() <= win_t)

    return _bi_slide_mask_mod


def _make_causal_full_mask_mod(valid_pad: torch.Tensor):
    def _causal_full_mask_mod(
        b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor
    ) -> torch.Tensor:
        return valid_pad[b, q] & valid_pad[b, kv] & (kv <= q)

    return _causal_full_mask_mod


def _make_causal_slide_mask_mod(valid_pad: torch.Tensor, win_t: torch.Tensor):
    def _causal_slide_mask_mod(
        b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor
    ) -> torch.Tensor:
        return valid_pad[b, q] & valid_pad[b, kv] & (kv <= q) & ((q - kv) < win_t)

    return _causal_slide_mask_mod


def _make_cross_mask_mod(q_valid_pad: torch.Tensor, enc_valid_pad: torch.Tensor):
    def _cross_mask_mod(
        b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor
    ) -> torch.Tensor:
        return q_valid_pad[b, q] & enc_valid_pad[b, kv]

    return _cross_mask_mod


def _make_joint_full_mask_mod(dec_valid_pad: torch.Tensor, joint_cross_valid_pad: torch.Tensor):
    def _joint_full_mask_mod(
        b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor
    ) -> torch.Tensor:
        self_ok = dec_valid_pad[b, kv] & (kv <= q)
        return dec_valid_pad[b, q] & (self_ok | joint_cross_valid_pad[b, kv])

    return _joint_full_mask_mod


def _make_joint_slide_mask_mod(
    dec_valid_pad: torch.Tensor,
    joint_cross_valid_pad: torch.Tensor,
    win_t: torch.Tensor,
):
    def _joint_slide_mask_mod(
        b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor
    ) -> torch.Tensor:
        self_ok = dec_valid_pad[b, kv] & (kv <= q) & ((q - kv) < win_t)
        return dec_valid_pad[b, q] & (self_ok | joint_cross_valid_pad[b, kv])

    return _joint_slide_mask_mod


def _get_block_mask(
    batch: int,
    qlen: int,
    klen: int,
    device: torch.device,
    *,
    attention_mask: dict[str, Any] | None,
    encoder_valid: torch.Tensor | None,
    decoder_valid: torch.Tensor | None,
    window: int | None,
    cache: FlexBlockMaskCache | None,
    block_size: tuple[int, int] | None = None,
) -> BlockMask:
    win_val = window if window else 0
    resolved_block_size = block_size if block_size is not None else _DEFAULT_BLOCK_MASK_SIZE
    key: tuple[object, ...] = (batch, qlen, klen, device, win_val, resolved_block_size)

    if encoder_valid is not None:
        assert decoder_valid is not None
        key += (
            "joint",
            _tensor_cache_token(encoder_valid),
            _tensor_cache_token(decoder_valid),
        )
    elif isinstance(attention_mask, dict) and attention_mask.get("cross"):
        enc_v = attention_mask["encoder_valid"]
        q_v = attention_mask.get("query_valid")
        key += (
            "cross",
            _tensor_cache_token(enc_v),
            _tensor_cache_token(q_v) if isinstance(q_v, torch.Tensor) else None,
        )
    elif isinstance(attention_mask, dict) and "valid" in attention_mask:
        key += (
            "self",
            _tensor_cache_token(attention_mask["valid"]),
            bool(attention_mask["bidirectional"]),
        )
    else:
        raise ValueError("FlexAttention requires a structured visibility mask.")

    if cache is not None and key in cache:
        return cache[key]

    max_len = max(qlen, klen, 1)
    multiple = max(_MASK_PAD_MULTIPLE, resolved_block_size[0], resolved_block_size[1])

    if encoder_valid is not None:
        assert decoder_valid is not None
        dec_dev = decoder_valid.to(device=device, dtype=torch.bool)
        enc_dev = encoder_valid.to(device=device, dtype=torch.bool)
        dec_pad = _pad_valid_mask(dec_dev[:, :qlen], max_len, multiple=multiple)
        cross_len = max(0, min(enc_dev.shape[1], klen - qlen))
        joint_cross_pad = _pad_valid_mask(
            enc_dev[:, :cross_len],
            max_len,
            left_pad=qlen,
            multiple=multiple,
        )
        if win_val > 0:
            visibility = _make_joint_slide_mask_mod(
                dec_pad, joint_cross_pad, _scalar_int32(device, win_val)
            )
        else:
            visibility = _make_joint_full_mask_mod(dec_pad, joint_cross_pad)
    elif isinstance(attention_mask, dict) and attention_mask.get("cross"):
        enc_dev = attention_mask["encoder_valid"].to(device=device, dtype=torch.bool)
        q_raw = attention_mask.get("query_valid")
        if isinstance(q_raw, torch.Tensor):
            q_dev = q_raw.to(device=device, dtype=torch.bool)[:, :qlen]
        else:
            q_dev = torch.ones((batch, qlen), device=device, dtype=torch.bool)
        q_pad = _pad_valid_mask(q_dev, max_len, multiple=multiple)
        enc_pad = _pad_valid_mask(enc_dev[:, :klen], max_len, multiple=multiple)
        visibility = _make_cross_mask_mod(q_pad, enc_pad)
    else:
        assert attention_mask is not None
        valid_dev = attention_mask["valid"].to(device=device, dtype=torch.bool)[:, :max_len]
        valid_pad = _pad_valid_mask(valid_dev, max_len, multiple=multiple)
        bidirectional = bool(attention_mask["bidirectional"])
        if bidirectional:
            if win_val > 0:
                visibility = _make_bi_slide_mask_mod(valid_pad, _scalar_int32(device, win_val))
            else:
                visibility = _make_bi_full_mask_mod(valid_pad)
        else:
            if win_val > 0:
                visibility = _make_causal_slide_mask_mod(valid_pad, _scalar_int32(device, win_val))
            else:
                visibility = _make_causal_full_mask_mod(valid_pad)

    from torch.nn.attention.flex_attention import create_block_mask

    _ensure_dynamo_limits()
    global _compiled_mask
    if _compiled_mask is not None:
        mask_builder = _compiled_mask
    elif device.type == "cuda":
        _compiled_mask = torch.compile(create_block_mask, dynamic=True)
        mask_builder = _compiled_mask
    else:
        mask_builder = create_block_mask
    block_mask = mask_builder(
        visibility,
        B=batch,
        H=None,
        Q_LEN=qlen,
        KV_LEN=klen,
        device=str(device),
        BLOCK_SIZE=resolved_block_size,
    )
    if cache is not None:
        cache[key] = block_mask
    return block_mask


def fused_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scaling: float,
    attention_mask: dict[str, Any] | None = None,
    encoder_valid: torch.Tensor | None = None,
    decoder_valid: torch.Tensor | None = None,
    window: int | None = None,
    block_mask_cache: FlexBlockMaskCache | None = None,
) -> torch.Tensor:
    from torch.nn.attention.flex_attention import flex_attention

    if query.device.type != "cuda":
        raise ValueError("Production FlexAttention requires CUDA.")
    if key.shape[2] == 0:
        return query.new_zeros((query.shape[0], query.shape[1], query.shape[2], value.shape[-1]))

    _ensure_dynamo_limits()
    global _compiled_flex
    if _compiled_flex is None:
        _compiled_flex = torch.compile(flex_attention, dynamic=True)

    options = flex_kernel_options(
        query.shape[-1],
        query.dtype,
        torch.cuda.get_device_capability(query.device),
    )
    block_mask = _get_block_mask(
        query.shape[0],
        query.shape[2],
        key.shape[2],
        query.device,
        attention_mask=attention_mask,
        encoder_valid=encoder_valid,
        decoder_valid=decoder_valid,
        window=window,
        cache=block_mask_cache,
        block_size=_DEFAULT_BLOCK_MASK_SIZE,
    )
    k_cast = key if key.dtype == query.dtype else key.to(query.dtype)
    v_cast = value if value.dtype == query.dtype else value.to(query.dtype)
    out = _compiled_flex(
        query,
        k_cast,
        v_cast,
        block_mask=block_mask,
        scale=scaling,
        enable_gqa=(query.shape[1] != k_cast.shape[1]),
        kernel_options=cast("FlexKernelOptions", options),
    )
    return cast(torch.Tensor, out)
