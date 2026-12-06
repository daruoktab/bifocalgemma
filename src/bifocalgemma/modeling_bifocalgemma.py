# mypy: disable-error-code="override"
"""Hugging Face standard PreTrainedModel implementation for BifocalGemma."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, cast

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    Gemma4TextConfig,
    Gemma4TextModel,
    PreTrainedModel,
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextAttention,
    Gemma4TextDecoderLayer,
    apply_rotary_pos_emb,
    repeat_kv,
)

from bifocalgemma.config import ExperimentSpec
from bifocalgemma.configuration_bifocalgemma import BifocalGemmaConfig, native_config
from bifocalgemma.contracts import ModelOutput, Seq2SeqBatch, TokenizedRepairExample
from bifocalgemma.data.collator import RepairCollator
from bifocalgemma.models.bridge import NormalizedAlignment, SwiGLUDualGateBridge
from bifocalgemma.models.checkpoint_transfer import transfer_text_checkpoint
from bifocalgemma.models.cross_attention import (
    FullCrossCachedAttention,
    configure_full_rank_cross_attention,
    precompute_decoder_cross_kv,
)
from bifocalgemma.models.inference_cache import InferenceCache
from bifocalgemma.models.memory_efficient import (
    TiledEncoderAttention,
    build_joint_visibility,
    dynamic_layer_checkpointing,
)
from bifocalgemma.training.memory_probe import ProbeLoRALinear
from bifocalgemma.training.objectives import (
    chunked_linear_cross_entropy,
    is_cross_bridge_parameter,
    patch_cross_entropy,
)

logger = logging.getLogger(__name__)


def _resolve_backbone_weights(
    path_or_id: str | Path,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
) -> Path:
    p = Path(path_or_id)
    if p.is_file():
        return p
    if p.is_dir():
        cand = p / "model.safetensors"
        if cand.is_file():
            return cand
        safes = sorted(p.glob("*.safetensors"))
        if safes:
            return safes[0]
        bins = sorted(p.glob("pytorch_model*.bin"))
        if bins:
            return bins[0]

    # Try Hugging Face Hub download or cache
    try:
        from huggingface_hub import hf_hub_download

        resolved = hf_hub_download(
            repo_id=str(path_or_id),
            filename="model.safetensors",
            cache_dir=cache_dir,
            token=token,
        )
        return Path(resolved)
    except Exception as exc:
        import os

        hub_cache = (
            Path(cache_dir) if cache_dir else Path(os.path.expanduser("~/.cache/huggingface/hub"))
        )
        repo_dir = hub_cache / f"models--{str(path_or_id).replace('/', '--')}"
        if repo_dir.is_dir():
            safes = sorted(repo_dir.glob("**/model.safetensors"))
            if safes:
                return safes[0]
        raise FileNotFoundError(
            f"Could not resolve pretrained backbone weights for {path_or_id!r}: {exc}"
        ) from exc


class BifocalGemmaPreTrainedModel(PreTrainedModel):
    """Base class for all BifocalGemma PreTrainedModel architectures."""

    config_class = BifocalGemmaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = [
        "Gemma4TextDecoderLayer",
        "SwiGLUDualGateBridge",
        "FullCrossTiledAttention",
        "FullCrossCachedAttention",
        "TiledEncoderAttention",
    ]
    _tied_weights_keys = {"lm_head.weight": "decoder.embed_tokens.weight"}

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, SwiGLUDualGateBridge):
            module._reset_parameters()
            return
        std = getattr(self.config, "initializer_range", 0.02)
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class BifocalGemmaForCausalLM(BifocalGemmaPreTrainedModel):
    """Full-featured standalone Hugging Face BifocalGemma Causal LM.

    Combines a bidirectional long-context encoder (32k), non-linear SwiGLU dual-gate bridge,
    and decoupled cross-attention causal decoder (8k) into an intact, unified PreTrainedModel.
    Provides standard save_pretrained() and from_pretrained() with automatic LoRA consolidation
    (merge_and_unload) into clean model.safetensors artifacts.
    """

    def __init__(self, config: BifocalGemmaConfig) -> None:
        super().__init__(config)
        self.config = config

        # 1. Instantiate decoder text backbone
        dec_cfg = (
            Gemma4TextConfig.from_dict(config.decoder_config)
            if isinstance(config.decoder_config, dict)
            else config.decoder_config
        )
        dec_cfg._attn_implementation = "eager"
        self.decoder = Gemma4TextModel(dec_cfg)

        # 2. Instantiate encoder text backbone if configured
        if config.encoder_config is not None and config.encoder_size != "none":
            enc_cfg = (
                Gemma4TextConfig.from_dict(config.encoder_config)
                if isinstance(config.encoder_config, dict)
                else config.encoder_config
            )
            enc_cfg._attn_implementation = "eager"
            self.encoder: Gemma4TextModel | None = Gemma4TextModel(enc_cfg)
            self.encoder_projection: nn.Module | None = SwiGLUDualGateBridge(
                d_enc=config.d_enc,
                d_dec=config.d_dec,
                d_mid=config.d_mid,
                init_rms_scale=config.init_rms_scale,
            )
        else:
            self.encoder = None
            self.encoder_projection = None
            self._tied_weights_keys = {"lm_head.weight": "decoder.embed_tokens.weight"}

        # 3. LM head
        self.config.vocab_size = dec_cfg.vocab_size
        self.lm_head = nn.Linear(config.d_dec, dec_cfg.vocab_size, bias=False)
        # Transformers caches this mapping at the start of post_init(), before
        # calling tie_weights(recompute_mapping=False). Set the complete instance
        # policy now so a default class mapping cannot alias an independent encoder.
        self._tied_weights_keys = {}
        if config.tie_word_embeddings:
            self._tied_weights_keys["lm_head.weight"] = "decoder.embed_tokens.weight"
        if (
            self.encoder is not None
            and config.tie_encoder_decoder_words
            and config.d_enc == config.d_dec
        ):
            self._tied_weights_keys["encoder.embed_tokens.weight"] = "decoder.embed_tokens.weight"

        # 4. Run HF post_init BEFORE configuring bridge & cross-attention so _init_weights
        #    cannot overwrite SwiGLUDualGateBridge eye/orthogonal w_res or scaled w_down weights.
        self.loss_chunk_size = 128
        self.post_init()

        # 5. Configure full-rank decoupled cross attention on decoder layers and preserve bridge init
        configure_full_rank_cross_attention(self)
        if isinstance(self.encoder_projection, SwiGLUDualGateBridge):
            self.encoder_projection._reset_parameters()
            for sub in self.encoder_projection.modules():
                setattr(sub, "_is_hf_initialized", True)

        # 6. Configure structured tiled attention on encoder (and baseline decoder) to avoid 4D masks
        self._configure_structured_self_attention(query_chunk_size=128)

        # 7. Tie embeddings
        self._tie_words()

    @staticmethod
    def _resolve_layer_attention_backend(attn: Any, attention_backend: str) -> str:
        """Return configured attention backend; SDPA now enforces fused O(N) CUDA kernels even for head_dim > 256."""
        return attention_backend

    def _configure_structured_self_attention(
        self, query_chunk_size: int = 128, attention_backend: str = "sdpa"
    ) -> None:
        """Install structured tiled self-attention on encoder (and baseline decoder) so 1D valid masks work without 4D mask materialization."""
        import copy

        if self.encoder is not None:
            for layer in self.encoder.layers:
                attn = layer.self_attn
                layer_backend = self._resolve_layer_attention_backend(attn, attention_backend)
                if not isinstance(attn, TiledEncoderAttention):
                    tiled = copy.copy(attn)
                    object.__setattr__(tiled, "__class__", TiledEncoderAttention)
                    object.__setattr__(tiled, "query_chunk_size", query_chunk_size)
                    object.__setattr__(tiled, "attention_backend", layer_backend)
                    object.__setattr__(tiled, "structured_masks", True)
                    layer.self_attn = cast(Any, tiled)
                else:
                    object.__setattr__(attn, "query_chunk_size", query_chunk_size)
                    object.__setattr__(attn, "attention_backend", layer_backend)
                    object.__setattr__(attn, "structured_masks", True)

        if self.decoder is not None and self.encoder is None:
            for layer in self.decoder.layers:
                attn = layer.self_attn
                layer_backend = self._resolve_layer_attention_backend(attn, attention_backend)
                if not isinstance(attn, TiledEncoderAttention):
                    tiled = copy.copy(attn)
                    object.__setattr__(tiled, "__class__", TiledEncoderAttention)
                    object.__setattr__(tiled, "query_chunk_size", query_chunk_size)
                    object.__setattr__(tiled, "attention_backend", layer_backend)
                    object.__setattr__(tiled, "structured_masks", True)
                    layer.self_attn = cast(Any, tiled)
                else:
                    object.__setattr__(attn, "query_chunk_size", query_chunk_size)
                    object.__setattr__(attn, "attention_backend", layer_backend)
                    object.__setattr__(attn, "structured_masks", True)

    def tie_weights(self, *args: Any, **kwargs: Any) -> None:
        """Tie weights cleanly, excluding encoder unless explicitly configured and dimensions match."""
        tie_enc_dec = (
            getattr(self, "encoder", None) is not None
            and getattr(self.config, "tie_encoder_decoder_words", False)
            and getattr(self.config, "d_enc", None) == getattr(self.config, "d_dec", None)
        )
        tied: dict[str, str] = {}
        if getattr(self.config, "tie_word_embeddings", True):
            tied["lm_head.weight"] = "decoder.embed_tokens.weight"
        if tie_enc_dec:
            tied["encoder.embed_tokens.weight"] = "decoder.embed_tokens.weight"
        self._tied_weights_keys = tied
        super().tie_weights(*args, **kwargs)

    def _tie_words(self) -> None:
        """Tie decoder word embeddings to lm_head and optionally encoder embeddings."""
        if getattr(self.config, "tie_word_embeddings", True):
            self.lm_head.weight = self.decoder.embed_tokens.weight
        if (
            self.encoder is not None
            and getattr(self.config, "tie_encoder_decoder_words", False)
            and getattr(self.config, "d_enc", None) == getattr(self.config, "d_dec", None)
            and hasattr(self.encoder, "embed_tokens")
        ):
            self.encoder.embed_tokens.weight = self.decoder.embed_tokens.weight

    def _apply(self, fn: Callable[..., Any], recurse: bool = True) -> BifocalGemmaForCausalLM:
        super()._apply(fn, recurse=recurse)
        for name, param in self.named_parameters():
            if (
                is_cross_bridge_parameter(name) or name.endswith((".lora_A", ".lora_B"))
            ) and param.dtype in (
                torch.bfloat16,
                torch.float16,
            ):
                param.data = param.data.float()
                if param.grad is not None and param.grad.dtype in (torch.bfloat16, torch.float16):
                    param.grad.data = param.grad.data.float()
        self._tie_words()
        return self

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> torch.nn.modules.module._IncompatibleKeys:
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._tie_words()
        return result

    def merge_and_unload(self) -> BifocalGemmaForCausalLM:
        """Merge all active LoRA parameters (ProbeLoRALinear or PEFT) directly into base weights.

        Consolidates the adapter weights into pristine base parameter tensors and unwraps the
        modules back into standard nn.Linear layers.
        """
        # Merge ProbeLoRALinear modules
        for name, module in list(self.named_modules()):
            if isinstance(module, ProbeLoRALinear):
                if "." in name:
                    parent_name, attr = name.rsplit(".", 1)
                    parent = self.get_submodule(parent_name)
                else:
                    parent = self
                    attr = name
                with torch.no_grad():
                    delta_w = (
                        module.lora_B.data.float() @ module.lora_A.data.float()
                    ) * module.scaling
                    module.base.weight.data.add_(delta_w.to(module.base.weight.dtype))
                setattr(parent, attr, module.base)

        # Check for PEFT merge_and_unload
        base_model = getattr(self, "base_model", None)
        if base_model is not None and hasattr(base_model, "merge_and_unload"):
            try:
                cast(Any, base_model).merge_and_unload()
            except Exception as exc:
                logger.debug("PEFT merge_and_unload skipped: %s", exc)

        self._tie_words()
        return self

    def enable_memory_efficient_training(
        self,
        query_chunk_size: int = 128,
        loss_chunk_size: int = 128,
        gradient_checkpointing: bool = True,
        attention_backend: str = "sdpa",
    ) -> BifocalGemmaForCausalLM:
        """Configure tiled attention, gradient checkpointing, and chunked loss for memory efficiency."""
        import copy

        from bifocalgemma.models.memory_efficient import TiledEncoderAttention

        if self.encoder is not None:
            for layer in self.encoder.layers:
                attn = layer.self_attn
                layer_backend = self._resolve_layer_attention_backend(attn, attention_backend)
                if not isinstance(attn, TiledEncoderAttention):
                    tiled = copy.copy(attn)
                    object.__setattr__(tiled, "__class__", TiledEncoderAttention)
                    object.__setattr__(tiled, "query_chunk_size", query_chunk_size)
                    object.__setattr__(tiled, "attention_backend", layer_backend)
                    object.__setattr__(tiled, "structured_masks", True)
                    layer.self_attn = cast(Any, tiled)
                else:
                    object.__setattr__(attn, "query_chunk_size", query_chunk_size)
                    object.__setattr__(attn, "attention_backend", layer_backend)
                    object.__setattr__(attn, "structured_masks", True)

        if self.decoder is not None:
            for layer in self.decoder.layers:
                attn = layer.self_attn
                layer_backend = self._resolve_layer_attention_backend(attn, attention_backend)
                if self.encoder is None:
                    if not isinstance(attn, TiledEncoderAttention):
                        tiled = copy.copy(attn)
                        object.__setattr__(tiled, "__class__", TiledEncoderAttention)
                        object.__setattr__(tiled, "query_chunk_size", query_chunk_size)
                        object.__setattr__(tiled, "attention_backend", layer_backend)
                        object.__setattr__(tiled, "structured_masks", True)
                        layer.self_attn = cast(Any, tiled)
                    else:
                        object.__setattr__(attn, "query_chunk_size", query_chunk_size)
                        object.__setattr__(attn, "attention_backend", layer_backend)
                        object.__setattr__(attn, "structured_masks", True)
                else:
                    # Paired decoders already use FullCrossTiledAttention
                    object.__setattr__(attn, "query_chunk_size", query_chunk_size)
                    object.__setattr__(attn, "attention_backend", layer_backend)

        for stack in (self.encoder, self.decoder):
            if stack is not None:
                if gradient_checkpointing:
                    stack.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                else:
                    stack.gradient_checkpointing_disable()
                stack.config.use_cache = False

        self.loss_chunk_size = loss_chunk_size
        return self

    def encode_context(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Encode long context using the bidirectional encoder and SwiGLU manifold bridge."""
        if self.encoder is None or self.encoder_projection is None:
            raise ValueError("Decoder-only baseline model does not have an encoder.")
        eff_mask = attention_mask if attention_mask is not None else encoder_attention_mask
        if eff_mask is None:
            eff_mask = torch.ones(input_ids.shape, dtype=torch.bool, device=input_ids.device)
        else:
            eff_mask = eff_mask.bool().to(input_ids.device)
        if input_ids.shape[1] == 0:
            return self.decoder.embed_tokens.weight.new_zeros(
                (input_ids.shape[0], input_ids.shape[1], self.decoder.config.hidden_size),
                device=input_ids.device,
            )
        valid_count = int(eff_mask.sum().item())
        if valid_count == 0:
            return self.decoder.embed_tokens.weight.new_zeros(
                (input_ids.shape[0], input_ids.shape[1], self.decoder.config.hidden_size),
                device=input_ids.device,
            )
        self_all_valid = valid_count == eff_mask.numel()
        pos_ids = self._positions(eff_mask)
        use_dict_mask = all(
            getattr(layer.self_attn, "structured_masks", False)
            or getattr(layer.self_attn, "full_rank_cross_attention", False)
            for layer in self.encoder.layers
        )
        enc_attn_mask: Any = (
            {"full_attention": None, "sliding_attention": None} if use_dict_mask else eff_mask
        )
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=enc_attn_mask,
            self_valid=eff_mask,
            self_all_valid=self_all_valid,
            flex_mask_cache={} if eff_mask.is_cuda else None,
            position_ids=pos_ids,
            use_cache=False,
        )
        hidden = (
            encoder_outputs.last_hidden_state
            if hasattr(encoder_outputs, "last_hidden_state")
            else encoder_outputs[0]
        )
        return self.encoder_projection(hidden).masked_fill(~eff_mask.bool()[..., None], 0)

    @staticmethod
    def _positions(mask: torch.Tensor) -> torch.Tensor:
        return (mask.long().cumsum(-1) - 1).clamp_min(0)

    def _decode_hidden(
        self,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor | None,
        encoder_states: torch.Tensor | None,
        encoder_mask: torch.Tensor | None,
        *,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """Pass decoder inputs through Gemma4TextModel with cross-attention kwargs."""
        batch, length = decoder_input_ids.shape
        if decoder_attention_mask is None:
            decoder_attention_mask = torch.ones(
                (batch, length), dtype=torch.bool, device=decoder_input_ids.device
            )
        else:
            decoder_attention_mask = decoder_attention_mask.bool().to(decoder_input_ids.device)

        kwargs: dict[str, Any] = {}
        dec_all_valid: bool
        if self.encoder is not None:
            if encoder_states is None:
                encoder_states = self.decoder.embed_tokens.weight.new_empty(
                    batch, 0, self.decoder.config.hidden_size
                )
                encoder_mask = decoder_attention_mask.new_zeros((batch, 0))
            if encoder_mask is None:
                encoder_mask = torch.ones(
                    (batch, encoder_states.shape[1]),
                    dtype=torch.bool,
                    device=decoder_input_ids.device,
                )
            else:
                encoder_mask = encoder_mask.bool().to(decoder_input_ids.device)
            if encoder_mask.numel() > 0 and decoder_attention_mask.numel() > 0:
                both_valid = torch.stack(
                    (decoder_attention_mask.all(), encoder_mask.all())
                ).tolist()
                dec_all_valid = bool(both_valid[0])
                enc_all_valid = bool(both_valid[1])
            else:
                dec_all_valid = bool(decoder_attention_mask.all())
                enc_all_valid = True
            kwargs = dict(
                encoder_hidden_states=encoder_states,
                encoder_valid=encoder_mask,
                decoder_valid=decoder_attention_mask,
                dec_all_valid=dec_all_valid,
                enc_all_valid=enc_all_valid,
                precomputed_cross_kv=precompute_decoder_cross_kv(self.decoder, encoder_states),
            )
        else:
            dec_all_valid = bool(decoder_attention_mask.all())

        pos_ids = self._positions(decoder_attention_mask)
        use_dict_mask = all(
            getattr(layer.self_attn, "structured_masks", False)
            or getattr(layer.self_attn, "full_rank_cross_attention", False)
            for layer in self.decoder.layers
        )
        dec_attn_mask: Any = (
            {"full_attention": None, "sliding_attention": None}
            if use_dict_mask
            else decoder_attention_mask
        )
        outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=dec_attn_mask,
            self_valid=decoder_attention_mask,
            self_all_valid=dec_all_valid,
            flex_mask_cache={} if decoder_attention_mask.is_cuda else None,
            position_ids=pos_ids,
            use_cache=False,
            **kwargs,
        )
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        if last_token_only:
            hidden = hidden[:, -1:]
        return hidden

    def decode_logits(
        self,
        input_ids: torch.Tensor,
        decoder_mask: torch.Tensor | None,
        encoder_states: torch.Tensor | None,
        encoder_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute vocabulary logits over decoder tokens."""
        hidden = self._decode_hidden(input_ids, decoder_mask, encoder_states, encoder_mask)
        logits = self.lm_head(hidden)
        cap = getattr(self.decoder.config, "final_logit_softcapping", None)
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return logits

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        encoder_input_ids: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        batch: Seq2SeqBatch | None = None,
        return_dict: bool = True,
        shift_labels: bool | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | ModelOutput | tuple[Any, ...]:
        """Forward execution supporting Hugging Face standard kwargs and Seq2SeqBatch."""
        is_seq2seq_batch = batch is not None or isinstance(input_ids, Seq2SeqBatch)
        labels_are_shifted = kwargs.pop("labels_are_shifted", None)
        # Support Seq2SeqBatch input
        if batch is not None:
            input_ids = batch.decoder_input_ids
            attention_mask = batch.decoder_attention_mask
            encoder_input_ids = batch.encoder_input_ids
            encoder_attention_mask = batch.encoder_attention_mask
            labels = batch.labels
        elif isinstance(input_ids, Seq2SeqBatch):
            attention_mask = input_ids.decoder_attention_mask
            encoder_input_ids = input_ids.encoder_input_ids
            encoder_attention_mask = input_ids.encoder_attention_mask
            labels = input_ids.labels
            input_ids = input_ids.decoder_input_ids

        if input_ids is None:
            raise ValueError("input_ids or batch must be provided to forward().")

        enc_shape = (
            encoder_input_ids.shape
            if encoder_hidden_states is None
            and encoder_input_ids is not None
            and self.encoder is not None
            else None
        )
        with dynamic_layer_checkpointing(self, enc_shape=enc_shape, dec_shape=input_ids.shape):
            # Context encoding
            if (
                encoder_hidden_states is None
                and encoder_input_ids is not None
                and self.encoder is not None
            ):
                encoder_hidden_states = self.encode_context(
                    encoder_input_ids, encoder_attention_mask=encoder_attention_mask
                )

            logits = self.decode_logits(
                input_ids,
                decoder_mask=attention_mask,
                encoder_states=encoder_hidden_states,
                encoder_mask=encoder_attention_mask,
            )

        loss = None
        if labels is not None:
            import torch.nn.functional as F

            if shift_labels is not None:
                should_shift = shift_labels
            elif labels_are_shifted is not None:
                should_shift = not bool(labels_are_shifted)
            elif is_seq2seq_batch:
                should_shift = False
            else:
                should_shift = labels.shape[1] > 1 and labels.shape == input_ids.shape

            if not should_shift:
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
            else:
                shift_log = logits[..., :-1, :]
                shift_lab = labels[..., 1:]
                loss = F.cross_entropy(
                    shift_log.float().reshape(-1, shift_log.size(-1)),
                    shift_lab.reshape(-1),
                    ignore_index=-100,
                )

        if not return_dict:
            output = (logits, encoder_hidden_states)
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=cast(Any, loss),
            logits=cast(Any, logits),
            hidden_states=None,
            attentions=None,
        )

    def forward_loss(self, batch: Any) -> ModelOutput:
        """Bridge compatibility helper for legacy training loops."""
        result = self.forward(batch=batch, shift_labels=False)
        if isinstance(result, tuple):
            if len(result) >= 3:
                loss, logits = result[0], result[1]
            else:
                loss, logits = None, result[0]
            return ModelOutput(loss=loss, logits=logits)
        return ModelOutput(loss=result.loss, logits=result.logits)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        encoder_input_ids: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 128,
        pad_token_id: int | None = None,
        eos_token_id: int | list[int] | tuple[int, ...] | set[int] | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Autoregressive greedy generation with pre-encoded context and O(N_dec) KV cache."""
        was_training = self.training
        self.eval()
        try:
            if max_new_tokens <= 0:
                return input_ids.clone()

            bsz = input_ids.shape[0]
            device = input_ids.device

            raw_eos = eos_token_id
            if raw_eos is None:
                gen_cfg = getattr(self, "generation_config", None)
                raw_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
            if raw_eos is None:
                raw_eos = getattr(self.config, "eos_token_id", None)
            if isinstance(raw_eos, int):
                eos_list = [raw_eos]
            elif isinstance(raw_eos, (list, tuple, set)):
                eos_list = [int(x) for x in raw_eos if x is not None]
            else:
                eos_list = []
            eos_tensor = (
                torch.tensor(eos_list, dtype=input_ids.dtype, device=device) if eos_list else None
            )

            resolved_pad_id = (
                pad_token_id
                if pad_token_id is not None
                else (
                    int(self.config.pad_token_id)
                    if getattr(self.config, "pad_token_id", None) is not None
                    else (eos_list[0] if eos_list else 0)
                )
            )

            raw_dec_mask = attention_mask if attention_mask is not None else decoder_attention_mask
            if raw_dec_mask is None:
                current_mask = torch.ones_like(input_ids, dtype=torch.bool)
            else:
                current_mask = raw_dec_mask.bool().to(device)

            if self.encoder is not None:
                if encoder_hidden_states is not None:
                    encoder_states: torch.Tensor | None = encoder_hidden_states
                    if encoder_attention_mask is not None:
                        enc_mask: torch.Tensor | None = encoder_attention_mask.bool().to(device)
                    else:
                        enc_mask = torch.ones(
                            encoder_hidden_states.shape[:2], dtype=torch.bool, device=device
                        )
                elif (
                    encoder_input_ids is not None
                    and encoder_input_ids.shape[1] > 0
                    and (encoder_attention_mask is None or bool(encoder_attention_mask.any()))
                ):
                    if encoder_attention_mask is not None:
                        enc_mask = encoder_attention_mask.bool().to(device)
                    else:
                        enc_mask = torch.ones_like(encoder_input_ids, dtype=torch.bool)
                    encoder_states = self.encode_context(
                        encoder_input_ids, encoder_attention_mask=enc_mask
                    )
                else:
                    encoder_states = self.decoder.embed_tokens.weight.new_empty(
                        bsz, 0, self.decoder.config.hidden_size
                    )
                    enc_mask = current_mask.new_zeros((bsz, 0))
            else:
                encoder_states = None
                enc_mask = None

            current_ids = input_ids.clone()
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)

            # Left-align right-padded or non-contiguously padded rows so index -1 is always
            # the last valid token and both cached and uncached paths stay consistent.
            if current_ids.shape[1] > 1 and not (
                bool(current_mask[:, -1].all())
                and bool((current_mask.int().diff(dim=-1) >= 0).all())
            ):
                aligned_ids = torch.full_like(current_ids, resolved_pad_id)
                aligned_mask = torch.zeros_like(current_mask)
                seq_len = current_ids.shape[1]
                for row_idx in range(bsz):
                    valid_toks = current_ids[row_idx][current_mask[row_idx]]
                    n_valid = valid_toks.numel()
                    if n_valid > 0:
                        aligned_ids[row_idx, seq_len - n_valid :] = valid_toks
                        aligned_mask[row_idx, seq_len - n_valid :] = True
                current_ids = aligned_ids
                current_mask = aligned_mask

            is_left_padded_or_full = bool(
                current_ids.shape[1] > 0
                and current_mask[:, -1].all()
                and (current_mask.shape[1] == 1 or (current_mask.int().diff(dim=-1) >= 0).all())
            )
            can_use_cached = use_cache and is_left_padded_or_full

            if can_use_cached:
                cache = InferenceCache()
                original_cls = [layer.self_attn.__class__ for layer in self.decoder.layers]
                try:
                    for layer in self.decoder.layers:
                        object.__setattr__(layer.self_attn, "__class__", FullCrossCachedAttention)
                    for step_idx in range(max_new_tokens):
                        if step_idx == 0:
                            step_ids = current_ids
                            step_valid = current_mask
                            pos_ids = self._positions(current_mask)
                        else:
                            step_ids = current_ids[:, -1:]
                            step_valid = torch.ones((bsz, 1), dtype=torch.bool, device=device)
                            pos_ids = (current_mask.long().sum(dim=-1, keepdim=True) - 1).clamp_min(
                                0
                            )
                        setattr(cache, "step_valid_mask", step_valid)
                        dec_out = self.decoder(
                            input_ids=step_ids,
                            position_ids=pos_ids,
                            attention_mask={"full_attention": None, "sliding_attention": None},
                            use_cache=False,
                            inference_cache=cache,
                            encoder_hidden_states=encoder_states,
                            encoder_valid=enc_mask,
                        )
                        hidden = (
                            dec_out.last_hidden_state
                            if hasattr(dec_out, "last_hidden_state")
                            else dec_out[0]
                        )[:, -1:]
                        logits = self.lm_head(hidden)
                        cap = getattr(self.decoder.config, "final_logit_softcapping", None)
                        if cap is not None:
                            logits = torch.tanh(logits / cap) * cap
                        cache.offset += step_ids.shape[1]
                        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        if bool(finished.any()):
                            fill_tok = torch.full_like(next_token, resolved_pad_id)
                            next_token = torch.where(finished.unsqueeze(-1), fill_tok, next_token)
                        if eos_tensor is not None:
                            finished = finished | torch.isin(next_token.squeeze(-1), eos_tensor)
                        current_ids = torch.cat([current_ids, next_token], dim=1)
                        current_mask = torch.cat(
                            [
                                current_mask,
                                torch.ones((bsz, 1), dtype=torch.bool, device=device),
                            ],
                            dim=1,
                        )
                        if bool(finished.all()):
                            break
                finally:
                    for layer, cls in zip(self.decoder.layers, original_cls, strict=True):
                        object.__setattr__(layer.self_attn, "__class__", cls)
            else:
                for _ in range(max_new_tokens):
                    logits = self.decode_logits(
                        current_ids,
                        decoder_mask=current_mask,
                        encoder_states=encoder_states,
                        encoder_mask=enc_mask,
                    )
                    next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    if bool(finished.any()):
                        fill_tok = torch.full_like(next_token, resolved_pad_id)
                        next_token = torch.where(finished.unsqueeze(-1), fill_tok, next_token)
                    if eos_tensor is not None:
                        finished = finished | torch.isin(next_token.squeeze(-1), eos_tensor)
                    current_ids = torch.cat([current_ids, next_token], dim=1)
                    current_mask = torch.cat(
                        [current_mask, torch.ones((bsz, 1), dtype=torch.bool, device=device)],
                        dim=1,
                    )
                    if bool(finished.all()):
                        break
            return current_ids
        finally:
            self.train(was_training)

    def save_pretrained(  # ty: ignore[incompatible-method-override]  # pyrefly: ignore [bad-override]  # type: ignore[override]
        self,
        save_directory: str | Path,
        is_main_process: bool = True,
        state_dict: dict[str, torch.Tensor] | None = None,
        save_function: Callable[..., Any] | None = None,
        push_to_hub: bool = False,
        safe_serialization: bool = True,
        token: str | bool | None = None,
        tokenizer: Any = None,
        copy_default_tokenizer: bool = True,
        distributed_checkpoint: bool = False,
        merge_lora: bool = True,
        **kwargs: Any,
    ) -> None:
        """Save complete pre-trained model artifact, exporting merged LoRA weights without mutating self."""
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)

        # 1. Build non-mutating merged state_dict if ProbeLoRALinear adapters are active
        if state_dict is None and merge_lora:
            raw_state = self.state_dict()
            merged_state: dict[str, torch.Tensor] = dict(raw_state)
            for name, module in self.named_modules():
                if isinstance(module, ProbeLoRALinear):
                    prefix = f"{name}." if name else ""
                    base_w = merged_state.pop(f"{prefix}base.weight", module.base.weight.detach())
                    merged_state.pop(f"{prefix}lora_A", None)
                    merged_state.pop(f"{prefix}lora_B", None)
                    with torch.no_grad():
                        delta_w = (
                            module.lora_B.data.float() @ module.lora_A.data.float()
                        ) * module.scaling
                        merged_state[f"{prefix}weight"] = (
                            base_w.detach().clone().add_(delta_w.to(base_w.dtype))
                        )
                    if f"{prefix}base.bias" in merged_state:
                        merged_state[f"{prefix}bias"] = merged_state.pop(f"{prefix}base.bias")
            state_dict = merged_state

        # 2. Save Hugging Face configuration
        self.config.save_pretrained(save_dir)

        # 3. Save generation configuration if present, or write default
        if hasattr(self, "generation_config") and self.generation_config is not None:
            try:
                self.generation_config.save_pretrained(save_dir)
            except Exception as _exc:
                logger.debug("Failed saving generation_config: %s", _exc)
        if not (save_dir / "generation_config.json").exists():
            try:
                from transformers import GenerationConfig

                gen_cfg = GenerationConfig(
                    bos_token_id=getattr(self.config, "bos_token_id", 2),
                    eos_token_id=getattr(self.config, "eos_token_id", 1),
                    pad_token_id=getattr(self.config, "pad_token_id", 0),
                    max_new_tokens=getattr(self.config, "max_new_tokens", 512),
                )
                gen_cfg.save_pretrained(save_dir)
            except Exception:
                gen_data = {
                    "bos_token_id": getattr(self.config, "bos_token_id", 2),
                    "eos_token_id": getattr(self.config, "eos_token_id", 1),
                    "pad_token_id": getattr(self.config, "pad_token_id", 0),
                    "max_new_tokens": 512,
                }
                (save_dir / "generation_config.json").write_text(
                    json.dumps(gen_data, indent=2), encoding="utf-8"
                )

        # 4. Save model weights as safetensors or bin
        if safe_serialization:
            weights_file = save_dir / "model.safetensors"
            to_save = state_dict if state_dict is not None else self.state_dict()
            clean_state: dict[str, torch.Tensor] = {}
            seen_ptrs: set[int] = set()
            for k, v in to_save.items():
                t = v.detach().cpu()
                if t.data_ptr() in seen_ptrs:
                    clean_state[k] = t.clone().contiguous()
                else:
                    clean_state[k] = t.contiguous()
                    seen_ptrs.add(t.data_ptr())
            save_file(clean_state, str(weights_file))
        else:
            bin_file = save_dir / "pytorch_model.bin"
            if state_dict is not None:
                torch.save(state_dict, str(bin_file))
            else:
                torch.save(self.state_dict(), str(bin_file))

        # 5. Save tokenizer artifacts
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(save_dir)
        elif copy_default_tokenizer:
            default_tok_dir = Path("outputs/context_tokenizers/raw/google__gemma-4-E2B-it")
            if default_tok_dir.is_dir():
                for tok_file in (
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "chat_template.jinja",
                    "special_tokens_map.json",
                ):
                    src = default_tok_dir / tok_file
                    if src.is_file():
                        shutil.copy2(src, save_dir / tok_file)

        # 6. Save Python code files for remote code / zero-dependency Hub compatibility
        try:
            import inspect

            import bifocalgemma.configuration_bifocalgemma as cfg_mod
            import bifocalgemma.modeling_bifocalgemma as model_mod

            cfg_file = Path(inspect.getfile(cfg_mod))
            model_file = Path(inspect.getfile(model_mod))
            if cfg_file.is_file():
                shutil.copy2(cfg_file, save_dir / "configuration_bifocalgemma.py")
            if model_file.is_file():
                shutil.copy2(model_file, save_dir / "modeling_bifocalgemma.py")
        except Exception as _exc:
            logger.debug("Remote code script copy skipped: %s", _exc)

        # 7. Generate model card
        model_card = f"""---
language: en
tags:
- code
- bifocalgemma
- causal-lm
- long-context
pipeline_tag: text-generation
license: apache-2.0
---

# BifocalGemma Pretrained Model

BifocalGemma integrates a bidirectional encoder (32k) with a causal decoder (8k)
via a SwiGLU dual-gate manifold bridge and decoupled cross-attention.

- Model Architecture: BifocalGemmaForCausalLM
- Encoder: {self.config.encoder_size}
- Decoder: {self.config.decoder_size}
- Hidden Dimensions: d_enc={self.config.d_enc}, d_dec={self.config.d_dec}
"""
        (save_dir / "README.md").write_text(model_card, encoding="utf-8")

        if push_to_hub:
            from huggingface_hub import HfApi

            repo_id = kwargs.get("repo_id")
            path_in_repo: str | None = kwargs.get("path_in_repo")
            if repo_id:
                api = HfApi(token=token)
                api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
                api.upload_folder(
                    folder_path=str(save_dir),
                    repo_id=repo_id,
                    repo_type="model",
                    path_in_repo=path_in_repo,
                )

    @classmethod
    def from_pretrained(  # ty: ignore[incompatible-method-override]  # type: ignore[override]
        cls,
        pretrained_model_name_or_path: str | Path,
        *model_args: Any,
        config: BifocalGemmaConfig | None = None,
        cache_dir: str | Path | None = None,
        torch_dtype: torch.dtype | str | None = None,
        device_map: str | dict[str, Any] | None = None,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> BifocalGemmaForCausalLM:
        """Load an intact BifocalGemma pre-trained model from local path or Hub."""
        subfolder: str | None = kwargs.pop("subfolder", None)
        model_path = Path(pretrained_model_name_or_path)
        if model_path.exists():
            if subfolder:
                model_path = model_path / subfolder
        else:
            from huggingface_hub import snapshot_download

            patterns = [f"{subfolder.strip('/')}/*"] if subfolder else None
            downloaded = Path(
                snapshot_download(
                    str(pretrained_model_name_or_path),
                    cache_dir=cache_dir,
                    token=kwargs.get("token"),
                    allow_patterns=patterns,
                )
            )
            model_path = downloaded / subfolder.strip("/") if subfolder else downloaded

        if config is None:
            config = BifocalGemmaConfig.from_pretrained(model_path)

        model = cls(config)
        weights_path = model_path / "model.safetensors"
        safe_index_path = model_path / "model.safetensors.index.json"
        bin_path = model_path / "pytorch_model.bin"
        bin_index_path = model_path / "pytorch_model.bin.index.json"

        state_dict: dict[str, Any]
        if weights_path.is_file():
            state_dict = load_file(str(weights_path), device="cpu")
        elif safe_index_path.is_file():
            index_data = json.loads(safe_index_path.read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map") or {}
            shard_files = sorted(set(weight_map.values()))
            if not shard_files:
                raise FileNotFoundError(
                    f"Sharded safetensors index in {model_path} has empty weight_map."
                )
            state_dict = {}
            for shard_name in shard_files:
                shard_path = model_path / shard_name
                if not shard_path.is_file():
                    raise FileNotFoundError(
                        f"Missing safetensors weight shard {shard_path} referenced by {safe_index_path}"
                    )
                state_dict.update(load_file(str(shard_path), device="cpu"))
        elif bin_path.is_file():
            state_dict = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        elif bin_index_path.is_file():
            index_data = json.loads(bin_index_path.read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map") or {}
            shard_files = sorted(set(weight_map.values()))
            if not shard_files:
                raise FileNotFoundError(
                    f"Sharded pytorch_model.bin index in {model_path} has empty weight_map."
                )
            state_dict = {}
            for shard_name in shard_files:
                shard_path = model_path / shard_name
                if not shard_path.is_file():
                    raise FileNotFoundError(
                        f"Missing binary weight shard {shard_path} referenced by {bin_index_path}"
                    )
                state_dict.update(
                    torch.load(str(shard_path), map_location="cpu", weights_only=True)
                )
        else:
            raise FileNotFoundError(
                f"No pretrained model weights (model.safetensors, model.safetensors.index.json, "
                f"pytorch_model.bin, or pytorch_model.bin.index.json) found in {model_path}"
            )

        load_result = model.load_state_dict(state_dict, strict=bool(strict))
        if load_result.missing_keys:
            logger.warning(
                "from_pretrained: missing keys when loading state_dict: %s",
                load_result.missing_keys,
            )
            if strict is not False:
                critical_prefixes = (
                    "decoder.embed_tokens",
                    "decoder.layers.",
                    "encoder.layers.",
                    "encoder_projection.",
                    "cross_",
                )
                critical_missing = [
                    k
                    for k in load_result.missing_keys
                    if any(tok in k for tok in critical_prefixes)
                ]
                if critical_missing:
                    raise ValueError(
                        f"Checkpoint in {model_path} is missing critical weights: {critical_missing}"
                    )
        if load_result.unexpected_keys:
            logger.warning(
                "from_pretrained: unexpected keys in state_dict: %s", load_result.unexpected_keys
            )

        if torch_dtype is not None:
            if isinstance(torch_dtype, str) and hasattr(torch, torch_dtype):
                torch_dtype = getattr(torch, torch_dtype)
            if isinstance(torch_dtype, torch.dtype):
                cast(Any, model).to(dtype=torch_dtype)

        if device_map is not None:
            if isinstance(device_map, dict):
                unique_devices = {str(v) for v in device_map.values()}
                if len(device_map) == 1 and "" in device_map:
                    target_dev = next(iter(device_map.values()))
                elif len(unique_devices) == 1 and len(device_map) > 0:
                    target_dev = next(iter(device_map.values()))
                else:
                    raise ValueError(
                        f"Unsupported multi-target device_map {device_map!r}; "
                        "pass a single device string/torch.device or {'': device}."
                    )
                if isinstance(target_dev, int):
                    target_dev = f"cuda:{target_dev}"
                cast(Any, model).to(device=target_dev)
            elif isinstance(device_map, str):
                if device_map.lower() in {"auto", "balanced", "balanced_low_0", "sequential"}:
                    raise ValueError(
                        f"device_map={device_map!r} is not supported; pass an explicit device such as 'cpu' or 'cuda:0'."
                    )
                cast(Any, model).to(device=device_map)
            elif isinstance(device_map, torch.device):
                cast(Any, model).to(device=device_map)
            else:
                raise ValueError(f"Unsupported device_map type: {type(device_map).__name__}")

        model._tie_words()
        model.eval()
        return model

    @classmethod
    def from_pretrained_backbones(
        cls,
        config: BifocalGemmaConfig | None = None,
        *,
        decoder_path_or_id: str | Path = "google/gemma-4-E2B-it",
        encoder_path_or_id: str | Path | None = None,
        pretrained_backbone_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        torch_dtype: torch.dtype | str | None = None,
        device: str | torch.device | None = None,
        device_map: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BifocalGemmaForCausalLM:
        """Load pretrained Gemma-4 backbone weights into decoder (and optional encoder),
        while cleanly initializing the SwiGLU bridge and decoupled cross-attention.
        """
        if pretrained_backbone_dir is not None:
            backbone_dir = Path(pretrained_backbone_dir)
            dec_candidate = backbone_dir / "decoder"
            enc_candidate = backbone_dir / "encoder"
            if dec_candidate.exists():
                decoder_path_or_id = dec_candidate
            elif (backbone_dir / "model.safetensors").is_file():
                decoder_path_or_id = backbone_dir / "model.safetensors"
            if enc_candidate.exists():
                encoder_path_or_id = enc_candidate

        is_baseline = encoder_path_or_id is None and (
            config is not None and config.encoder_size == "none"
        )
        if config is None:
            import bifocalgemma.config as _config_mod

            config = BifocalGemmaConfig(
                encoder_size="none" if is_baseline else "E2B",
                decoder_size="E2B",
                tiny=False,
                gate_init_tanh=float(getattr(_config_mod, "GATE_INIT_TANH", 0.15)),
                init_rms_scale=1.0,
                learnable_cross_scale=bool(getattr(_config_mod, "LEARNABLE_CROSS_SCALE", False)),
                decouple_full_attn_cross_kv=bool(
                    getattr(_config_mod, "DECOUPLE_FULL_ATTN_CROSS_KV", True)
                ),
                tie_encoder_decoder_words=False,
            )

        model = cls(config)

        if not config.tiny:
            # 1. Resolve and transfer decoder weights
            dec_file = _resolve_backbone_weights(
                decoder_path_or_id, cache_dir=cache_dir, token=token
            )
            transfer_text_checkpoint(model.decoder, dec_file)

            # 2. Resolve and transfer encoder weights if configured
            if model.encoder is not None:
                enc_id = encoder_path_or_id or "google/gemma-4-E2B"
                enc_file = _resolve_backbone_weights(enc_id, cache_dir=cache_dir, token=token)
                transfer_text_checkpoint(
                    model.encoder,
                    enc_file,
                    skip_words=getattr(config, "tie_encoder_decoder_words", False),
                )

            # 3. Cleanly initialize the SwiGLU bridge and decoupled cross-attention
            configure_full_rank_cross_attention(model)
        else:
            # In tiny mode, allow explicit local files or directories for verification tests
            try:
                dec_file = None
                if (
                    isinstance(decoder_path_or_id, (str, Path))
                    and Path(decoder_path_or_id).exists()
                ):
                    dec_file = _resolve_backbone_weights(
                        decoder_path_or_id, cache_dir=cache_dir, token=token
                    )
                if dec_file is not None and dec_file.is_file():
                    transfer_text_checkpoint(model.decoder, dec_file)

                if model.encoder is not None and encoder_path_or_id:
                    enc_file = None
                    if (
                        isinstance(encoder_path_or_id, (str, Path))
                        and Path(encoder_path_or_id).exists()
                    ):
                        enc_file = _resolve_backbone_weights(
                            encoder_path_or_id, cache_dir=cache_dir, token=token
                        )
                    if enc_file is not None and enc_file.is_file():
                        transfer_text_checkpoint(
                            model.encoder,
                            enc_file,
                            skip_words=getattr(config, "tie_encoder_decoder_words", False),
                        )
                configure_full_rank_cross_attention(model)
            except Exception as _exc:
                logger.debug("Tiny backbone transfer skipped: %s", _exc)

        model._configure_structured_self_attention(query_chunk_size=128)

        if torch_dtype is not None:
            if isinstance(torch_dtype, str) and hasattr(torch, torch_dtype):
                torch_dtype = getattr(torch, torch_dtype)
            if isinstance(torch_dtype, torch.dtype):
                cast(Any, model).to(dtype=torch_dtype)

        if device_map is not None:
            if isinstance(device_map, (str, torch.device)):
                cast(Any, model).to(device=device_map)
        elif device is not None:
            cast(Any, model).to(device=device)

        model._tie_words()
        return model


def export_matrix_pretrained_model(
    model: Any,
    spec: Any = None,
    export_dir: str | Path = "outputs/pretrained_model",
    tokenizer: Any = None,
    push_to_hub: bool = False,
    repo_id: str | None = None,
    token: str | bool | None = None,
    path_in_repo: str | None = None,
    tokenizer_cache: str | Path | None = None,
) -> Path:
    """Export a consolidated standalone Hugging Face PreTrainedModel directory from matrix model."""
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    # 1. Merge all ProbeLoRALinear adapters into base weights
    for name, module in list(model.named_modules()):
        if isinstance(module, ProbeLoRALinear):
            if "." in name:
                parent_name, attr = name.rsplit(".", 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr = name
            with torch.no_grad():
                delta_w = (module.lora_B.data.float() @ module.lora_A.data.float()) * module.scaling
                module.base.weight.data.add_(delta_w.to(module.base.weight.dtype))
            setattr(parent, attr, module.base)

    # 2. Extract or build BifocalGemmaConfig
    if hasattr(model, "config") and isinstance(model.config, BifocalGemmaConfig):
        config = model.config
    else:
        is_tiny = getattr(model.decoder.config, "vocab_size", 256000) <= 256
        enc_size = (
            spec.encoder.size
            if (spec and getattr(spec, "encoder", None))
            else ("E2B" if getattr(model, "encoder", None) is not None else "none")
        )
        dec_size = spec.decoder.size if (spec and getattr(spec, "decoder", None)) else "E2B"
        d_enc = (
            int(model.encoder.config.hidden_size)
            if getattr(model, "encoder", None) is not None
            else 0
        )
        d_dec = int(model.decoder.config.hidden_size)
        d_mid = (
            int(getattr(model.encoder_projection, "d_mid", 2048))
            if getattr(model, "encoder_projection", None) is not None
            else 2048
        )

        import bifocalgemma.config as _config_mod

        dec_layers = getattr(model.decoder, "layers", [])
        inferred_decouple = any(
            getattr(layer.self_attn, "is_kv_shared_layer", False)
            and getattr(layer.self_attn, "owns_cross_kv", False)
            for layer in dec_layers
        )
        first_scale = getattr(dec_layers[0].self_attn, "cross_scale", None) if dec_layers else None
        inferred_learnable_scale = (
            first_scale.requires_grad
            if isinstance(first_scale, torch.Tensor)
            else bool(getattr(_config_mod, "LEARNABLE_CROSS_SCALE", False))
        )
        config = BifocalGemmaConfig(
            encoder_size=enc_size,
            decoder_size=dec_size,
            tiny=is_tiny,
            gate_init_tanh=float(getattr(_config_mod, "GATE_INIT_TANH", 0.15)),
            init_rms_scale=1.0,
            learnable_cross_scale=inferred_learnable_scale,
            decouple_full_attn_cross_kv=inferred_decouple,
            tie_encoder_decoder_words=False,
            encoder_config=model.encoder.config.to_dict()
            if getattr(model, "encoder", None) is not None
            else None,
            decoder_config=model.decoder.config.to_dict(),
            d_enc=d_enc,
            d_dec=d_dec,
            d_mid=d_mid,
        )

    # 3. Save config.json
    config.save_pretrained(export_path)

    # 4. Save generation config if available or write default
    gen_config_path = export_path / "generation_config.json"
    if hasattr(model, "generation_config") and model.generation_config is not None:
        try:
            model.generation_config.save_pretrained(export_path)
        except Exception as _exc:
            logger.debug("Failed saving generation_config: %s", _exc)
    if not gen_config_path.exists():
        try:
            from transformers import GenerationConfig

            gen_cfg = GenerationConfig(
                bos_token_id=getattr(config, "bos_token_id", 2),
                eos_token_id=getattr(config, "eos_token_id", 1),
                pad_token_id=getattr(config, "pad_token_id", 0),
                max_new_tokens=getattr(config, "max_new_tokens", 512),
            )
            gen_cfg.save_pretrained(export_path)
        except Exception:
            gen_data = {
                "bos_token_id": getattr(config, "bos_token_id", 2),
                "eos_token_id": getattr(config, "eos_token_id", 1),
                "pad_token_id": getattr(config, "pad_token_id", 0),
                "max_new_tokens": 512,
            }
            gen_config_path.write_text(json.dumps(gen_data, indent=2), encoding="utf-8")

    # 5. Save model.safetensors
    weights_path = export_path / "model.safetensors"
    clean_state: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for name, tensor in model.state_dict().items():
        if name.endswith((".lora_A", ".lora_B")):
            continue
        t = tensor.detach().cpu()
        if t.data_ptr() in seen_ptrs:
            clean_state[name] = t.clone().contiguous()
        else:
            clean_state[name] = t.contiguous()
            seen_ptrs.add(t.data_ptr())
    save_file(clean_state, str(weights_path))

    # 6. Save Python code files for remote code / zero-dependency Hub compatibility
    try:
        import inspect

        import bifocalgemma.configuration_bifocalgemma as cfg_mod
        import bifocalgemma.modeling_bifocalgemma as model_mod

        cfg_file = Path(inspect.getfile(cfg_mod))
        model_file = Path(inspect.getfile(model_mod))
        if cfg_file.is_file():
            shutil.copy2(cfg_file, export_path / "configuration_bifocalgemma.py")
        if model_file.is_file():
            shutil.copy2(model_file, export_path / "modeling_bifocalgemma.py")
    except Exception as _exc:
        logger.debug("Remote code script copy skipped: %s", _exc)

    # 7. Generate model card
    model_card = f"""---
language: en
tags:
- code
- bifocalgemma
- causal-lm
- long-context
pipeline_tag: text-generation
license: apache-2.0
---

# BifocalGemma Pretrained Model

BifocalGemma integrates a bidirectional encoder (32k) with a causal decoder (8k)
via a SwiGLU dual-gate manifold bridge and decoupled cross-attention.

- Model Architecture: BifocalGemmaForCausalLM
- Encoder: {config.encoder_size}
- Decoder: {config.decoder_size}
- Hidden Dimensions: d_enc={config.d_enc}, d_dec={config.d_dec}
"""
    (export_path / "README.md").write_text(model_card, encoding="utf-8")

    # 8. Save tokenizer assets if available
    dec_slug = ""
    if spec is not None and getattr(spec, "decoder", None) is not None:
        dec_slug = spec.decoder.model_id.replace("/", "__")
    elif hasattr(config, "decoder_config") and isinstance(config.decoder_config, dict):
        dec_id = config.decoder_config.get("_name_or_path") or config.decoder_config.get(
            "model_id", ""
        )
        dec_slug = str(dec_id).replace("/", "__") if dec_id else ""

    tok_candidates = []
    if tokenizer_cache is not None:
        tok_base = Path(tokenizer_cache)
        if dec_slug:
            tok_candidates.append(tok_base / "raw" / dec_slug)
            tok_candidates.append(tok_base / dec_slug)
        tok_candidates.append(tok_base)
    if dec_slug:
        tok_candidates.append(Path(f"outputs/v2_cache/tokenizers/raw/{dec_slug}"))
        tok_candidates.append(Path(f"outputs/context_tokenizers/raw/{dec_slug}"))
    tok_candidates.append(Path("outputs/context_tokenizers/raw/google__gemma-4-E2B-it"))

    for tok_dir in tok_candidates:
        if tok_dir.is_dir():
            for tok_file in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "special_tokens_map.json",
            ):
                src = tok_dir / tok_file
                dest = export_path / tok_file
                if src.is_file() and not dest.exists():
                    shutil.copy2(src, dest)

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(export_path)
    elif tokenizer is not None and hasattr(tokenizer, "save"):
        if not (export_path / "tokenizer.json").exists():
            tokenizer.save(str(export_path / "tokenizer.json"))

    if push_to_hub and repo_id:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(export_path),
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            repo_type="model",
        )

    return export_path


class NativeMergedAttention(Gemma4TextAttention):
    """Preserve native parameter names and KV owners; concatenate after self RoPE."""

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        shared_kv_states,
        past_key_values=None,
        cache=None,
        *,
        encoder_hidden_states=None,
        encoder_valid=None,
        decoder_valid=None,
        **kwargs,
    ):
        if past_key_values is not None or cache is not None:
            raise ValueError("Native tiny merged attention does not support temporal cache.")
        if encoder_hidden_states is None or encoder_valid is None or decoder_valid is None:
            raise ValueError(
                "Merged attention requires explicit encoder states and validity masks."
            )
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        cos, sin = position_embeddings
        query = self.q_norm(self.q_proj(hidden_states).view(shape))
        query = apply_rotary_pos_emb(query, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        if self.is_kv_shared_layer:
            key, value = shared_kv_states[self.layer_type]
        else:
            assert self.v_proj is not None
            key = self.k_norm(self.k_proj(hidden_states).view(shape))
            key = apply_rotary_pos_emb(key, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            value = self.v_norm(self.v_proj(hidden_states).view(shape)).transpose(1, 2)
            cross_shape = (
                batch,
                encoder_hidden_states.shape[1],
                self.config.per_layer_config[self.layer_idx].num_key_value_heads,
                self.head_dim,
            )
            cross_key = self.k_norm(self.k_proj(encoder_hidden_states).view(cross_shape))
            cross_value = self.v_norm(self.v_proj(encoder_hidden_states).view(cross_shape))
            key = torch.cat((key, cross_key.transpose(1, 2)), dim=2)
            value = torch.cat((value, cross_value.transpose(1, 2)), dim=2)
        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = (key, value)
        allowed = build_joint_visibility(encoder_valid, decoder_valid, self.sliding_window)
        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scaling
        scores = scores.masked_fill(~allowed, float("-inf"))
        scores = torch.where(allowed.any(-1, keepdim=True), scores, torch.zeros_like(scores))
        probabilities = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
        probabilities = probabilities.masked_fill(~allowed, 0)
        probabilities = nn.functional.dropout(
            probabilities, p=float(self.attention_dropout or 0.0), training=self.training
        )
        result = (probabilities @ value).transpose(1, 2).contiguous().reshape(batch, length, -1)
        return self.o_proj(result), None


class NativeTinyModel(nn.Module):
    """Native text stacks; tiny by default, full dimensions only with explicit opt-in."""

    def __init__(self, spec: ExperimentSpec, *, tiny: bool = True):
        super().__init__()
        self.spec = spec
        self.loss_chunk_size = None
        self._stage_callback: Callable | None = None
        self.decoder = Gemma4TextModel(native_config(spec.decoder.size, tiny=tiny))
        self.encoder = (
            Gemma4TextModel(native_config(spec.encoder.size, tiny=tiny, encoder=True))
            if spec.encoder
            else None
        )
        width = self.decoder.config.hidden_size
        self.encoder_projection = None
        if self.encoder is not None:
            enc_width = self.encoder.config.hidden_size
            self.encoder_projection = (
                NormalizedAlignment(enc_width, width)
                if spec.architecture_version == "normalized_merged_v2"
                else nn.Identity()
                if enc_width == width
                else nn.Linear(enc_width, width, bias=False)
            )
            for index, layer in enumerate(self.decoder.layers):
                layer = cast(Gemma4TextDecoderLayer, layer)
                attention = NativeMergedAttention(self.decoder.config, index)
                attention.load_state_dict(layer.self_attn.state_dict(), strict=True)
                layer.self_attn = attention
        self.lm_head = nn.Linear(width, self.decoder.config.vocab_size, bias=False)
        self._tie_words()

    def _tie_words(self):
        self.lm_head.weight = self.decoder.embed_tokens.weight
        if self.encoder is not None and self.spec.tie_encoder_decoder_words:
            self.encoder.embed_tokens.weight = self.decoder.embed_tokens.weight

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._tie_words()
        return self

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._tie_words()
        return result

    @staticmethod
    def _positions(mask):
        return (mask.long().cumsum(-1) - 1).clamp_min(0)

    def encode_context(self, input_ids, attention_mask):
        if self.encoder is None or self.encoder_projection is None:
            raise ValueError("Decoder-only baseline has no encoder.")
        eff_mask = (
            torch.ones(input_ids.shape, dtype=torch.bool, device=input_ids.device)
            if attention_mask is None
            else attention_mask.bool().to(input_ids.device)
        )
        if input_ids.shape[1] == 0:
            return self.decoder.embed_tokens.weight.new_zeros(
                (input_ids.shape[0], input_ids.shape[1], self.decoder.config.hidden_size),
                device=input_ids.device,
            )
        valid_count = int(eff_mask.sum().item())
        if valid_count == 0:
            return self.decoder.embed_tokens.weight.new_zeros(
                (input_ids.shape[0], input_ids.shape[1], self.decoder.config.hidden_size),
                device=input_ids.device,
            )
        self_all_valid = valid_count == eff_mask.numel()
        if self._stage_callback is not None:
            self._stage_callback({"stage": "encoder_forward"})
        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=(
                {"full_attention": None, "sliding_attention": None}
                if hasattr(self, "memory_policy")
                and self.spec.architecture_version
                in {"normalized_merged_v2", "swiglu_dual_gate_decoupled_cross_v3"}
                else attention_mask
            ),
            self_valid=eff_mask,
            self_all_valid=self_all_valid,
            flex_mask_cache={} if eff_mask.is_cuda else None,
            position_ids=self._positions(eff_mask),
            use_cache=False,
        ).last_hidden_state
        # No padding states enter K/V, including batches with wholly masked context.
        return self.encoder_projection(hidden).masked_fill(~eff_mask[..., None], 0)

    def _decode_hidden(
        self,
        input_ids,
        decoder_mask,
        encoder_states=None,
        encoder_mask=None,
        *,
        last_token_only=False,
    ):
        dec_mask_bool = (
            decoder_mask if decoder_mask.dtype == torch.bool else decoder_mask.to(dtype=torch.bool)
        )
        kwargs = {}
        if self.encoder is not None:
            if encoder_states is None:
                encoder_states = self.decoder.embed_tokens.weight.new_empty(
                    input_ids.shape[0], 0, self.decoder.config.hidden_size
                )
                encoder_mask = dec_mask_bool.new_zeros((input_ids.shape[0], 0))
            if encoder_mask is None or encoder_mask.shape != encoder_states.shape[:2]:
                raise ValueError("Encoder mask must match encoder states.")
            enc_mask_bool = (
                encoder_mask
                if encoder_mask.dtype == torch.bool
                else encoder_mask.to(dtype=torch.bool)
            )
            if enc_mask_bool.numel() > 0 and dec_mask_bool.numel() > 0:
                both_valid = torch.stack((dec_mask_bool.all(), enc_mask_bool.all())).tolist()
                dec_all_valid = bool(both_valid[0])
                enc_all_valid = bool(both_valid[1])
            else:
                dec_all_valid = bool(dec_mask_bool.all())
                enc_all_valid = True
            kwargs = dict(
                encoder_hidden_states=encoder_states,
                encoder_valid=encoder_mask,
                decoder_valid=decoder_mask,
                dec_all_valid=dec_all_valid,
                enc_all_valid=enc_all_valid,
                precomputed_cross_kv=precompute_decoder_cross_kv(self.decoder, encoder_states),
            )
        elif encoder_states is not None or encoder_mask is not None:
            raise ValueError("Decoder-only baseline cannot receive encoder states.")
        else:
            dec_all_valid = bool(dec_mask_bool.all())
        if self._stage_callback is not None:
            self._stage_callback({"stage": "decoder_forward"})
        hidden = self.decoder(
            input_ids=input_ids,
            attention_mask=(
                {"full_attention": None, "sliding_attention": None}
                if hasattr(self, "memory_policy")
                and self.spec.architecture_version
                in {"normalized_merged_v2", "swiglu_dual_gate_decoupled_cross_v3"}
                else decoder_mask
            ),
            self_valid=decoder_mask,
            self_all_valid=dec_all_valid,
            flex_mask_cache={} if dec_mask_bool.is_cuda else None,
            position_ids=self._positions(decoder_mask),
            use_cache=False,
            **kwargs,
        ).last_hidden_state
        if last_token_only:
            hidden = hidden[:, -1:]
        return hidden

    def decode_logits(
        self,
        input_ids,
        decoder_mask,
        encoder_states=None,
        encoder_mask=None,
        *,
        last_token_only=False,
    ):
        hidden = self._decode_hidden(
            input_ids, decoder_mask, encoder_states, encoder_mask, last_token_only=last_token_only
        )
        logits = self.lm_head(hidden)
        cap = self.decoder.config.final_logit_softcapping
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return logits

    def decode_next_logits(self, input_ids, decoder_mask, encoder_states=None, encoder_mask=None):
        return self.decode_logits(
            input_ids, decoder_mask, encoder_states, encoder_mask, last_token_only=True
        )

    def forward(
        self, batch: Seq2SeqBatch, *, return_logits=True
    ) -> ModelOutput:  # nn.Module.forward is annotated Callable.
        with dynamic_layer_checkpointing(
            self,
            enc_shape=batch.encoder_input_ids.shape if self.encoder is not None else None,
            dec_shape=batch.decoder_input_ids.shape,
        ):
            if self.encoder is None:
                if batch.encoder_input_ids.shape[1] != 0:
                    raise ValueError("Baseline requires an empty encoder sequence.")
                hidden, mask = None, None
            else:
                hidden = self.encode_context(batch.encoder_input_ids, batch.encoder_attention_mask)
                mask = batch.encoder_attention_mask
            if not return_logits and self.loss_chunk_size is not None:
                decoder_hidden = self._decode_hidden(
                    batch.decoder_input_ids, batch.decoder_attention_mask, hidden, mask
                )
                if self._stage_callback is not None:
                    self._stage_callback({"stage": "loss_forward"})
                loss = chunked_linear_cross_entropy(
                    decoder_hidden,
                    self.lm_head.weight,
                    batch.labels,
                    chunk_size=self.loss_chunk_size,
                    softcap=self.decoder.config.final_logit_softcapping,
                )
                return ModelOutput(None, loss)
            logits = self.decode_logits(
                batch.decoder_input_ids, batch.decoder_attention_mask, hidden, mask
            )
        return ModelOutput(logits, patch_cross_entropy(logits, batch.labels))

    def forward_loss(self, batch: Seq2SeqBatch) -> ModelOutput:
        return self.forward(batch, return_logits=False)


def build_native_tiny_model(spec: ExperimentSpec) -> NativeTinyModel:
    return NativeTinyModel(spec)


def run_native_smoke(spec: ExperimentSpec, device: str = "cpu") -> dict[str, Any]:
    torch.manual_seed(17)
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    model = build_native_tiny_model(spec).to(device)
    contexts = [(2, 12, 13, 14), (2, 15)] if spec.encoder else [(), ()]
    batch = RepairCollator()(
        [
            TokenizedRepairExample("synthetic-1", contexts[0], (2, 105, 7), (18, 19, 106)),
            TokenizedRepairExample("synthetic-2", contexts[1], (2, 105, 8), (20, 106)),
        ]
    ).to(device)
    output = model(batch)
    assert output.loss is not None
    assert output.logits is not None
    output.loss.backward()
    parameters = list(model.parameters())
    gradients = [p.grad for p in parameters if p.grad is not None]
    finite = all(bool(torch.isfinite(g).all()) for g in gradients)
    nonzero = sum(bool(g.abs().sum() > 0) for g in gradients)
    if not torch.isfinite(output.logits).all() or not finite or not nonzero:
        raise RuntimeError("Native smoke produced invalid logits or gradients.")
    return dict(
        experiment=spec.name,
        mode="native_tiny_random",
        device=device,
        encoder_width=model.encoder.config.hidden_size if model.encoder else None,
        decoder_width=model.decoder.config.hidden_size,
        encoder_layers=len(model.encoder.layers) if model.encoder else 0,
        decoder_layers=len(model.decoder.layers),
        logits_shape=list(output.logits.shape),
        parameters=sum(p.numel() for p in parameters),
        synthetic_loss=output.loss.item(),
        gradients_finite=finite,
        parameters_with_nonzero_gradient=nonzero,
        parameter_bytes=sum(p.numel() * p.element_size() for p in parameters),
        gradient_bytes=sum(g.numel() * g.element_size() for g in gradients),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
        word_embeddings_shared=(
            model.encoder is not None
            and model.encoder.embed_tokens.weight is model.decoder.embed_tokens.weight
        ),
        decoder_lm_head_shared=model.lm_head.weight is model.decoder.embed_tokens.weight,
        pretrained_weights_loaded=False,
        benchmark_executed=False,
    )


def build_native_model(
    spec: ExperimentSpec,
    *,
    tiny: bool = True,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> NativeTinyModel:
    """Construct directly on destination; preserve native nonpersistent buffers."""
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            return NativeTinyModel(spec, tiny=tiny)
    finally:
        torch.set_default_dtype(previous)


# Direct alias
BifocalGemmaModel = BifocalGemmaForCausalLM

# Register with Hugging Face Auto classes
try:
    AutoConfig.register("bifocalgemma", BifocalGemmaConfig)
    AutoModel.register(BifocalGemmaConfig, BifocalGemmaModel)
    AutoModelForCausalLM.register(BifocalGemmaConfig, BifocalGemmaForCausalLM)
except Exception as _exc:
    logger.debug("AutoConfig / AutoModel registration skipped: %s", _exc)
