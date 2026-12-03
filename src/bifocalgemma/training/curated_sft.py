"""Matched full-pool tokenization and complete-epoch SFT for four pairs/two baselines."""

import math
from pathlib import Path
from typing import Any

from bifocalgemma.data.offline_sft import load_curated_pool, stable_fingerprint
from bifocalgemma.data.tokenization import load_verified_tokenizer
from bifocalgemma.training.repository_sft import tokenize_repository_record
from bifocalgemma.training.schedule import canonical_schedule_records


def prepare_curated_training(
    spec,
    pool_directory,
    tokenizer_cache,
    *,
    packed_cache=None,
    progress=None,
    disjoint_context: bool | None = None,
    decoder_local_only: bool = False,
    local_window_lines: int | None = None,
):
    """Consume all frozen IDs in order; no sampling, re-split or overflow dropping."""
    rows, pool = load_curated_pool(pool_directory)
    limits = pool["report"]["tokens"]["limits"]
    decoder, dec_manifest = load_verified_tokenizer(spec.decoder, Path(tokenizer_cache))
    encoder, enc_manifest = (
        load_verified_tokenizer(spec.encoder, Path(tokenizer_cache))
        if spec.encoder
        else (None, None)
    )
    pool_is_v4 = bool(
        pool["report"].get("disjoint_context")
        or pool["report"].get("context_format") == "v4"
        or any(
            r.get("disjoint_context") is True or r.get("context_format") == "v4"
            for r in rows["train"][:16]
        )
    )
    use_disjoint = pool_is_v4 if disjoint_context is None else disjoint_context
    cache_identity = {
        "pool_fingerprint": pool["fingerprint"],
        "limits": limits,
        "encoder_files": enc_manifest["files"] if enc_manifest else None,
        "decoder_files": dec_manifest["files"],
        "prompt_recipe": (
            "context_mixture_v4_disjoint" if use_disjoint else "context_mixture_v2_grounded"
        ),
        "prompt_sources": {
            name: stable_fingerprint(
                (Path(__file__).resolve().parents[1] / name).read_text(encoding="utf-8")
            )
            for name in (
                "training/repository_sft.py",
                "data/context_tasks.py",
                "data/tokenization.py",
            )
        },
    }
    if use_disjoint or decoder_local_only:
        cache_identity["disjoint_context"] = use_disjoint
        cache_identity["decoder_local_only"] = decoder_local_only
        cache_identity["local_window_lines"] = (
            48 if local_window_lines is None else local_window_lines
        )
    if spec.encoder is not None:
        cache_identity["tokenization_policy"] = "dynamic_sliding_bifocal_v4_ep2"

    train_ids = {r["instance_id"] for r in rows["train"]}

    def tokenize(row, *, is_train: bool | None = None):
        split_is_train = (row["instance_id"] in train_ids) if is_train is None else is_train
        context = row.get("context") or (
            f"### Instruction\n{row['instruction']}\n\n### File: {row['path']}\n{row['before']}"
        )
        enriched = {**row, "context": context}
        if use_disjoint:
            enriched["disjoint_context"] = True
            if local_window_lines is not None:
                enriched["local_window_lines"] = local_window_lines
            enriched["training_anti_shortcut"] = split_is_train and spec.encoder is not None
            enriched["training_encoder_retrieval_aug"] = (
                split_is_train and spec.encoder is not None and local_window_lines is None
            )
        elif disjoint_context is False:
            enriched["disjoint_context"] = False
        if decoder_local_only:
            enriched["decoder_local_only"] = True
            if local_window_lines is not None:
                enriched["local_window_lines"] = local_window_lines
        return tokenize_repository_record(
            enriched,
            spec,
            encoder,
            decoder,
            encoder_limit=limits["encoder"],
            decoder_limit=limits["pair_decoder"] if spec.encoder else limits["baseline_decoder"],
        )

    outputs: dict[str, Any]
    if packed_cache is not None:
        from bifocalgemma.data.packed_tokens import build_packed_cache

        outputs, receipt = build_packed_cache(
            Path(packed_cache) / stable_fingerprint(cache_identity)[:24],
            cache_identity,
            rows,
            tokenize,
            progress=progress,
        )
        tokenized_fingerprint = stable_fingerprint(receipt)
    else:
        outputs = {
            split: [tokenize(row, is_train=(split == "train")) for row in items]
            for split, items in rows.items()
        }
        tokenized_fingerprint = stable_fingerprint(
            {
                split: [
                    (x.instance_id, x.encoder_ids, x.decoder_prefix_ids, x.target_ids)
                    for x in items
                ]
                for split, items in outputs.items()
            }
        )
    for split, items in outputs.items():
        identifiers = (
            [row["instance_id"] for row in items.rows]
            if hasattr(items, "rows")
            else [item.instance_id for item in items]
        )
        if identifiers != pool["record_ids"][split]:
            raise ValueError("Frozen cohort identity changed during tokenization.")
    manifest: dict[str, Any] = {
        "format": "curated_full_pool_sft_v1",
        "pool_fingerprint": pool["fingerprint"],
        "experiment": spec.name,
        "limits": limits,
        "instances": pool["record_ids"],
        "schedule_records": canonical_schedule_records(rows["train"]),
        "tokenizer_assets": {"encoder": enc_manifest, "decoder": dec_manifest},
        "pool_report": {
            key: pool["report"][key]
            for key in ("research_role", "task_counts", "training_plan", "split")
            if key in pool["report"]
        },
        "tokenized_fingerprint": tokenized_fingerprint,
        "token_storage": "lossless_int32_disk_cache"
        if packed_cache is not None
        else "python_tuples",
    }
    manifest["fingerprint"] = stable_fingerprint(manifest)
    return outputs["train"], outputs["dev"], manifest


def fit_curated_sft(
    model,
    train,
    dev,
    output,
    manifest,
    *,
    epochs=1,
    batch_size=1,
    accumulation=4,
    max_steps=None,
    eval_every=500,
    save_every=500,
    resume_from=None,
    progress=None,
    seed=17,
    event_callback=None,
    memory_policy=None,
) -> dict[str, Any]:
    """One run/model, all epochs by default; checkpoint v2 supports explicit resume."""
    from bifocalgemma.training.offline_sft import fit_offline_sft
    from bifocalgemma.training.policy import configure_policy_model, default_training_profiles

    if (
        isinstance(epochs, bool)
        or epochs <= 0
        or batch_size < 1
        or accumulation < 1
        or not train
        or not dev
    ):
        raise ValueError("Invalid complete-epoch budget.")
    base_updates = math.ceil(len(train) / (batch_size * accumulation))
    planned_updates = (
        epochs * base_updates
        if isinstance(epochs, int)
        else max(1, round(float(epochs) * base_updates))
    )
    budget = planned_updates if max_steps is None else max_steps
    if budget < 1:
        raise ValueError("Invalid optimizer update limit.")
    family = (
        "decoder_only"
        if model.encoder is None
        else ("symmetric" if model.spec.tie_encoder_decoder_words else "asymmetric")
    )
    policy = default_training_profiles()[family]
    configure_policy_model(model, policy)
    from bifocalgemma.models.memory_efficient import (
        configure_memory_efficient_training,
        run_training_memory_preflight,
    )

    configure_memory_efficient_training(model, memory_policy)
    memory_preflight = run_training_memory_preflight(model, train, progress=event_callback)
    from importlib.metadata import version

    import torch

    compatibility = {
        "architecture": "native_curated_pool_sft_v1",
        "experiment": model.spec.name,
        "model_spec": model.spec.to_dict(),
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "backbone_dimensions": {
            "decoder_hidden_size": model.decoder.config.hidden_size,
            "decoder_vocab_size": model.decoder.config.vocab_size,
            "encoder_hidden_size": model.encoder.config.hidden_size
            if model.encoder is not None
            else None,
        },
        "family": family,
        "data_fingerprint": manifest["fingerprint"],
        "pool_fingerprint": manifest["pool_fingerprint"],
        "training_policy": policy,
        "batch_size": batch_size,
        "accumulation": accumulation,
        "seed": seed,
    }
    result = fit_offline_sft(
        model,
        train,
        dev,
        Path(output),
        compatibility,
        max_steps=budget,
        epochs=epochs,
        batch_size=batch_size,
        accumulation=accumulation,
        training_policy=policy,
        eval_every=eval_every,
        save_every=save_every,
        resume_from=resume_from,
        progress=progress,
        event_callback=event_callback,
        seed=seed,
        data_manifest=manifest,
    )
    result["memory_preflight"] = memory_preflight
    result["planned_full_epoch_updates"] = planned_updates
    result["explicit_max_steps"] = max_steps
    return result
