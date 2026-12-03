"""Fair initialization, optimizer state resume, and sparse validation/save cadence."""

import copy

import pytest
import torch

from bifocalgemma.config import get_experiment
from bifocalgemma.modeling_bifocalgemma import build_native_tiny_model
from bifocalgemma.training.offline_sft import fit_offline_sft
from bifocalgemma.training.optimizers import GrokOrScaleLoRA, orthogonal_direction
from bifocalgemma.training.policy import configure_policy_model
from bifocalgemma.training.recipes import (
    comparison_recipes,
    resolve_training_cadence,
)
from tests.test_offline_sft_training import TinyLossModel, examples


@pytest.fixture(autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_shared_numbers_and_orthogonal_zero_factor_bootstrap():
    common = None
    for family in ("symmetric", "asymmetric", "decoder_only"):
        recipes = comparison_recipes(family)
        for policy in recipes.values():
            numerical = (policy["rank"], policy["alpha"], policy["groups"]["decoder"])
            common = numerical if common is None else common
            assert numerical == common
            assert all(
                settings == policy["groups"]["decoder"] for settings in policy["groups"].values()
            )
    p = torch.nn.Parameter(torch.zeros(16, 2))
    config = comparison_recipes("symmetric")["optimized"]["optimizer"]
    optimizer = GrokOrScaleLoRA([{"params": [p], "name": "decoder", "lr": 2e-5}], config)
    p.grad = torch.ones_like(p)
    optimizer.step()
    assert p.count_nonzero() == p.numel() and torch.isfinite(p).all()
    assert optimizer.state[p]["calibration"] is None
    optimizer.step()
    assert optimizer.state[p]["calibration"] > 0
    assert all(
        t.dtype == torch.float32 for t in optimizer.state[p].values() if isinstance(t, torch.Tensor)
    )
    stats = optimizer.last_diagnostics["decoder"]
    assert stats["trust_min"] is not None and stats["trust_max"] is not None
    assert 0.5 <= stats["trust_min"] <= stats["trust_max"] <= 2
    assert torch.equal(orthogonal_direction(torch.zeros(2, 100), 5), torch.zeros(2, 100))
    g = torch.randn(2, 100)
    torch.testing.assert_close(orthogonal_direction(g.T, 5), orthogonal_direction(g, 5).T)


def test_cadence_uses_actual_updates_and_final_validation_is_not_duplicated(tmp_path):
    plan = resolve_training_cadence(11102)
    assert plan == {"total_steps": 11102, "eval_every": 2776, "save_every": 1111}
    events = []
    result = fit_offline_sft(
        TinyLossModel(),
        examples(),
        examples()[:1],
        tmp_path,
        {},
        max_steps=8,
        epochs=8,
        batch_size=4,
        accumulation=1,
        **{k: v for k, v in resolve_training_cadence(8).items() if k != "total_steps"},
        event_callback=events.append,
    )
    assert [r["step"] for r in events if r["stage"] == "validation_started"] == [2, 4, 6, 8]
    assert len(result["checkpoints"]) == 2
    assert len(list(tmp_path.glob("checkpoint-*"))) == 2
    with pytest.raises(ValueError):
        resolve_training_cadence(0)
    with pytest.raises(ValueError):
        resolve_training_cadence(10, save_fraction=0)


@pytest.mark.parametrize(
    "family,name",
    [
        ("symmetric", "BifocalGemma-E2B-E2B"),
        ("asymmetric", "BifocalGemma-E2B-E4B"),
        ("decoder_only", "Gemma-4-E2B-IT"),
    ],
)
def test_optimized_native_resume_matches_full_and_rejects_different_recipe(tmp_path, family, name):
    policy = comparison_recipes(family)["optimized"]
    policy.update(rank=2, alpha=4)
    rows = examples()
    if family == "decoder_only":
        from dataclasses import replace

        rows = [replace(r, encoder_ids=()) for r in rows]

    def model():
        torch.manual_seed(17)
        value = build_native_tiny_model(get_experiment(name))
        configure_policy_model(value, policy)
        return value

    full, staged = model(), model()
    settings = dict(
        max_steps=4,
        epochs=4,
        batch_size=2,
        accumulation=1,
        training_policy=policy,
        eval_every=2,
        save_every=2,
        event_callback=lambda e: None,
    )
    report = fit_offline_sft(full, rows, rows[:1], tmp_path / "full", {}, **settings)
    saved = []

    def stop(path):
        saved.append(path)
        raise KeyboardInterrupt("Simulated interruption")

    with pytest.raises(KeyboardInterrupt):
        fit_offline_sft(
            staged, rows, rows[:1], tmp_path / "resume", {}, checkpoint_callback=stop, **settings
        )
    resumed_model = model()
    original = {k: p.clone() for k, p in resumed_model.state_dict().items()}
    changed = copy.deepcopy(policy)
    changed["optimizer"] = comparison_recipes(family)["base"]["optimizer"]
    config_before = (tmp_path / "resume/run_config.json").read_bytes()
    with pytest.raises(ValueError, match="mismatch"):
        fit_offline_sft(
            resumed_model,
            rows,
            rows[:1],
            tmp_path / "resume",
            {},
            resume_from=saved[0],
            **{**settings, "training_policy": changed},
        )
    assert config_before == (tmp_path / "resume/run_config.json").read_bytes()
    for key, tensor in original.items():
        torch.testing.assert_close(tensor, resumed_model.state_dict()[key], rtol=0, atol=0)
    resumed = fit_offline_sft(
        resumed_model, rows, rows[:1], tmp_path / "resume", {}, resume_from=saved[0], **settings
    )
    for key, tensor in full.state_dict().items():
        torch.testing.assert_close(tensor, resumed_model.state_dict()[key], rtol=0, atol=0)
    assert report["held_out_eval"] == resumed["held_out_eval"]
    assert [r["optimizer_diagnostics"] for r in report["history"]] == [
        r["optimizer_diagnostics"] for r in resumed["history"]
    ]


def test_fp32_alignment_on_bf16_backbone():
    policy = comparison_recipes("asymmetric")["base"]
    policy.update(rank=2, alpha=4)
    model = build_native_tiny_model(get_experiment("BifocalGemma-E2B-E4B")).to(torch.bfloat16)
    configure_policy_model(model, policy)
    assert isinstance(model.encoder_projection, torch.nn.Linear)
    assert model.encoder is not None
    assert model.encoder_projection.weight.dtype == torch.float32
    assert model.decoder.embed_tokens.weight.dtype == torch.bfloat16
    values = torch.randn(1, 3, model.encoder.config.hidden_size, dtype=torch.bfloat16)
    result = model.encoder_projection(values)
    assert result.dtype == torch.bfloat16
    result.float().sum().backward()
    assert model.encoder_projection.weight.grad is not None
    assert model.encoder_projection.weight.grad.dtype == torch.float32


def test_probe_lora_dropout_and_v4_ep2_anti_overfitting_recipe():
    from bifocalgemma.training.memory_probe import ProbeLoRALinear
    from bifocalgemma.training.policy import validate_training_policy
    from bifocalgemma.training.recipes import unified_recipe

    # 1. ProbeLoRALinear dropout applies ONLY to the LoRA branch when training, dropout > 0, scaling != 0
    torch.manual_seed(23)
    base = torch.nn.Linear(16, 16, bias=False)
    lora = ProbeLoRALinear(base, rank=4, dropout=0.5)
    with torch.no_grad():
        lora.lora_B.normal_(std=0.1)
    x = torch.randn(4, 8, 16)

    lora.eval()
    eval_a = lora(x)
    eval_b = lora(x)
    torch.testing.assert_close(eval_a, eval_b, rtol=0, atol=0)

    lora.train()
    train_a = lora(x)
    train_b = lora(x)
    assert not torch.allclose(train_a, train_b)

    # When scaling == 0.0 (frozen decoder in Stage 1), dropout is bypassed and output equals base(x)
    lora.scaling = 0.0
    torch.testing.assert_close(lora(x), base(x), rtol=0, atol=0)

    with pytest.raises(ValueError, match="dropout"):
        ProbeLoRALinear(base, rank=4, dropout=1.0)
    with pytest.raises(ValueError, match="dropout"):
        ProbeLoRALinear(base, rank=4, dropout=-0.1)

    # 2. Policy validation and propagation to ProbeLoRALinear modules
    sym = unified_recipe("symmetric")
    dec = unified_recipe("decoder_only")
    assert sym["lora_dropout"] == pytest.approx(0.05)
    assert dec["lora_dropout"] == pytest.approx(0.05)
    assert sym["groups"]["decoder_lora"] == dec["groups"]["decoder_lora"]
    assert dec["groups"]["decoder_lora"]["lr"] == pytest.approx(3e-5)
    assert dec["groups"]["decoder_lora"]["weight_decay"] == pytest.approx(0.01)
    assert dec["groups"]["decoder_lora"]["min_lr_ratio"] == pytest.approx(0.05)
    assert sym["groups"]["cross_gate_scalars"]["lr"] == pytest.approx(1e-3)
    assert sym["groups"]["cross_gate_scalars"]["clip_norm"] == pytest.approx(1.0)
    assert sym["groups"]["cross_gate_scalars"]["wsd_decay_fraction"] == pytest.approx(0.30)
    assert sym["groups"]["bridge_mlp"]["weight_decay"] == pytest.approx(1e-2)
    assert sym["groups"]["encoder_lora"]["lr"] == pytest.approx(6e-5)
    assert sym["groups"]["encoder_lora"]["weight_decay"] == pytest.approx(0.01)

    model = build_native_tiny_model(get_experiment("Gemma-4-E2B-IT"))
    # Set architecture_version to v2 so unified_v4 policy validates cleanly
    from dataclasses import replace

    model.spec = replace(model.spec, architecture_version="normalized_merged_v2")
    configure_policy_model(model, dec)
    probe_modules = [m for m in model.modules() if isinstance(m, ProbeLoRALinear)]
    assert probe_modules and all(m.dropout == pytest.approx(0.05) for m in probe_modules)

    bad_policy = copy.deepcopy(dec)
    bad_policy["lora_dropout"] = 1.0
    with pytest.raises(ValueError, match="lora_dropout"):
        validate_training_policy(bad_policy)
