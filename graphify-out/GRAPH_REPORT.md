# Graph Report - bifocalgemma  (2026-12-06)

## Corpus Check
- 239 files · ~362,972 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 2, .jsonl 2, .toml 2)

## Summary
- 2686 nodes · 7403 edges · 180 communities (99 shown, 81 thin omitted)
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 900 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `6920df0e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- preflight.py
- telemetry.py
- subprocess
- pathlib
- test_repository_study.py
- RepairExample
- TokenizedRepairExample
- test_dashboard_dependency_state.py
- test_memory_efficient_training.py
- FeatureNotReadyError
- hashlib
- math
- schedule.py
- patch_matrix_tokenization
- test_evaluation.py
- configure_policy_model
- test_v4_eval_parity.py
- gsm8k.py
- test_data_remediation.py
- test_v4_data_disjoint.py
- test_recovered_completed_training_and_benchmark_resume_skip_completed_work
- config.py
- build_native_tiny_model
- normalize_context_task
- patches.py
- FastTrainingPipeline
- memory_efficient.py
- benchmark_reset.py
- curation.py
- test_training_telemetry.py
- run_external_benchmark
- fetch_collection
- BifocalGemmaForCausalLM
- prepare_context_data.py
- json
- BifocalGemmaConfig
- default_training_profiles
- test_pretrained_hf_model.py
- run_batched_context_benchmark
- repository_corpus.py
- evaluation/context.py
- build_repository_corpus
- remediation.py
- test_eval_remediation.py
- SwiGLUDualGateBridge
- tiled_attention
- repository_study.py
- benchmark_upload.py
- matrix.py
- test_v4_checkpoint_and_patches.py
- TestBifocalGemmaArchitecture
- test_shared_schedule.py
- test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback
- objectives.py
- RepositorySnapshot
- types
- test_benchmark_prompt_budget.py
- test_gsm8k.py
- build_and_publish_v4_dataset.py
- score_context_case
- test_matrix_runtime_loader.py
- test_context_tasks.py
- test_v4_optimizer_schedule.py
- NativeMergedAttention
- editing_record
- test_construction_blocks.py
- test_upload_recovery_receipts.py
- examples
- context_pool
- test_v4_architecture.py
- memory_probe.py
- generation.py
- protocol.py
- configure_full_rank_cross_attention
- test_data_releases.py
- run_matrix_stage
- bifocalgemma
- full_pool.py
- bifocalgemma/__init__.py
- curriculum.py
- checkpoint_transfer.py
- flex_attention.py
- sys
- test_cross_attention.py
- fit_offline_sft
- Seq2SeqBatch
- ._prepare_dataloaders
- load_asset_json
- WigglyDashboard
- stages.py
- TrainingDashboard
- training/diagnostics.py
- test_molab_remediation.py
- context_tasks.py
- test_context_benchmark_mcq_budget_floor_execution
- packed_tokens.py
- build_repo_niah_case
- .from_pretrained_backbones
- audit_context_release.py
- DummyTrackingTokenizer
- _CharTokenizer
- InferenceCache
- test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention
- ExperimentSpec
- comparison_recipes
- test_compute_per_row_cross_query_vectorized_parity
- test_matrix_quarantine_legacy_checkpoint_vs_clean_resume
- test_matrix_quarantine_corrupt_checkpoint_wipes_and_continues
- TrainingLossLog
- CachedAttention
- test_training_resume_keeps_elapsed_from_step_five_through_ten
- TinyLossModel
- cross_attention.py
- test_molab_matrix_notebooks.py

## God Nodes (most connected - your core abstractions)
1. `stable_fingerprint()` - 66 edges
2. `atomic_json()` - 61 edges
3. `BifocalGemmaForCausalLM` - 57 edges
4. `run_matrix_training()` - 53 edges
5. `load_verified_tokenizer()` - 51 edges
6. `RepositorySnapshot` - 45 edges
7. `run_matrix_benchmark()` - 41 edges
8. `BifocalGemmaConfig` - 40 edges
9. `TokenizedRepairExample` - 40 edges
10. `make_experiment_spec()` - 40 edges

## Surprising Connections (you probably didn't know these)
- `attention()` --calls--> `fused_attention()`  [INFERRED]
  tests/test_cross_attention.py → src/bifocalgemma/models/flex_attention.py
- `test_swiglu_bridge_non_redundant_single_post_gain()` --calls--> `SwiGLUDualGateBridge`  [INFERRED]
  tests/test_v4_architecture.py → src/bifocalgemma/models/bridge.py
- `download()` --calls--> `NativeTinyModel`  [INFERRED]
  tests/test_matrix_schedule_runtime.py → src/bifocalgemma/modeling_bifocalgemma.py
- `test_fast_training_config_step_reconciliation()` --uses--> `FastTrainingConfig`  [INFERRED]
  tests/test_pretrained_hf_model.py → src/bifocalgemma/training/fast_pipeline.py
- `test_bifocalgemma_config_initialization_and_serialization()` --calls--> `BifocalGemmaConfig`  [INFERRED]
  tests/test_pretrained_hf_model.py → src/bifocalgemma/configuration_bifocalgemma.py

## Import Cycles
- 2-file cycle: `src/bifocalgemma/evaluation/context.py -> src/bifocalgemma/evaluation/protocol.py -> src/bifocalgemma/evaluation/context.py`

## Communities (180 total, 81 thin omitted)

### Community 0 - "preflight.py"
Cohesion: 0.19
Nodes (10): build_policy_optimizer(), current_capacity(), execution_settings(), _gpu_context(), maximum_probe(), _measure_phase(), seal_report(), select_execution() (+2 more)

### Community 1 - "telemetry.py"
Cohesion: 0.17
Nodes (5): format_duration(), format_stage_display(), _gpu_utilization_snapshot(), LastSeenWidget, test_dashboard_stage_display_formatting()

### Community 3 - "pathlib"
Cohesion: 0.07
Nodes (4): FullCrossCachedAttention, cached_logits(), clamped_triton_kernel_options(), test_notebook_stress_helpers_match_shared_library()

### Community 5 - "test_repository_study.py"
Cohesion: 0.12
Nodes (13): NativeTaskResult, score_python_patch(), summarize_native_results(), diff(), ExecutingScoringOptions, fixture(), ScoringOptions, ScriptedModel (+5 more)

### Community 6 - "RepairExample"
Cohesion: 0.23
Nodes (8): RepairExample, _git_apply(), normalize_swesmith_record(), NormalizedSWESmithRecord, snapshot_hash(), SWESmithRecord, fixture_records(), TestSWESmithContract

### Community 7 - "TokenizedRepairExample"
Cohesion: 0.17
Nodes (8): TokenizedRepairExample, RepairCollator, __getattr__(), synthetic_stress_target(), TestDataAndLoss, test_anti_forgetting_curriculum_balances_comprehension_and_preserves_length(), test_comprehension_targets_stay_inside_baseline_visible_prefix(), test_exact_synthetic_lengths_preserve_shift_and_closing_turn()

### Community 8 - "test_dashboard_dependency_state.py"
Cohesion: 0.06
Nodes (36): dependency_state(), test_changed_ui_constraint_profile_cannot_bypass_pending_restart(), test_changed_ui_install_becomes_ready_after_restart_without_reinstall(), test_explicit_reinstall_of_loaded_ui_requires_restart_even_at_same_version(), test_inherited_ui_with_different_or_unknown_version_requires_diagnostic_restart(), test_inherited_ui_without_local_metadata_can_install_the_same_loaded_version(), test_install_with_preloaded_pinned_ui_module_requires_restart(), test_matching_loaded_and_installed_ui_version_remains_ready() (+28 more)

### Community 10 - "test_memory_efficient_training.py"
Cohesion: 0.20
Nodes (12): run_training_memory_preflight(), bounded_threads(), examples(), make_model(), test_bf16_many_query_tiles_do_not_accumulate_bf16_kv_rounding(), test_failure_records_stage_lengths_ids_and_no_completion(), test_full_stack_loss_logits_and_adapter_gradients_match_eager(), test_mixed_precision_backbone_fp32_adapters_match_native() (+4 more)

### Community 11 - "FeatureNotReadyError"
Cohesion: 0.07
Nodes (14): DeveloperAgent, EvaluationReport, RepairPrediction, CommitPackFTAdapter, DatasetAdapter, EditPackFTAdapter, SWEGymAdapter, SWESmithAdapter (+6 more)

### Community 13 - "hashlib"
Cohesion: 0.13
Nodes (19): fetch_public(), matched_eval_cohort(), prepare_crosscodelong(), prepare_longcodeqa(), prepare_sweqa(), write_context_eval(), curated_pool_digest(), load_curated_pool() (+11 more)

### Community 14 - "math"
Cohesion: 0.06
Nodes (22): ProbeLoRALinear, is_cross_bridge_parameter(), is_zero_weight_decay_bridge_parameter(), GrokOrScaleLoRA, orthogonal_direction(), validate_optimizer_config(), _build_group_schedule(), build_training_groups() (+14 more)

### Community 15 - "schedule.py"
Cohesion: 0.14
Nodes (17): _schedule_signature_matches(), _apportion_strata_counts(), build_shared_schedule(), canonical_schedule_records(), _digest(), _integer(), _json(), _length_bin() (+9 more)

### Community 16 - "patch_matrix_tokenization"
Cohesion: 0.25
Nodes (4): format_query_injected_context(), patch_matrix_tokenization(), safe_load_verified_tokenizer(), safe_tokenize_context_task()

### Community 17 - "test_evaluation.py"
Cohesion: 0.15
Nodes (6): _format_score(), print_comparison_table(), print_repair_comparison_table(), print_repair_experiment_table(), print_v4_parity_comparison_table(), TestEvaluationReporting

### Community 18 - "configure_policy_model"
Cohesion: 0.23
Nodes (12): NativeTinyModel, configure_memory_efficient_training(), configure_policy_model(), unified_recipe(), test_cached_uncached_and_batched_greedy_decode_equivalence(), test_configure_full_rank_cross_attention_v3_specs(), test_configure_matrix_stage_parameter_freezing_paired_and_baseline(), test_run_matrix_stage_execution_batch2_and_frozen_decoder_invariance() (+4 more)

### Community 19 - "test_v4_eval_parity.py"
Cohesion: 0.07
Nodes (10): _prompt_ids_impl(), MockCausalLM, MockQwenTokenizer, _ProportionalTokenizer, test_external_runner_qwen_bos_none_and_eos_handling(), test_gsm8k_no_space_hash_fix_and_resilient_accuracy_surfacing(), test_humanevalfix_full_function_pass_at_1_and_recount_diagnostic(), test_reponiah_32k_zero_overflow_for_bifocalgemma_and_qwen25() (+2 more)

### Community 20 - "gsm8k.py"
Cohesion: 0.15
Nodes (16): _clean_extracted_number(), digest(), extract_gsm8k_answer(), extract_release_answer(), extract_resilient_answer(), fetch_gsm8k_sources(), fingerprint(), generate_gsm8k() (+8 more)

### Community 22 - "test_data_remediation.py"
Cohesion: 0.20
Nodes (15): merge_lineage(), preference(), remediate_records(), record(), test_ast_valid_but_bytecode_invalid_or_warning_target_is_quarantined(), test_canonical_git_patch_batch_including_missing_final_newline(), test_conflicting_event_variants_are_all_quarantined(), test_doc_only_and_warning_targets_are_removed() (+7 more)

### Community 23 - "test_v4_data_disjoint.py"
Cohesion: 0.17
Nodes (10): validate_context_license_record(), test_context_license_record_covers_all_visible_paths(), _load_prepare_module(), _numbered_line_numbers(), test_compound_spdx_license_and_crosscodelong_no_duplicate_missing_code(), test_disjoint_split_crosscodelong_repair_and_qa_layouts(), test_format_numbered_code_and_exports(), test_mixed_pool_v4_admits_foundation_before_patch_and_quarantines_context_pool() (+2 more)

### Community 24 - "test_recovered_completed_training_and_benchmark_resume_skip_completed_work"
Cohesion: 0.10
Nodes (5): test_matrix_entrypoint_local_pool_completed_resume_exports_trained_weights(), download(), local_export(), test_recovered_completed_training_and_benchmark_resume_skip_completed_work(), download()

### Community 25 - "config.py"
Cohesion: 0.07
Nodes (7): BackboneProfile, BaselineScores, _build_tiny_bifocal_model(), test_all_bypass_stage1_frozen_decoder_zero_grad_and_encoder_skip(), test_mixed_encoder_bypass_batch_matches_standalone_logits_and_finite_grads(), test_swiglu_bridge_non_redundant_single_post_gain(), _prepare()

### Community 26 - "build_native_tiny_model"
Cohesion: 0.18
Nodes (4): build_native_tiny_model(), TestNativeIntegration, TestCheckpointTransfer, test_last_token_logits_match_full_head()

### Community 27 - "normalize_context_task"
Cohesion: 0.19
Nodes (11): is_permissive_license(), normalize_context_task(), generate_grounded_pool_tasks(), generate_grounded_tasks(), _render(), _sha(), validate_grounded_task(), parent() (+3 more)

### Community 28 - "patches.py"
Cohesion: 0.15
Nodes (18): _add_missing_git_headers(), apply_patch_to_snapshot(), apply_patch_with_recount(), _apply_validated_patch(), _build_canonical_patch(), diagnose_patch_application(), extract_unified_diff(), _git_text_lines() (+10 more)

### Community 29 - "FastTrainingPipeline"
Cohesion: 0.05
Nodes (17): _resolve_eot_token_id(), FastTrainingConfig, FastTrainingPipeline, run_fast_training(), configure_probe_training(), test_anti_forgetting_curriculum_and_stage1_pointer_loss(), test_checkpoint_save_and_resume_lora_scaling(), test_fast_training_pipeline_end_to_end_smoke() (+9 more)

### Community 30 - "memory_efficient.py"
Cohesion: 0.09
Nodes (12): attention_tile(), _cuda_supports_sm120_flex(), _fused_sdpa_backends(), _get_flash_attn_func(), joint_visibility_tile(), _kv_slice_bounds(), mask_tile(), _TiledAttention (+4 more)

### Community 31 - "benchmark_reset.py"
Cohesion: 0.13
Nodes (7): remote_reset_plan(), reset_local_benchmarks(), reset_state(), test_remote_reset_is_scoped_and_receipt_hashes_match(), test_reset_archives_benchmark_underscore_keys_too(), test_reset_archives_evaluation_once_without_changing_training(), main()

### Community 32 - "curation.py"
Cohesion: 0.10
Nodes (28): code_shingles(), code_signature(), code_tokens(), CodeOverlapIndex, CodeOverlapMatch, curate_paired_sources(), export_pool(), nextcoder_row() (+20 more)

### Community 33 - "test_training_telemetry.py"
Cohesion: 0.14
Nodes (5): _SilentStream, test_semantic_identity_allows_comments_and_ui_but_rejects_model_changes(), test_widgets_update_in_place_and_restore_history_without_duplicate_points(), _widget_runtime(), RecordingStream

### Community 34 - "run_external_benchmark"
Cohesion: 0.11
Nodes (16): format_crosscodelong_summary(), _collect_int_ids(), extract_generated_tokens(), format_external_prompt(), generate_external_batch(), _load_benchmark_cohort(), load_hf_external_model_and_tokenizer(), resolve_external_benchmarks() (+8 more)

### Community 35 - "fetch_collection"
Cohesion: 0.11
Nodes (17): archive_files(), audit_split_disjointness(), build_release(), digest(), fetch_collection(), main(), publish_release(), rows() (+9 more)

### Community 36 - "BifocalGemmaForCausalLM"
Cohesion: 0.10
Nodes (3): BifocalGemmaForCausalLM, test_bifocalgemma_merge_and_unload(), test_enable_memory_efficient_training_and_softcapping()

### Community 37 - "prepare_context_data.py"
Cohesion: 0.11
Nodes (16): adapt_v4_row(), _all_code_fragment_signatures(), build_gsm8k_fingerprints(), code_fragment_signatures(), _collect_benchmark_quarantine_assets(), completion_from_snapshot(), completions_from_snapshot(), _conversation_to_instruction_context_target() (+8 more)

### Community 38 - "json"
Cohesion: 0.13
Nodes (9): compare_predictions(), test_paired_bootstrap_and_cohort_rejection(), audit(), main(), main(), main(), distribution(), main() (+1 more)

### Community 39 - "BifocalGemmaConfig"
Cohesion: 0.14
Nodes (8): BifocalGemmaConfig, test_cached_logits_decoder_only_not_polluted_by_cross_attention(), test_forward_prompt_masked_labels_shift_and_noncontiguous_forward_loss(), test_from_pretrained_device_map_and_missing_bridge_validation(), test_from_pretrained_raises_file_not_found_when_weights_missing(), test_generate_multi_eos_per_row_stopping_and_cache_parity(), test_generate_right_padded_matches_left_padded(), test_decoupled_full_attn_cross_kv_fp32_master_weights_and_gradients()

### Community 40 - "default_training_profiles"
Cohesion: 0.25
Nodes (5): fit_curated_sft(), default_training_profiles(), fit_repository_sft(), test_curated_resume_rejects_runtime_drift(), test_inference_v2_adapter_roundtrip_and_baseline_group()

### Community 41 - "test_pretrained_hf_model.py"
Cohesion: 0.15
Nodes (8): test_pretrained_model_subfolder_support_and_repo_creation(), test_bifocalgemma_bin_serialization_and_dtype(), test_bifocalgemma_config_initialization_and_serialization(), test_bifocalgemma_for_causal_lm_forward_loss_and_generation(), test_bifocalgemma_save_and_from_pretrained_roundtrip(), test_fast_training_config_step_reconciliation(), test_fast_training_pipeline_baseline_2b(), test_fast_training_pipeline_with_jsonl_data_dir()

### Community 42 - "run_batched_context_benchmark"
Cohesion: 0.17
Nodes (8): prepare_sampled_benchmark_collection(), run_batched_context_benchmark(), activity(), run_context_benchmark(), activity(), repair_report_metrics(), DurableClock, test_recount_functional_pass_rate_returns_none_on_partial_execution()

### Community 43 - "repository_corpus.py"
Cohesion: 0.12
Nodes (16): repair_preimage_coverage(), context_license_evidence(), patch_license_evidence(), path_license_evidence(), prepare_repository_corpus(), read_text_archive(), recognize_license(), resolved_license() (+8 more)

### Community 44 - "evaluation/context.py"
Cohesion: 0.09
Nodes (27): _build_paired_eval_header_and_row(), _context_already_includes_instruction(), decoder_prompt(), _deduplicate_longcodeqa_headers(), encoder_context(), _extract_full_python_code(), greedy_decode(), _has_disjoint_structured_context() (+19 more)

### Community 45 - "build_repository_corpus"
Cohesion: 0.21
Nodes (5): build_repository_corpus(), RepositoryPreparationLedger, repo_identity(), test_failed_download_removes_partial_bytes(), test_preparation_ledger_preserves_records_and_rejects_new_settings()

### Community 47 - "remediation.py"
Cohesion: 0.10
Nodes (16): empty_syntax_warning_summary(), inspect_python_target(), summarize_admitted_warning_records(), audit_rows(), build_remediated_pool(), event_key(), inspect_structure(), main() (+8 more)

### Community 48 - "test_eval_remediation.py"
Cohesion: 0.16
Nodes (7): _CharTokenizer, _DummyEvalModel, test_effective_spec_includes_overflow_fallback_policy(), test_external_runner_resume_and_signature_guard(), test_number_lines_false_preserves_genuine_digit_colon_source_lines(), test_overflow_fallback_recomputes_budget_and_records_metadata(), _write_mcq_benchmark()

### Community 49 - "SwiGLUDualGateBridge"
Cohesion: 0.15
Nodes (3): NormalizedAlignment, SwiGLUDualGateBridge, test_swiglu_bridge_loads_legacy_v3_checkpoint_folding_post_norm_weight()

### Community 50 - "tiled_attention"
Cohesion: 0.13
Nodes (10): _cuda_fused_sdpa_context(), sdpa_attention(), sdpa_cross_attention(), _sdpa_supported(), _should_use_sdpa_flex(), tiled_attention(), _try_flash_attn_sliding(), test_cuda_unpadded_flash_attention_fast_paths_pass_none_mask() (+2 more)

### Community 51 - "repository_study.py"
Cohesion: 0.24
Nodes (19): get_experiment(), normalized_code(), prepare_crosscode_tasks(), prepare_repoqa_tasks(), score_diagnostics(), read_source_rows(), fetch_tokenizer_assets(), generate_run() (+11 more)

### Community 52 - "benchmark_upload.py"
Cohesion: 0.06
Nodes (22): BenchmarkUploadQueue, is_transient_lfs_pointer_error(), retry_delay(), limited(), test_durable_backoff_shared_across_models_and_final_retries_without_sleep(), fail(), test_external_activity_reader_does_not_need_running_kernel(), test_fatal_errors_not_hidden() (+14 more)

### Community 53 - "matrix.py"
Cohesion: 0.06
Nodes (29): infer_benchmark_weight_tier(), resolve_optimal_eval_batch_size(), benchmark_directory_name(), download_model(), target_fingerprint(), _backfill_final_stage(), _example_sequence_lengths(), _final_stage_info() (+21 more)

### Community 54 - "test_v4_checkpoint_and_patches.py"
Cohesion: 0.12
Nodes (4): test_matrix_resume_accepts_token_identical_prompt_source_reformat(), test_publish_release_replace_current_deletes_audits(), test_v4_milestone_checkpoints_survive_pruning_and_hub_retention(), _write_ready_ckpt()

### Community 56 - "test_shared_schedule.py"
Cohesion: 0.28
Nodes (12): rows(), schedule(), test_all_originals_once_with_disjoint_stage_windows(), test_atomic_manifest_reuse_and_fail_closed_mismatch(), test_deterministic_model_independent_schedule_and_mapping(), test_each_semantic_mutation_changes_signature(), test_empty_required_fields_rejected(), test_foundation_context_and_target_patch_are_bound() (+4 more)

### Community 58 - "test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback"
Cohesion: 0.11
Nodes (10): critical_attention_beta(), test_compute_per_row_cross_query_on_cuda_stays_on_device(), test_cross_scale_frozen_by_default_and_configurable(), test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback(), test_cuda_sm120_sdpa_routes_padded_and_sliding_to_shared_flex_attention(), test_eval_tiled_encoder_attention_uses_sdpa_and_matches_eager(), spy_sdpa(), test_gate_init_tanh_resolution_dynamic_and_v4_fallback() (+2 more)

### Community 59 - "objectives.py"
Cohesion: 0.06
Nodes (23): build_bifocalgemma_optimizer(), chunked_differential_cross_entropy(), compute_diff_token_weights(), _compute_row_weights(), compute_example_loss_weights(), compute_step_loss(), differential_diff_cross_entropy(), _find_hunk_header_spans() (+15 more)

### Community 60 - "RepositorySnapshot"
Cohesion: 0.10
Nodes (19): RepositoryFile, RepositorySnapshot, canonical_snapshot_hash(), ContextWindow, render_window(), select_repository_context(), _terms(), git_environment() (+11 more)

### Community 62 - "test_benchmark_prompt_budget.py"
Cohesion: 0.20
Nodes (4): test_repair_record_type_has_same_prefix_as_explicit_repair_task(), test_shared_budget_uses_full_actual_prompt_without_architecture_specific_truncation(), generate(), TextTokenizer

### Community 63 - "test_gsm8k.py"
Cohesion: 0.17
Nodes (8): FakeTokenizer, fixture_rows(), test_bad_generation_budget_rejected_before_loading_weights(), test_cli_rejects_prediction_from_another_prompt_protocol(), test_release_extraction_and_fixed_denominator(), test_six_generation_paths_cache_assets_and_never_read_gold(), test_target_is_separate_and_shots_use_only_train(), test_verified_preparation_and_input_only_loading()

### Community 64 - "build_and_publish_v4_dataset.py"
Cohesion: 0.15
Nodes (16): build_and_verify_mixed_pool(), build_and_verify_release(), _build_v4_notices(), _extract_python_fim_from_code(), fetch_all_v4_sources(), _iter_jsonl(), _load_gemma4_tokenizers(), _log() (+8 more)

### Community 66 - "score_context_case"
Cohesion: 0.09
Nodes (16): completion_metrics(), extract_mcq_letter(), normalize_completion_prediction(), prompt_ids(), score_context_case(), _sequence_and_identifier_metrics(), strict_letter(), _strip_echoed_suffix() (+8 more)

### Community 67 - "test_matrix_runtime_loader.py"
Cohesion: 0.21
Nodes (17): archive_bytes(), loader(), no_network(), settings(), test_bad_download_never_activates_code(), test_corrupt_local_archive_uses_verified_cache(), test_invalid_generation_modes_cannot_publish(), test_local_preview_missing_archive_explains_publication_without_network() (+9 more)

### Community 68 - "test_context_tasks.py"
Cohesion: 0.12
Nodes (5): task(), test_eval_role_and_invisible_localization_target_rejected(), test_patch_matrix_tokenization_preserves_target_whitespace_and_collator_alignment(), test_prepare_sweqa_instance_id_ignores_correct_answer(), test_tokenize_context_task_preserves_target_indentation_and_newlines()

### Community 69 - "test_v4_optimizer_schedule.py"
Cohesion: 0.16
Nodes (12): training_policy_table(), update_policy_learning_rates(), configure_matrix_stage(), test_build_training_groups_supports_unified_v4_all_families_and_legacy(), test_consolidated_optimizer_builder_parity_and_decoder_only_apples_to_apples(), test_gradient_finiteness_checks_values_not_norm_overflow(), test_matrix_stage_microbatch_invariance_under_heterogeneous_lengths(), test_per_group_grad_clipping_isolates_gate_scalars_and_gate_proj_from_bridge() (+4 more)

### Community 72 - "NativeMergedAttention"
Cohesion: 0.16
Nodes (4): _check_transformers_version(), native_config(), NativeMergedAttention, TestMergedAttentionReference

### Community 74 - "editing_record"
Cohesion: 0.11
Nodes (14): editing_manifest(), editing_record(), git_text_lines(), prepare_editing_records(), repository_editing_record(), repository_row(), test_conflicting_repository_hashes_are_rejected(), test_generated_preparation_consumes_frozen_raw_repository_pool() (+6 more)

### Community 76 - "test_construction_blocks.py"
Cohesion: 0.22
Nodes (3): apply_word_embedding_policy(), EmbeddingPolicyResult, TestWordEmbeddingPolicy

### Community 77 - "test_upload_recovery_receipts.py"
Cohesion: 0.08
Nodes (5): test_full_then_checkpoint_only_upload_refreshes_receipt_for_cold_resume(), download(), test_recover_remote_run_ignores_dot_temp_and_heartbeat_files(), test_recover_remote_run_tolerates_interrupted_recovery_and_rejects_local_only(), test_standalone_export_requires_matching_remote_contents()

### Community 79 - "context_pool"
Cohesion: 0.15
Nodes (14): ArchiveSnapshotStore, v4_repository_task_from_row(), prepare_repository_record(), repository_task_from_row(), RepositoryTask, CharacterTokenizer, test_quarantine_fork_alias_and_grouped_ingestion(), test_source_whitelist_and_gold_separation() (+6 more)

### Community 80 - "test_v4_architecture.py"
Cohesion: 0.27
Nodes (7): fixture_data(), fixture_model(), test_all_ten_real_stage_loaders_consume_identical_windows(), test_interrupted_optimizer_boundary_resume_matches_uninterrupted(), test_partial_backward_oom_replays_entire_window_without_double_gradient(), test_stage1_to_stage2_continuous_warmup_offset_and_per_group_grad_norms(), test_trained_adapters_export_reload_logit_parity()

### Community 82 - "memory_probe.py"
Cohesion: 0.14
Nodes (9): gpu_memory(), optimizer_bytes(), profile_training_group(), run_length_grid(), tensor_bytes(), test_length_grid_matches_baseline_budget_and_stops_after_failure(), probe(), test_notebook_sweep_persists_results_per_case() (+1 more)

### Community 83 - "generation.py"
Cohesion: 0.10
Nodes (17): CheckpointRef, _pair(), _ref(), split_editing_records(), decode_text(), format_encoder_context(), load_verified_tokenizer(), tokenize_repair_example() (+9 more)

### Community 84 - "protocol.py"
Cohesion: 0.09
Nodes (19): _paired_budget_for(), _extract_match_letter(), fallback_letter_regex(), build_effective_benchmark_spec(), effective_generation_budget(), _fingerprint(), gsm8k_report_metrics(), mcq_report_metrics() (+11 more)

### Community 85 - "configure_full_rank_cross_attention"
Cohesion: 0.17
Nodes (5): configure_full_rank_cross_attention(), _resolve_gate_init_tanh(), TestGemma4EdgeTopology, test_export_matrix_pretrained_model(), test_decoupled_upper_full_attention_cross_kv_topology()

### Community 87 - "test_data_releases.py"
Cohesion: 0.15
Nodes (11): pool(), release(), test_archive_source_escape_rejected(), test_eval_public_and_gold_separate(), test_existing_local_pool_cannot_bypass_pinned_identity(), test_fetch_pinned_pool_roundtrip_and_reuse(), test_moving_revision_rejected_without_network(), test_publish_refuses_public_repo_before_upload() (+3 more)

### Community 89 - "run_matrix_stage"
Cohesion: 0.21
Nodes (5): _all_grads_finite(), _build_schedule_for_epochs(), run_matrix_stage(), SharedSchedule, test_matrix_stage_multi_epoch_and_zero_freeze_end_to_end()

### Community 91 - "full_pool.py"
Cohesion: 0.13
Nodes (12): read_arrow_rows(), split_connected_records(), token_profile(), audit_repository_sources(), build_benchmark_index(), build_full_pool(), rows(), fetch_benchmark_files() (+4 more)

### Community 92 - "bifocalgemma/__init__.py"
Cohesion: 0.12
Nodes (4): BifocalGemmaPreTrainedModel, export_matrix_pretrained_model(), test_export_matrix_pretrained_model_with_subfolder_and_tokenizer(), test_export_matrix_pretrained_model_baseline()

### Community 96 - "curriculum.py"
Cohesion: 0.21
Nodes (8): build_anti_forgetting_curriculum(), build_v4_curriculum(), classify_v4_bucket(), encode_comprehension_prefix(), _encoder_token_count(), is_comprehension_example(), synthesize_comprehension_examples(), test_mixed_pool_v4_curriculum_grounded_and_curated_sft()

### Community 97 - "checkpoint_transfer.py"
Cohesion: 0.21
Nodes (5): build_native_model(), load_local_native_model(), load_sft_adapters_for_inference(), transfer_text_checkpoint(), test_local_loader_preflights_and_preserves_shared_words()

### Community 101 - "flex_attention.py"
Cohesion: 0.11
Nodes (14): _ensure_dynamo_limits(), flex_kernel_options(), fused_attention(), _get_block_mask(), _make_bi_full_mask_mod(), _make_bi_slide_mask_mod(), _make_causal_full_mask_mod(), _make_causal_slide_mask_mod() (+6 more)

### Community 103 - "test_cross_attention.py"
Cohesion: 0.19
Nodes (8): build_joint_visibility(), test_flex_attention_sm120_options_cross_and_dynamic_shapes_zero_recompiles_on_cuda(), test_flex_backward_head256_sequence_above_small_sequence_branch(), attention(), test_flex_joint_gqa_matches_reference_on_cuda(), test_flex_kernel_options_sm120_99kib_tile_contract_and_mutation_cache_invalidation(), test_flex_structured_native_masks_across_sequence_lengths(), test_joint_gqa_output_and_gradients_at_native_head_widths()

### Community 104 - "fit_offline_sft"
Cohesion: 0.27
Nodes (11): cpu_tree(), file_digest(), fit_offline_sft(), emit(), model_stage(), restore_sft_checkpoint(), save_sft_checkpoint(), optimizer_group_manifest() (+3 more)

### Community 105 - "Seq2SeqBatch"
Cohesion: 0.10
Nodes (7): ModelOutput, Seq2SeqBatch, __getattr__(), chunked_linear_cross_entropy(), compute(), patch_cross_entropy(), test_chunked_head_softcap_and_ignored_labels_preserve_loss_and_gradients()

### Community 107 - "._prepare_dataloaders"
Cohesion: 0.14
Nodes (4): collate_fast_batch(), JSONLRepairDataset, SyntheticRepairDataset, test_fast_training_pipeline_features_and_export()

### Community 109 - "WigglyDashboard"
Cohesion: 0.26
Nodes (7): phase_category(), WigglyDashboard, model_opens(), test_dashboard_created_before_context_registers_all_displayed_models(), test_layout_and_wrappers_remain_stable_after_gc_and_updates(), test_pre_layout_events_are_preserved_in_durable_monitor_and_first_display(), widget_runtime()

### Community 110 - "stages.py"
Cohesion: 0.10
Nodes (21): file_digest(), load_matrix_adapters_for_inference(), _milestone_checkpoint_names(), prune_matrix_checkpoints(), restore_matrix_checkpoint(), restore_optimizer_state_by_name(), save_matrix_checkpoint(), synchronize_matrix() (+13 more)

### Community 113 - "TrainingDashboard"
Cohesion: 0.18
Nodes (5): loss_chart(), render_dashboard(), TrainingDashboard, test_monitor_escapes_errors_updates_validation_and_exports_html(), test_telemetry_history_appends_all_active_stages()

### Community 114 - "training/diagnostics.py"
Cohesion: 0.32
Nodes (4): encoder_diagnostics(), stratified_subset(), evaluate_sft_loss(), validation_batches()

### Community 115 - "test_molab_remediation.py"
Cohesion: 0.12
Nodes (9): test_embedded_bundle_can_be_extracted_and_contains_matrix_support(), test_clean_notebooks_have_no_embedded_b85_and_valid_runtime_archive(), test_clean_recipe_version_and_constants(), test_fast_notebook_is_clean_without_embedded_b85(), test_matrix_notebooks_strict_line_count_and_ast(), test_mcq_budget_floor_in_v3_benchmark_logic(), matrix_bundle(), source_bundle() (+1 more)

### Community 116 - "context_tasks.py"
Cohesion: 0.05
Nodes (57): make_experiment_spec(), _anchor_index_for_repair(), _anti_shortcut_budget(), _apply_decoder_chat_template(), _count_context_tokens(), DisjointContextSplit, dynamic_sliding_bifocal_split(), _DynamicBlock (+49 more)

### Community 118 - "test_context_benchmark_mcq_budget_floor_execution"
Cohesion: 0.18
Nodes (3): FixtureGenerationModel, FixtureTokenizer, test_context_benchmark_mcq_budget_floor_execution()

### Community 119 - "packed_tokens.py"
Cohesion: 0.17
Nodes (5): build_packed_cache(), open_packed_cache(), PackedTokenizedDataset, test_packed_cache_can_be_built_without_tensor_runtime(), test_roundtrip_uses_real_sized_ids_without_modulo_and_verifies_hashes()

### Community 120 - "build_repo_niah_case"
Cohesion: 0.22
Nodes (7): build_repo_niah_case(), _count_niah_tokens(), _encoded_context_tokens(), generate_repo_niah_haystack(), make_distractor_python_chunk(), _render_niah_prompt_tokens(), _build_reponiah_cohort()

### Community 121 - ".from_pretrained_backbones"
Cohesion: 0.25
Nodes (3): _resolve_backbone_weights(), test_from_pretrained_backbones_baseline(), test_from_pretrained_backbones_loading()

### Community 122 - "audit_context_release.py"
Cohesion: 0.36
Nodes (5): audit_pool(), audit_views(), main(), main(), source_notices()

### Community 130 - "InferenceCache"
Cohesion: 0.29
Nodes (4): InferenceCache, test_decoupled_full_attn_cross_kv_tiled_vs_cached_parity_and_independence(), test_full_cross_cached_attention_sdpa_guard_fallback_and_non_left_padded_step_valid(), _run_cached()

### Community 134 - "test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention"
Cohesion: 0.29
Nodes (3): test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention(), create_commit(), make_412()

### Community 137 - "ExperimentSpec"
Cohesion: 0.19
Nodes (7): ExperimentSpec, get_v2_experiment(), validate_experiment_matrix(), _initialization_plan(), main(), run_native_smoke(), TestConstructionEntrypoints

### Community 139 - "comparison_recipes"
Cohesion: 0.29
Nodes (4): comparison_recipes(), test_fp32_alignment_on_bf16_backbone(), test_optimized_native_resume_matches_full_and_rejects_different_recipe(), model()

### Community 142 - "test_compute_per_row_cross_query_vectorized_parity"
Cohesion: 0.38
Nodes (3): test_compute_per_row_cross_query_vectorized_parity(), test_sdpa_attention_structured_masks_match_tiled_eager(), test_sdpa_cross_attention_matches_eager_and_handles_all_masked_rows()

### Community 180 - "cross_attention.py"
Cohesion: 0.09
Nodes (11): Bf16FullLinear, _compute_per_row_cross_query(), FullCrossTiledAttention, _norm_weight_dtype(), _owns_cross_kv(), precompute_decoder_cross_kv(), _project_cross_kv(), test_bfloat16_forward_backward_gradient_flow_and_optimizer_step() (+3 more)

### Community 197 - "test_molab_matrix_notebooks.py"
Cohesion: 0.07
Nodes (9): test_make_experiment_spec_and_hub_prefix_for_all_ten_models(), test_matrix_baseline_single_stage_resolution(), make_identity(), test_matrix_tokenization_patch_it_encoder_and_query_prefix_contract(), test_notebook_exists_and_is_valid_ast(), test_notebook_has_correct_metadata_and_per_model_hf_repo(), test_pipeline_state_ledger_creation_for_remote_resumption(), test_pointer_loss_gradient_checkpointing_and_trivial_filtering() (+1 more)

## Knowledge Gaps
- **1 isolated node(s):** `bifocalgemma`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 1018 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **81 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SwiGLUDualGateBridge` connect `SwiGLUDualGateBridge` to `pathlib`, `BifocalGemmaForCausalLM`, `math`, `cross_attention.py`, `configure_full_rank_cross_attention`, `TestBifocalGemmaArchitecture`, `config.py`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `stable_fingerprint()` (e.g. with `test_generated_preparation_consumes_frozen_raw_repository_pool()` and `test_legacy_paired_manifest_remains_byte_identical()`) actually correct?**
  _`stable_fingerprint()` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bifocalgemma` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `pathlib` be split into smaller, more focused modules?**
  _Cohesion score 0.0670762928827445 - nodes in this community are weakly interconnected._
- **Why does `TrainingDashboard` connect `TrainingDashboard` to `fit_offline_sft`, `telemetry.py`, `WigglyDashboard`, `matrix.py`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._
- **Should `test_repository_study.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12 - nodes in this community are weakly interconnected._
- **Why does `BifocalGemmaForCausalLM` connect `BifocalGemmaForCausalLM` to `InferenceCache`, `pathlib`, `BifocalGemmaConfig`, `test_pretrained_hf_model.py`, `._prepare_dataloaders`, `math`, `cross_attention.py`, `configure_full_rank_cross_attention`, `.from_pretrained_backbones`, `test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback`, `bifocalgemma/__init__.py`, `memory_efficient.py`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._