# Graph Report - bifocalgemma  (2026-12-03)

## Corpus Check
- 239 files · ~358,294 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 2, .jsonl 2, .toml 2)

## Summary
- 2615 nodes · 7246 edges · 188 communities (98 shown, 90 thin omitted)
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 864 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f8c51a87`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- preflight.py
- run_matrix_benchmark
- modeling_bifocalgemma.py
- contracts.py
- TestBifocalGemmaArchitecture
- RepositorySnapshot
- TokenizedRepairExample
- test_notebook_dependencies.py
- test_memory_efficient_training.py
- tokenization.py
- remediation.py
- math
- schedule.py
- data/context.py
- run_matrix_stage
- configure_policy_model
- test_v4_eval_parity.py
- eval_code.py
- remediation.py
- test_v4_data_disjoint.py
- test_recovered_completed_training_and_benchmark_resume_skip_completed_work
- subprocess
- build_native_tiny_model
- normalize_context_task
- hashlib
- FastTrainingPipeline
- memory_efficient.py
- test_gsm8k.py
- curation.py
- test_training_telemetry.py
- run_external_benchmark
- releases.py
- run_batched_context_benchmark
- prepare_context_data.py
- json
- test_recover_remote_run_ignores_dot_temp_and_heartbeat_files
- telemetry.py
- BifocalGemmaConfig
- run_batched_context_benchmark
- repository_corpus.py
- evaluation/context.py
- BifocalGemmaForCausalLM
- dynamic_sliding_bifocal_split
- test_eval_remediation.py
- SwiGLUDualGateBridge
- test_dashboard_dependency_state.py
- repository_study.py
- benchmark_upload.py
- matrix.py
- test_v4_checkpoint_and_patches.py
- shutil
- .config
- test_v4_architecture.py
- objectives.py
- data/offline_sft.py
- notebook_dependencies.py
- test_benchmark_prompt_budget.py
- checkpoint.py
- build_and_publish_v4_dataset.py
- scorer_fingerprint
- torch
- test_context_tasks.py
- curated_sft.py
- NativeMergedAttention
- test_pretrained_hf_model.py
- test_construction_blocks.py
- .snapshot
- examples
- compute_step_loss
- molab_matrix_support.py
- load_verified_tokenizer
- generation.py
- decoder_prompt
- _tiny_model
- RepositorySnapshot
- NativeTinyModel
- bifocalgemma
- test_matrix_quarantine_legacy_checkpoint_vs_clean_resume
- test_data_releases.py
- curriculum.py
- dependency_state
- build_repo_niah_case
- configure_probe_training
- GrokOrScaleLoRA
- Seq2SeqBatch
- configure_full_rank_cross_attention
- BenchmarkUploadQueue
- WigglyDashboard
- remote_reset_plan
- load_local_native_model
- fit_offline_sft
- test_matrix_runtime_loader.py
- make_experiment_spec
- test_evaluation.py
- PackedTokenizedDataset
- default_training_profiles
- training/diagnostics.py
- RepairExample
- test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention
- _ProportionalTokenizer
- test_molab_remediation.py
- RecordingStream
- ExperimentSpec
- JSONLRepairDataset
- test_all_ten_batched_runners_execute_shared_allowance_and_reject_changed_gold
- native_python.py
- test_context_benchmark_mcq_budget_floor_execution
- test_matrix_quarantine_corrupt_checkpoint_wipes_and_continues
- test_head_dim_512_routes_training_to_tiled_recompute_and_keeps_eval_and_256_on_sdpa
- test_full_cross_cached_attention_sdpa_guard_fallback_and_non_left_padded_step_valid
- TinyLossModel
- TrainingLossLog
- .forward
- test_standalone_export_requires_matching_remote_contents
- bifocalgemma/__init__.py
- notebook_launcher.py
- context_tasks.py
- TestTokenRoleAndDataIdentity
- test_molab_matrix_notebooks.py

## God Nodes (most connected - your core abstractions)
1. `stable_fingerprint()` - 66 edges
2. `atomic_json()` - 61 edges
3. `BifocalGemmaForCausalLM` - 54 edges
4. `run_matrix_training()` - 53 edges
5. `load_verified_tokenizer()` - 51 edges
6. `RepositorySnapshot` - 45 edges
7. `run_matrix_benchmark()` - 41 edges
8. `make_experiment_spec()` - 40 edges
9. `TokenizedRepairExample` - 40 edges
10. `BifocalGemmaConfig` - 39 edges

## Surprising Connections (you probably didn't know these)
- `test_make_experiment_spec_and_hub_prefix_for_all_ten_models()` --calls--> `checked_prefix()`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/training/hub.py
- `test_anti_forgetting_curriculum_balances_comprehension_and_preserves_length()` --calls--> `TokenizedRepairExample`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/contracts.py
- `test_comprehension_targets_stay_inside_baseline_visible_prefix()` --calls--> `TokenizedRepairExample`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/contracts.py
- `test_pipeline_state_ledger_creation_for_remote_resumption()` --calls--> `StageLedger`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/training/stages.py
- `test_telemetry_history_appends_all_active_stages()` --calls--> `TrainingDashboard`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/training/telemetry.py

## Import Cycles
- 2-file cycle: `src/bifocalgemma/evaluation/context.py -> src/bifocalgemma/evaluation/protocol.py -> src/bifocalgemma/evaluation/context.py`

## Communities (188 total, 90 thin omitted)

### Community 0 - "preflight.py"
Cohesion: 0.20
Nodes (9): current_capacity(), execution_settings(), _gpu_context(), maximum_probe(), _measure_phase(), seal_report(), select_execution(), save() (+1 more)

### Community 1 - "run_matrix_benchmark"
Cohesion: 0.10
Nodes (10): infer_benchmark_weight_tier(), resolve_optimal_eval_batch_size(), RemoteHeartbeat, run_matrix_benchmark(), snapshot(), progress(), source_fingerprints(), WithoutDocstrings (+2 more)

### Community 2 - "modeling_bifocalgemma.py"
Cohesion: 0.07
Nodes (5): BackboneProfile, BaselineScores, FullCrossCachedAttention, cached_logits(), CachedAttention

### Community 3 - "contracts.py"
Cohesion: 0.05
Nodes (12): EvaluationReport, run_length_grid(), test_bf16_many_query_tiles_do_not_accumulate_bf16_kv_rounding(), test_tiles_keep_full_key_softmax_and_gradients_with_gqa(), test_length_grid_matches_baseline_budget_and_stops_after_failure(), probe(), test_notebook_stress_helpers_match_shared_library(), test_notebook_sweep_persists_results_per_case() (+4 more)

### Community 6 - "RepositorySnapshot"
Cohesion: 0.17
Nodes (14): _add_missing_git_headers(), apply_patch_to_snapshot(), apply_patch_with_recount(), _apply_validated_patch(), _build_canonical_patch(), diagnose_patch_application(), extract_unified_diff(), _git_text_lines() (+6 more)

### Community 7 - "TokenizedRepairExample"
Cohesion: 0.12
Nodes (10): TokenizedRepairExample, RepairCollator, __getattr__(), run_training_memory_preflight(), __getattr__(), synthetic_stress_target(), patch_cross_entropy(), TestDataAndLoss (+2 more)

### Community 8 - "test_notebook_dependencies.py"
Cohesion: 0.18
Nodes (12): simulated_environment(), test_conda_base_is_rejected_before_any_install(), test_cpu_wheel_invalidates_matching_receipt(), test_failed_install_cannot_write_success_receipt(), test_force_reinstall_targets_kernel_and_receipt_skips_next_install(), test_inherited_or_wrong_cuda_torchvision_invalidates_receipt(), test_new_torch_pin_forces_reinstall_despite_old_receipt_or_matching_install(), test_preloaded_torch_requires_real_kernel_restart() (+4 more)

### Community 10 - "test_memory_efficient_training.py"
Cohesion: 0.24
Nodes (10): chunked_linear_cross_entropy(), examples(), make_model(), test_chunked_head_softcap_and_ignored_labels_preserve_loss_and_gradients(), test_failure_records_stage_lengths_ids_and_no_completion(), test_full_stack_loss_logits_and_adapter_gradients_match_eager(), test_mixed_precision_backbone_fp32_adapters_match_native(), test_optimized_long_window_causality_context_and_all_masked_backward() (+2 more)

### Community 11 - "tokenization.py"
Cohesion: 0.10
Nodes (13): DeveloperAgent, RepairExample, RepairPrediction, CommitPackFTAdapter, DatasetAdapter, EditPackFTAdapter, SWEGymAdapter, SWESmithAdapter (+5 more)

### Community 13 - "remediation.py"
Cohesion: 0.18
Nodes (11): read_arrow_rows(), token_profile(), audit_repository_sources(), build_benchmark_index(), build_full_pool(), rows(), fetch_benchmark_files(), main() (+3 more)

### Community 14 - "math"
Cohesion: 0.09
Nodes (11): ProbeLoRALinear, is_zero_weight_decay_bridge_parameter(), _build_group_schedule(), build_training_groups(), Float32Alignment, validate_training_policy(), resolve_training_cadence(), classify_bifocalgemma_parameter() (+3 more)

### Community 15 - "schedule.py"
Cohesion: 0.14
Nodes (13): _build_schedule_for_epochs(), _apportion_strata_counts(), build_shared_schedule(), _digest(), _integer(), _json(), _length_bin(), persist_shared_schedule() (+5 more)

### Community 16 - "data/context.py"
Cohesion: 0.33
Nodes (5): ContextWindow, render_window(), select_repository_context(), _terms(), prepare_repository_record_with_snapshot()

### Community 17 - "run_matrix_stage"
Cohesion: 0.10
Nodes (16): _resolve_example_diff_flag(), run_matrix_stage(), backward_window(), compute_example_loss_weights(), clip_optimizer_group_grads(), fixture_data(), fixture_model(), test_all_ten_real_stage_loaders_consume_identical_windows() (+8 more)

### Community 18 - "configure_policy_model"
Cohesion: 0.20
Nodes (13): configure_memory_efficient_training(), configure_policy_model(), unified_recipe(), v4_group_defaults(), v4_optimizer_defaults(), test_cached_uncached_and_batched_greedy_decode_equivalence(), test_configure_full_rank_cross_attention_v3_specs(), test_configure_matrix_stage_parameter_freezing_paired_and_baseline() (+5 more)

### Community 19 - "test_v4_eval_parity.py"
Cohesion: 0.09
Nodes (9): _prompt_ids_impl(), MockCausalLM, MockQwenTokenizer, test_external_runner_qwen_bos_none_and_eos_handling(), test_gsm8k_no_space_hash_fix_and_resilient_accuracy_surfacing(), test_humanevalfix_full_function_pass_at_1_and_recount_diagnostic(), test_reponiah_32k_zero_overflow_for_bifocalgemma_and_qwen25(), test_three_way_control_modes_longcodeqa_dedup_and_fim_marker() (+1 more)

### Community 20 - "eval_code.py"
Cohesion: 0.15
Nodes (6): _format_score(), print_comparison_table(), print_repair_comparison_table(), print_repair_experiment_table(), print_v4_parity_comparison_table(), TestEvaluationReporting

### Community 22 - "remediation.py"
Cohesion: 0.08
Nodes (30): code_signature(), inspect_python_target(), summarize_admitted_warning_records(), audit_rows(), build_remediated_pool(), event_key(), inspect_structure(), main() (+22 more)

### Community 23 - "test_v4_data_disjoint.py"
Cohesion: 0.16
Nodes (9): _CharTokenizer, _load_prepare_module(), _numbered_line_numbers(), test_compound_spdx_license_and_crosscodelong_no_duplicate_missing_code(), test_disjoint_split_completion_zero_overlap_and_three_way_parity(), test_disjoint_split_crosscodelong_repair_and_qa_layouts(), test_mixed_pool_v4_admits_foundation_before_patch_and_quarantines_context_pool(), test_v4_quarantine_licenses_dedup_and_nextcoder_rejection() (+1 more)

### Community 24 - "test_recovered_completed_training_and_benchmark_resume_skip_completed_work"
Cohesion: 0.10
Nodes (5): test_matrix_entrypoint_local_pool_completed_resume_exports_trained_weights(), download(), local_export(), test_recovered_completed_training_and_benchmark_resume_skip_completed_work(), download()

### Community 26 - "build_native_tiny_model"
Cohesion: 0.12
Nodes (8): build_native_tiny_model(), comparison_recipes(), TestNativeIntegration, TestCheckpointTransfer, test_last_token_logits_match_full_head(), test_fp32_alignment_on_bf16_backbone(), test_optimized_native_resume_matches_full_and_rejects_different_recipe(), model()

### Community 27 - "normalize_context_task"
Cohesion: 0.12
Nodes (18): normalize_context_task(), generate_grounded_pool_tasks(), generate_grounded_tasks(), _render(), _sha(), validate_grounded_task(), editing_manifest(), repository_editing_record() (+10 more)

### Community 28 - "hashlib"
Cohesion: 0.23
Nodes (11): digest(), fetch_gsm8k_sources(), fingerprint(), generate_gsm8k(), generate_run(), gsm8k_prompt_ids(), load_gsm8k(), main() (+3 more)

### Community 29 - "FastTrainingPipeline"
Cohesion: 0.10
Nodes (4): FastTrainingPipeline, run_fast_training(), is_cross_bridge_parameter(), test_stage1_and_stage2_lora_configuration()

### Community 30 - "memory_efficient.py"
Cohesion: 0.11
Nodes (13): joint_visibility_tile(), _kv_slice_bounds(), mask_tile(), sdpa_attention(), sdpa_cross_attention(), _sdpa_supported(), tiled_attention(), _TiledAttention (+5 more)

### Community 31 - "test_gsm8k.py"
Cohesion: 0.16
Nodes (9): assets(), FakeTokenizer, fixture_rows(), test_bad_generation_budget_rejected_before_loading_weights(), test_cli_rejects_prediction_from_another_prompt_protocol(), test_release_extraction_and_fixed_denominator(), test_six_generation_paths_cache_assets_and_never_read_gold(), test_target_is_separate_and_shots_use_only_train() (+1 more)

### Community 32 - "curation.py"
Cohesion: 0.10
Nodes (28): code_shingles(), code_tokens(), CodeOverlapIndex, CodeOverlapMatch, curate_paired_sources(), export_pool(), nextcoder_row(), validate_curated_pool_limits() (+20 more)

### Community 33 - "test_training_telemetry.py"
Cohesion: 0.18
Nodes (3): test_semantic_identity_allows_comments_and_ui_but_rejects_model_changes(), test_widgets_update_in_place_and_restore_history_without_duplicate_points(), _widget_runtime()

### Community 34 - "run_external_benchmark"
Cohesion: 0.11
Nodes (15): _collect_int_ids(), extract_generated_tokens(), format_external_prompt(), generate_external_batch(), _load_benchmark_cohort(), load_hf_external_model_and_tokenizer(), resolve_external_benchmarks(), resolve_external_eos_ids() (+7 more)

### Community 35 - "releases.py"
Cohesion: 0.14
Nodes (16): archive_files(), audit_split_disjointness(), build_release(), digest(), fetch_collection(), main(), publish_release(), rows() (+8 more)

### Community 36 - "run_batched_context_benchmark"
Cohesion: 0.24
Nodes (5): run_batched_context_benchmark(), activity(), run_context_benchmark(), activity(), DurableClock

### Community 37 - "prepare_context_data.py"
Cohesion: 0.09
Nodes (24): split_connected_records(), load_curated_pool(), adapt_v4_row(), _all_code_fragment_signatures(), build_gsm8k_fingerprints(), code_fragment_signatures(), _collect_benchmark_quarantine_assets(), completion_from_snapshot() (+16 more)

### Community 38 - "json"
Cohesion: 0.06
Nodes (36): fetch_public(), matched_eval_cohort(), prepare_crosscodelong(), prepare_longcodeqa(), prepare_sweqa(), write_context_eval(), stable_fingerprint(), build_packed_cache() (+28 more)

### Community 39 - "test_recover_remote_run_ignores_dot_temp_and_heartbeat_files"
Cohesion: 0.15
Nodes (3): download(), test_recover_remote_run_ignores_dot_temp_and_heartbeat_files(), test_recover_remote_run_tolerates_interrupted_recovery_and_rejects_local_only()

### Community 40 - "telemetry.py"
Cohesion: 0.12
Nodes (9): format_duration(), format_stage_display(), _gpu_utilization_snapshot(), loss_chart(), render_dashboard(), LastSeenWidget, phase_category(), test_monitor_escapes_errors_updates_validation_and_exports_html() (+1 more)

### Community 41 - "BifocalGemmaConfig"
Cohesion: 0.08
Nodes (13): BifocalGemmaConfig, test_bfloat16_forward_backward_gradient_flow_and_optimizer_step(), test_bridge_init_preserved_across_post_init(), test_cached_logits_decoder_only_not_polluted_by_cross_attention(), test_from_pretrained_device_map_and_missing_bridge_validation(), test_from_pretrained_raises_file_not_found_when_weights_missing(), test_generate_multi_eos_per_row_stopping_and_cache_parity(), test_generate_right_padded_matches_left_padded() (+5 more)

### Community 42 - "run_batched_context_benchmark"
Cohesion: 0.14
Nodes (15): build_effective_benchmark_spec(), effective_generation_budget(), _fingerprint(), gsm8k_report_metrics(), mcq_report_metrics(), _positive_integer(), repair_report_metrics(), _runtime_model_identity() (+7 more)

### Community 43 - "repository_corpus.py"
Cohesion: 0.07
Nodes (30): repair_preimage_coverage(), validate_context_license_record(), patch_paths(), safe_repo_path(), ArchiveSnapshotStore, build_repository_corpus(), context_license_evidence(), patch_license_evidence() (+22 more)

### Community 44 - "evaluation/context.py"
Cohesion: 0.10
Nodes (23): _build_paired_eval_header_and_row(), completion_metrics(), _extract_full_python_code(), format_crosscodelong_summary(), greedy_decode(), _infer_eval_task_type(), _merge_full_function_into_file(), normalize_completion_prediction() (+15 more)

### Community 45 - "BifocalGemmaForCausalLM"
Cohesion: 0.10
Nodes (4): BifocalGemmaForCausalLM, test_bifocalgemma_for_causal_lm_forward_loss_and_generation(), test_bifocalgemma_merge_and_unload(), test_enable_memory_efficient_training_and_softcapping()

### Community 47 - "dynamic_sliding_bifocal_split"
Cohesion: 0.22
Nodes (6): dynamic_sliding_bifocal_split(), _DynamicBlock, _extract_query_terms(), _reassemble_blocks_in_order(), _render_block_group(), _valid_non_gold_selection_windows()

### Community 48 - "test_eval_remediation.py"
Cohesion: 0.19
Nodes (6): _CharTokenizer, _DummyEvalModel, test_effective_spec_includes_overflow_fallback_policy(), test_external_runner_resume_and_signature_guard(), test_overflow_fallback_recomputes_budget_and_records_metadata(), _write_mcq_benchmark()

### Community 49 - "SwiGLUDualGateBridge"
Cohesion: 0.14
Nodes (4): NormalizedAlignment, SwiGLUDualGateBridge, test_swiglu_bridge_loads_legacy_v3_checkpoint_folding_post_norm_weight(), test_swiglu_bridge_non_redundant_single_post_gain()

### Community 50 - "test_dashboard_dependency_state.py"
Cohesion: 0.15
Nodes (14): test_changed_ui_constraint_profile_cannot_bypass_pending_restart(), test_changed_ui_install_becomes_ready_after_restart_without_reinstall(), test_explicit_reinstall_of_loaded_ui_requires_restart_even_at_same_version(), test_inherited_ui_with_different_or_unknown_version_requires_diagnostic_restart(), test_inherited_ui_without_local_metadata_can_install_the_same_loaded_version(), test_install_with_preloaded_pinned_ui_module_requires_restart(), test_matching_loaded_and_installed_ui_version_remains_ready(), test_matrix_launcher_preserves_reported_molab_host_widget_versions() (+6 more)

### Community 51 - "repository_study.py"
Cohesion: 0.21
Nodes (18): normalized_code(), prepare_crosscode_tasks(), prepare_repoqa_tasks(), score_diagnostics(), prepare_repository_record(), fetch_tokenizer_assets(), generate_run(), main() (+10 more)

### Community 52 - "benchmark_upload.py"
Cohesion: 0.09
Nodes (13): is_transient_lfs_pointer_error(), retry_delay(), limited(), test_parent_conflict_refreshes_but_keeps_retry_bounded(), always_conflict(), sync(), test_retry_after_date_and_network_failures(), test_transient_lfs_pointer_400_is_retryable_while_other_400_is_fatal() (+5 more)

### Community 53 - "matrix.py"
Cohesion: 0.08
Nodes (21): target_fingerprint(), _backfill_final_stage(), _example_sequence_lengths(), _final_stage_info(), _latest_checkpoint_matches(), _local_standalone_export_valid(), pack_window_microbatches(), _resolve_profile_settings() (+13 more)

### Community 54 - "test_v4_checkpoint_and_patches.py"
Cohesion: 0.08
Nodes (6): test_fast_pipeline_resume_identity_mismatch_and_corrupt_checkpoint(), test_matrix_resume_accepts_token_identical_prompt_source_reformat(), test_patch_paths_ignores_hunk_body_dash_and_plus_prefixes(), test_publish_release_replace_current_deletes_audits(), test_v4_milestone_checkpoints_survive_pruning_and_hub_retention(), _write_ready_ckpt()

### Community 55 - "shutil"
Cohesion: 0.27
Nodes (4): test_exact_benchmark_release_preserves_training_identity_and_rejects_model_changes(), format_code(), main(), render()

### Community 58 - "test_v4_architecture.py"
Cohesion: 0.12
Nodes (7): critical_attention_beta(), test_prepare_sampled_benchmark_collection_invalidates_stale_cache(), test_compute_per_row_cross_query_has_no_host_sync_calls(), test_compute_per_row_cross_query_on_cuda_stays_on_device(), test_compute_per_row_cross_query_vectorized_parity(), test_sdpa_attention_structured_masks_match_tiled_eager(), test_sdpa_cross_attention_matches_eager_and_handles_all_masked_rows()

### Community 59 - "objectives.py"
Cohesion: 0.10
Nodes (14): chunked_differential_cross_entropy(), compute(), _compute_row_weights(), differential_diff_cross_entropy(), _find_hunk_header_spans(), is_unified_diff_target_tokens(), _normalized_token_coefficients(), _pointer_chunk_forward() (+6 more)

### Community 60 - "data/offline_sft.py"
Cohesion: 0.11
Nodes (12): curated_pool_digest(), editing_record(), git_text_lines(), prepare_editing_records(), split_editing_records(), prepare_repository_training(), tokenize_repository_record(), test_legacy_paired_manifest_remains_byte_identical() (+4 more)

### Community 61 - "notebook_dependencies.py"
Cohesion: 0.20
Nodes (5): test_native_import_diagnostic_preserves_original_dependency_failure(), test_native_import_loads_direct_modules_and_expected_symbols(), test_source_bundle_checksum_failure_does_not_activate_source(), activate_notebook_bundle(), import_native_gemma4()

### Community 62 - "test_benchmark_prompt_budget.py"
Cohesion: 0.20
Nodes (4): test_repair_record_type_has_same_prefix_as_explicit_repair_task(), test_shared_budget_uses_full_actual_prompt_without_architecture_specific_truncation(), generate(), TextTokenizer

### Community 63 - "checkpoint.py"
Cohesion: 0.09
Nodes (18): file_digest(), load_matrix_adapters_for_inference(), _milestone_checkpoint_names(), prune_matrix_checkpoints(), restore_matrix_checkpoint(), restore_optimizer_state_by_name(), save_matrix_checkpoint(), synchronize_matrix() (+10 more)

### Community 64 - "build_and_publish_v4_dataset.py"
Cohesion: 0.14
Nodes (16): is_permissive_license(), build_and_verify_mixed_pool(), build_and_verify_release(), _build_v4_notices(), fetch_all_v4_sources(), _iter_jsonl(), _load_gemma4_tokenizers(), _log() (+8 more)

### Community 66 - "scorer_fingerprint"
Cohesion: 0.13
Nodes (13): _extract_match_letter(), extract_mcq_letter(), fallback_letter_regex(), strict_letter(), _clean_extracted_number(), extract_gsm8k_answer(), extract_release_answer(), extract_resilient_answer() (+5 more)

### Community 67 - "torch"
Cohesion: 0.06
Nodes (19): flex_kernel_options(), fused_attention(), attention_tile(), compute_diff_token_weights(), test_flex_backward_head256_sequence_above_small_sequence_branch(), test_flex_joint_gqa_matches_reference_on_cuda(), test_flex_structured_native_masks_across_sequence_lengths(), test_joint_gqa_output_and_gradients_at_native_head_widths() (+11 more)

### Community 68 - "test_context_tasks.py"
Cohesion: 0.10
Nodes (7): task(), test_eval_role_and_invisible_localization_target_rejected(), test_patch_matrix_tokenization_preserves_target_whitespace_and_collator_alignment(), test_prepare_sweqa_instance_id_ignores_correct_answer(), test_repair_benchmark_requests_same_diff_format_for_pair_and_baseline(), test_repair_requires_visible_preimage_without_refilling_context(), test_tokenize_context_task_preserves_target_indentation_and_newlines()

### Community 69 - "curated_sft.py"
Cohesion: 0.14
Nodes (18): prepare_curated_training(), tokenize(), canonical_schedule_records(), rows(), schedule(), test_all_originals_once_with_disjoint_stage_windows(), test_atomic_manifest_reuse_and_fail_closed_mismatch(), test_deterministic_model_independent_schedule_and_mapping() (+10 more)

### Community 72 - "NativeMergedAttention"
Cohesion: 0.14
Nodes (5): _check_transformers_version(), native_config(), NativeMergedAttention, build_joint_visibility(), TestMergedAttentionReference

### Community 74 - "test_pretrained_hf_model.py"
Cohesion: 0.10
Nodes (11): _resolve_backbone_weights(), FastTrainingConfig, test_pretrained_model_subfolder_support_and_repo_creation(), test_bifocalgemma_bin_serialization_and_dtype(), test_bifocalgemma_config_initialization_and_serialization(), test_bifocalgemma_save_and_from_pretrained_roundtrip(), test_fast_pipeline_skips_training_when_already_completed(), test_fast_training_config_step_reconciliation() (+3 more)

### Community 76 - "test_construction_blocks.py"
Cohesion: 0.22
Nodes (3): apply_word_embedding_policy(), EmbeddingPolicyResult, TestWordEmbeddingPolicy

### Community 79 - "compute_step_loss"
Cohesion: 0.15
Nodes (7): compute_step_loss(), extract_trivial_token_ids(), resolve_diff_token_ids(), _build_tiny_bifocal_model(), test_all_bypass_stage1_frozen_decoder_zero_grad_and_encoder_skip(), test_mixed_encoder_bypass_batch_matches_standalone_logits_and_finite_grads(), test_resolve_diff_token_ids_includes_hunk_span_and_newline_tokens()

### Community 82 - "load_verified_tokenizer"
Cohesion: 0.11
Nodes (9): ensure_assets_on_disk(), load_asset_json(), CheckpointRef, _pair(), _ref(), load_verified_tokenizer(), tokenize_repair_example(), download_model() (+1 more)

### Community 83 - "generation.py"
Cohesion: 0.19
Nodes (10): decode_text(), format_encoder_context(), batched_greedy_decode(), generate_diagnostic_text(), generate_patch(), greedy_decode(), GreedyGeneration, repair_prompt_ids() (+2 more)

### Community 84 - "decoder_prompt"
Cohesion: 0.10
Nodes (16): _paired_budget_for(), _context_already_includes_instruction(), decoder_prompt(), _deduplicate_longcodeqa_headers(), encoder_context(), _has_disjoint_structured_context(), _normalize_fim_cursor_marker(), _parse_file_sections() (+8 more)

### Community 85 - "_tiny_model"
Cohesion: 0.12
Nodes (13): build_bifocalgemma_optimizer(), training_policy_table(), update_policy_learning_rates(), build_bifocalgemma_adamw(), build_partitioned_param_groups(), configure_matrix_stage(), _resolve_group_settings(), test_build_training_groups_supports_unified_v4_all_families_and_legacy() (+5 more)

### Community 87 - "RepositorySnapshot"
Cohesion: 0.18
Nodes (10): RepositoryFile, RepositorySnapshot, test_dependency_completion_removes_target_and_retains_real_helper(), TestRealOfflineTokenizers, test_diagnose_patch_application_rescues_recount_without_weakening_strict(), test_missing_old_file_is_still_rejected(), test_modify_add_delete_preserves_unrelated_unicode_bytes(), test_context_budget_and_hidden_tests_are_not_rendered() (+2 more)

### Community 89 - "NativeTinyModel"
Cohesion: 0.18
Nodes (6): ModelOutput, NativeTinyModel, test_cross_scale_frozen_by_default_and_configurable(), test_eval_tiled_encoder_attention_uses_sdpa_and_matches_eager(), spy_sdpa(), test_gate_init_tanh_resolution_dynamic_and_v4_fallback()

### Community 92 - "test_data_releases.py"
Cohesion: 0.15
Nodes (11): pool(), release(), test_archive_source_escape_rejected(), test_eval_public_and_gold_separate(), test_existing_local_pool_cannot_bypass_pinned_identity(), test_fetch_pinned_pool_roundtrip_and_reuse(), test_moving_revision_rejected_without_network(), test_publish_refuses_public_repo_before_upload() (+3 more)

### Community 96 - "curriculum.py"
Cohesion: 0.21
Nodes (8): build_anti_forgetting_curriculum(), build_v4_curriculum(), classify_v4_bucket(), encode_comprehension_prefix(), _encoder_token_count(), is_comprehension_example(), synthesize_comprehension_examples(), test_mixed_pool_v4_curriculum_grounded_and_curated_sft()

### Community 102 - "build_repo_niah_case"
Cohesion: 0.22
Nodes (7): build_repo_niah_case(), _count_niah_tokens(), _encoded_context_tokens(), generate_repo_niah_haystack(), make_distractor_python_chunk(), _render_niah_prompt_tokens(), _build_reponiah_cohort()

### Community 103 - "configure_probe_training"
Cohesion: 0.13
Nodes (10): export_matrix_pretrained_model(), configure_probe_training(), gpu_memory(), optimizer_bytes(), profile_training_group(), tensor_bytes(), test_export_matrix_pretrained_model_with_subfolder_and_tokenizer(), test_export_matrix_pretrained_model() (+2 more)

### Community 104 - "GrokOrScaleLoRA"
Cohesion: 0.24
Nodes (5): build_policy_optimizer(), GrokOrScaleLoRA, orthogonal_direction(), validate_optimizer_config(), test_shared_numbers_and_orthogonal_zero_factor_bootstrap()

### Community 105 - "Seq2SeqBatch"
Cohesion: 0.29
Nodes (3): Seq2SeqBatch, test_forward_prompt_masked_labels_shift_and_noncontiguous_forward_loss(), test_fast_pipeline_batch_edge_cases()

### Community 107 - "configure_full_rank_cross_attention"
Cohesion: 0.14
Nodes (7): configure_full_rank_cross_attention(), clamped_triton_kernel_options(), ensure_hardware_memory_guards(), format_query_injected_context(), patch_matrix_tokenization(), safe_load_verified_tokenizer(), safe_tokenize_context_task()

### Community 108 - "BenchmarkUploadQueue"
Cohesion: 0.20
Nodes (6): BenchmarkUploadQueue, test_durable_backoff_shared_across_models_and_final_retries_without_sleep(), fail(), test_fatal_errors_not_hidden(), test_interval_throttles_periodic_upload_but_final_can_flush(), test_keyboard_interrupt_is_not_swallowed()

### Community 109 - "WigglyDashboard"
Cohesion: 0.24
Nodes (6): WigglyDashboard, model_opens(), test_dashboard_created_before_context_registers_all_displayed_models(), test_layout_and_wrappers_remain_stable_after_gc_and_updates(), test_pre_layout_events_are_preserved_in_durable_monitor_and_first_display(), widget_runtime()

### Community 110 - "remote_reset_plan"
Cohesion: 0.16
Nodes (7): remote_reset_plan(), reset_local_benchmarks(), reset_state(), test_remote_reset_is_scoped_and_receipt_hashes_match(), test_reset_archives_benchmark_underscore_keys_too(), test_reset_archives_evaluation_once_without_changing_training(), main()

### Community 113 - "load_local_native_model"
Cohesion: 0.21
Nodes (5): build_native_model(), load_local_native_model(), load_sft_adapters_for_inference(), transfer_text_checkpoint(), test_local_loader_preflights_and_preserves_shared_words()

### Community 114 - "fit_offline_sft"
Cohesion: 0.32
Nodes (10): cpu_tree(), file_digest(), fit_offline_sft(), emit(), model_stage(), restore_sft_checkpoint(), save_sft_checkpoint(), optimizer_group_manifest() (+2 more)

### Community 115 - "test_matrix_runtime_loader.py"
Cohesion: 0.22
Nodes (16): archive_bytes(), loader(), no_network(), settings(), test_bad_download_never_activates_code(), test_corrupt_local_archive_uses_verified_cache(), test_invalid_generation_modes_cannot_publish(), test_local_preview_missing_archive_explains_publication_without_network() (+8 more)

### Community 116 - "make_experiment_spec"
Cohesion: 0.13
Nodes (20): make_experiment_spec(), tokenize_context_task(), _prompt_ids_with_metadata(), _line_numbers(), _RecordingTokenizer, _SimpleTokenizer, test_encoder_retrieval_augmentation_is_deterministic_zero_leak_and_falls_back_cleanly(), test_eval_decoder_overflow_backoff_keeps_prefix_within_tight_budget() (+12 more)

### Community 120 - "default_training_profiles"
Cohesion: 0.25
Nodes (5): fit_curated_sft(), default_training_profiles(), fit_repository_sft(), test_curated_resume_rejects_runtime_drift(), test_inference_v2_adapter_roundtrip_and_baseline_group()

### Community 121 - "training/diagnostics.py"
Cohesion: 0.32
Nodes (4): encoder_diagnostics(), stratified_subset(), evaluate_sft_loss(), validation_batches()

### Community 122 - "RepairExample"
Cohesion: 0.23
Nodes (7): _git_apply(), normalize_swesmith_record(), NormalizedSWESmithRecord, snapshot_hash(), SWESmithRecord, fixture_records(), TestSWESmithContract

### Community 123 - "test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention"
Cohesion: 0.29
Nodes (3): test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention(), create_commit(), make_412()

### Community 130 - "test_molab_remediation.py"
Cohesion: 0.13
Nodes (8): test_clean_notebooks_have_no_embedded_b85_and_valid_runtime_archive(), test_clean_recipe_version_and_constants(), test_fast_notebook_is_clean_without_embedded_b85(), test_matrix_notebooks_strict_line_count_and_ast(), test_mcq_budget_floor_in_v3_benchmark_logic(), matrix_bundle(), source_bundle(), source_bundle_bytes()

### Community 137 - "ExperimentSpec"
Cohesion: 0.19
Nodes (8): ExperimentSpec, get_experiment(), get_v2_experiment(), validate_experiment_matrix(), _initialization_plan(), main(), run_native_smoke(), TestConstructionEntrypoints

### Community 142 - "JSONLRepairDataset"
Cohesion: 0.11
Nodes (4): collate_fast_batch(), JSONLRepairDataset, SyntheticRepairDataset, test_fast_training_pipeline_features_and_export()

### Community 172 - "native_python.py"
Cohesion: 0.16
Nodes (13): canonical_snapshot_hash(), example_from_record(), NativeTaskResult, score_python_patch(), summarize_native_results(), bounded_threads(), CharacterTokenizer, diff() (+5 more)

### Community 173 - "test_context_benchmark_mcq_budget_floor_execution"
Cohesion: 0.18
Nodes (3): FixtureGenerationModel, FixtureTokenizer, test_context_benchmark_mcq_budget_floor_execution()

### Community 177 - "TinyLossModel"
Cohesion: 0.18
Nodes (3): TestOfflineSFT, TinyLossModel, test_training_resume_keeps_elapsed_from_step_five_through_ten()

### Community 180 - ".forward"
Cohesion: 0.13
Nodes (8): Bf16FullLinear, _compute_per_row_cross_query(), FullCrossTiledAttention, _norm_weight_dtype(), _owns_cross_kv(), _project_cross_kv(), test_model_to_bfloat16_preserves_fp32_master_weights(), test_v3_critical_attention_beta_and_triton_tile_clamping()

### Community 185 - "notebook_launcher.py"
Cohesion: 0.38
Nodes (6): test_matrix_launcher_upload_and_repeated_setup_with_preloaded_marimo(), test_notebook_launcher_handles_bifocalgemma_workspace_name_and_tools_provenance(), _expected_bifocalgemma_path(), _normalized_bytes(), prepare_runtime(), _validate_loaded_modules()

### Community 191 - "context_tasks.py"
Cohesion: 0.10
Nodes (30): _anchor_index_for_repair(), _anti_shortcut_budget(), _apply_decoder_chat_template(), _count_context_tokens(), DisjointContextSplit, _DynamicSection, _extract_dynamic_sections(), _extract_numbered_entries() (+22 more)

### Community 197 - "test_molab_matrix_notebooks.py"
Cohesion: 0.07
Nodes (10): test_anti_forgetting_curriculum_balances_comprehension_and_preserves_length(), test_comprehension_targets_stay_inside_baseline_visible_prefix(), test_fast_training_config_and_pipeline_baseline_single_stage(), test_make_experiment_spec_and_hub_prefix_for_all_ten_models(), test_matrix_baseline_single_stage_resolution(), make_identity(), test_matrix_tokenization_patch_it_encoder_and_query_prefix_contract(), test_pipeline_state_ledger_creation_for_remote_resumption() (+2 more)

## Knowledge Gaps
- **1 isolated node(s):** `bifocalgemma`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 990 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **90 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `RepairCollator` connect `TokenizedRepairExample` to `preflight.py`, `modeling_bifocalgemma.py`, `torch`, `test_context_tasks.py`, `configure_probe_training`, `ExperimentSpec`, `test_memory_efficient_training.py`, `JSONLRepairDataset`, `compute_step_loss`, `run_matrix_stage`, `fit_offline_sft`, `load_verified_tokenizer`, `matrix.py`, `RepositorySnapshot`, `training/diagnostics.py`, `memory_efficient.py`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `stable_fingerprint()` (e.g. with `test_generated_preparation_consumes_frozen_raw_repository_pool()` and `test_legacy_paired_manifest_remains_byte_identical()`) actually correct?**
  _`stable_fingerprint()` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bifocalgemma` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `run_matrix_benchmark` be split into smaller, more focused modules?**
  _Cohesion score 0.10476190476190476 - nodes in this community are weakly interconnected._
- **Why does `BifocalGemmaForCausalLM` connect `BifocalGemmaForCausalLM` to `modeling_bifocalgemma.py`, `configure_probe_training`, `BifocalGemmaConfig`, `test_pretrained_hf_model.py`, `Seq2SeqBatch`, `JSONLRepairDataset`, `test_head_dim_512_routes_training_to_tiled_recompute_and_keeps_eval_and_256_on_sdpa`, `test_full_cross_cached_attention_sdpa_guard_fallback_and_non_left_padded_step_valid`, `.forward`, `bifocalgemma/__init__.py`, `memory_efficient.py`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **Should `modeling_bifocalgemma.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06594071385359952 - nodes in this community are weakly interconnected._
- **Why does `FastTrainingPipeline` connect `FastTrainingPipeline` to `modeling_bifocalgemma.py`, `torch`, `test_molab_matrix_notebooks.py`, `ExperimentSpec`, `BifocalGemmaConfig`, `Seq2SeqBatch`, `test_pretrained_hf_model.py`, `JSONLRepairDataset`, `load_verified_tokenizer`, `test_v4_checkpoint_and_patches.py`?**
  _High betweenness centrality (0.017) - this node is a cross-community bridge._