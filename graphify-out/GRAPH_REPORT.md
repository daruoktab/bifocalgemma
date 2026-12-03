# Graph Report - bifocalgemma  (2026-12-03)

## Corpus Check
- 239 files · ~358,294 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 2, .jsonl 2, .toml 2)

## Summary
- 2616 nodes · 7246 edges · 176 communities (88 shown, 88 thin omitted)
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 864 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `ce751b40`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- preflight.py
- TrainingDashboard
- modeling_bifocalgemma.py
- test_construction_blocks.py
- TestBifocalGemmaArchitecture
- RepositorySnapshot
- TokenizedRepairExample
- test_notebook_dependencies.py
- test_memory_efficient_training.py
- tokenization.py
- json
- math
- schedule.py
- load_curated_pool
- run_matrix_stage
- NativeTinyModel
- test_v4_eval_parity.py
- gsm8k.py
- remediation.py
- test_v4_data_disjoint.py
- test_recovered_completed_training_and_benchmark_resume_skip_completed_work
- checkpoint.py
- build_native_tiny_model
- normalize_context_task
- test_data_remediation.py
- FastTrainingPipeline
- memory_efficient.py
- test_gsm8k.py
- curation.py
- test_training_telemetry.py
- run_external_benchmark
- releases.py
- code_signature
- prepare_context_data.py
- argparse
- test_recover_remote_run_ignores_dot_temp_and_heartbeat_files
- telemetry.py
- BifocalGemmaConfig
- benchmark.py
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
- test_repository_corpus.py
- .config
- test_v4_architecture.py
- objectives.py
- curated_sft.py
- types
- test_benchmark_prompt_budget.py
- pathlib
- build_and_publish_v4_dataset.py
- scorer_fingerprint
- torch
- test_context_tasks.py
- build_repository_corpus
- NativeMergedAttention
- test_pretrained_hf_model.py
- test_construction_blocks.py
- .snapshot
- examples
- configure_full_rank_cross_attention
- molab_matrix_support.py
- tokenize_context_task
- load_verified_tokenizer
- test_effective_benchmark_protocol.py
- _tiny_model
- TestOfflineSFT
- Seq2SeqBatch
- bifocalgemma
- test_matrix_quarantine_legacy_checkpoint_vs_clean_resume
- test_data_releases.py
- contracts.py
- dependency_state
- test_publish_release_replace_current_deletes_audits
- memory_probe.py
- test_export_matrix_pretrained_model_with_subfolder_and_tokenizer
- CachedAttention
- WigglyDashboard
- hashlib
- fit_offline_sft
- test_matrix_runtime_loader.py
- make_experiment_spec
- PackedTokenizedDataset
- fit_curated_sft
- subprocess
- _ProportionalTokenizer
- test_molab_remediation.py
- RecordingStream
- ExperimentSpec
- JSONLRepairDataset
- test_context_benchmark_mcq_budget_floor_execution
- test_matrix_quarantine_corrupt_checkpoint_wipes_and_continues
- test_full_cross_cached_attention_sdpa_guard_fallback_and_non_left_padded_step_valid
- test_offline_sft_training.py
- TrainingLossLog
- .forward
- bifocalgemma/__init__.py
- notebook_launcher.py
- context_tasks.py
- test_molab_matrix_notebooks.py

## God Nodes (most connected - your core abstractions)
1. `stable_fingerprint()` - 66 edges
2. `atomic_json()` - 61 edges
3. `BifocalGemmaForCausalLM` - 54 edges
4. `run_matrix_training()` - 53 edges
5. `load_verified_tokenizer()` - 51 edges
6. `RepositorySnapshot` - 45 edges
7. `run_matrix_benchmark()` - 41 edges
8. `TokenizedRepairExample` - 40 edges
9. `make_experiment_spec()` - 40 edges
10. `BifocalGemmaConfig` - 39 edges

## Surprising Connections (you probably didn't know these)
- `test_bifocalgemma_config_initialization_and_serialization()` --calls--> `BifocalGemmaConfig`  [INFERRED]
  tests/test_pretrained_hf_model.py → src/bifocalgemma/configuration_bifocalgemma.py
- `test_anti_forgetting_curriculum_balances_comprehension_and_preserves_length()` --calls--> `TokenizedRepairExample`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/contracts.py
- `test_comprehension_targets_stay_inside_baseline_visible_prefix()` --calls--> `TokenizedRepairExample`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/contracts.py
- `test_fast_training_config_step_reconciliation()` --uses--> `FastTrainingConfig`  [INFERRED]
  tests/test_pretrained_hf_model.py → src/bifocalgemma/training/fast_pipeline.py
- `decode()` --calls--> `GreedyGeneration`  [INFERRED]
  tests/test_effective_benchmark_protocol.py → src/bifocalgemma/inference/generation.py

## Import Cycles
- 2-file cycle: `src/bifocalgemma/evaluation/context.py -> src/bifocalgemma/evaluation/protocol.py -> src/bifocalgemma/evaluation/context.py`

## Communities (176 total, 88 thin omitted)

### Community 0 - "preflight.py"
Cohesion: 0.11
Nodes (14): build_policy_optimizer(), GrokOrScaleLoRA, orthogonal_direction(), validate_optimizer_config(), current_capacity(), execution_settings(), _gpu_context(), maximum_probe() (+6 more)

### Community 1 - "TrainingDashboard"
Cohesion: 0.18
Nodes (5): loss_chart(), render_dashboard(), TrainingDashboard, test_monitor_escapes_errors_updates_validation_and_exports_html(), test_telemetry_history_appends_all_active_stages()

### Community 2 - "modeling_bifocalgemma.py"
Cohesion: 0.10
Nodes (3): FullCrossCachedAttention, cached_logits(), test_cached_logits_decoder_only_not_polluted_by_cross_attention()

### Community 6 - "RepositorySnapshot"
Cohesion: 0.11
Nodes (28): RepositoryFile, RepositorySnapshot, canonical_snapshot_hash(), _add_missing_git_headers(), apply_patch_to_snapshot(), apply_patch_with_recount(), _apply_validated_patch(), _build_canonical_patch() (+20 more)

### Community 7 - "TokenizedRepairExample"
Cohesion: 0.18
Nodes (5): RepairCollator, __getattr__(), __getattr__(), patch_cross_entropy(), TestDataAndLoss

### Community 8 - "test_notebook_dependencies.py"
Cohesion: 0.11
Nodes (14): simulated_environment(), test_conda_base_is_rejected_before_any_install(), test_cpu_wheel_invalidates_matching_receipt(), test_failed_install_cannot_write_success_receipt(), test_force_reinstall_targets_kernel_and_receipt_skips_next_install(), test_inherited_or_wrong_cuda_torchvision_invalidates_receipt(), test_native_import_diagnostic_preserves_original_dependency_failure(), test_native_import_loads_direct_modules_and_expected_symbols() (+6 more)

### Community 10 - "test_memory_efficient_training.py"
Cohesion: 0.24
Nodes (12): bounded_threads(), examples(), make_model(), test_bf16_many_query_tiles_do_not_accumulate_bf16_kv_rounding(), test_chunked_head_softcap_and_ignored_labels_preserve_loss_and_gradients(), test_failure_records_stage_lengths_ids_and_no_completion(), test_full_stack_loss_logits_and_adapter_gradients_match_eager(), test_mixed_precision_backbone_fp32_adapters_match_native() (+4 more)

### Community 11 - "tokenization.py"
Cohesion: 0.09
Nodes (12): DeveloperAgent, RepairPrediction, CommitPackFTAdapter, DatasetAdapter, EditPackFTAdapter, SWEGymAdapter, SWESmithAdapter, extract_token_ast_features() (+4 more)

### Community 13 - "json"
Cohesion: 0.12
Nodes (30): fetch_public(), matched_eval_cohort(), prepare_crosscodelong(), prepare_longcodeqa(), prepare_sweqa(), write_context_eval(), export_pool(), read_arrow_rows() (+22 more)

### Community 14 - "math"
Cohesion: 0.08
Nodes (16): ProbeLoRALinear, is_cross_bridge_parameter(), is_zero_weight_decay_bridge_parameter(), _build_group_schedule(), Float32Alignment, validate_training_policy(), resolve_training_cadence(), v4_group_defaults() (+8 more)

### Community 15 - "schedule.py"
Cohesion: 0.11
Nodes (24): _apportion_strata_counts(), build_shared_schedule(), canonical_schedule_records(), _digest(), _integer(), _json(), _length_bin(), persist_shared_schedule() (+16 more)

### Community 16 - "load_curated_pool"
Cohesion: 0.15
Nodes (10): load_curated_pool(), ArchiveSnapshotStore, test_repository_pool_requires_context_license_policy_and_coverage(), test_failed_download_removes_partial_bytes(), audit_pool(), audit_views(), main(), _build_v4_notices() (+2 more)

### Community 17 - "run_matrix_stage"
Cohesion: 0.13
Nodes (15): _example_sequence_lengths(), pack_window_microbatches(), _resolve_example_diff_flag(), run_matrix_stage(), backward_window(), _split_microbatch_groups(), compute_example_loss_weights(), fixture_data() (+7 more)

### Community 18 - "NativeTinyModel"
Cohesion: 0.13
Nodes (17): NativeTinyModel, configure_memory_efficient_training(), configure_policy_model(), unified_recipe(), test_cached_uncached_and_batched_greedy_decode_equivalence(), test_configure_full_rank_cross_attention_v3_specs(), test_configure_matrix_stage_parameter_freezing_paired_and_baseline(), test_run_matrix_stage_execution_batch2_and_frozen_decoder_invariance() (+9 more)

### Community 19 - "test_v4_eval_parity.py"
Cohesion: 0.10
Nodes (7): MockCausalLM, MockQwenTokenizer, test_eval_external_baselines_cli_dry_run(), test_external_runner_qwen_bos_none_and_eos_handling(), test_gsm8k_no_space_hash_fix_and_resilient_accuracy_surfacing(), test_humanevalfix_full_function_pass_at_1_and_recount_diagnostic(), test_windowed_file_section_disjoint_split_and_train_eval_parity()

### Community 20 - "gsm8k.py"
Cohesion: 0.05
Nodes (24): _format_score(), print_comparison_table(), print_repair_comparison_table(), print_repair_experiment_table(), print_v4_parity_comparison_table(), digest(), fetch_gsm8k_sources(), fingerprint() (+16 more)

### Community 22 - "remediation.py"
Cohesion: 0.10
Nodes (17): token_profile(), count_syntax_warnings(), empty_syntax_warning_summary(), inspect_python_target(), summarize_admitted_warning_records(), audit_rows(), build_remediated_pool(), event_key() (+9 more)

### Community 23 - "test_v4_data_disjoint.py"
Cohesion: 0.13
Nodes (10): _CharTokenizer, _load_prepare_module(), _numbered_line_numbers(), test_compound_spdx_license_and_crosscodelong_no_duplicate_missing_code(), test_disjoint_split_crosscodelong_repair_and_qa_layouts(), test_format_numbered_code_and_exports(), test_mixed_pool_v4_admits_foundation_before_patch_and_quarantines_context_pool(), test_multifunction_completion_extraction_removes_single_return_cap() (+2 more)

### Community 24 - "test_recovered_completed_training_and_benchmark_resume_skip_completed_work"
Cohesion: 0.10
Nodes (5): test_matrix_entrypoint_local_pool_completed_resume_exports_trained_weights(), download(), local_export(), test_recovered_completed_training_and_benchmark_resume_skip_completed_work(), download()

### Community 25 - "checkpoint.py"
Cohesion: 0.17
Nodes (9): load_matrix_adapters_for_inference(), _milestone_checkpoint_names(), prune_matrix_checkpoints(), restore_matrix_checkpoint(), restore_optimizer_state_by_name(), save_matrix_checkpoint(), synchronize_matrix(), snapshot() (+1 more)

### Community 26 - "build_native_tiny_model"
Cohesion: 0.13
Nodes (7): build_native_tiny_model(), comparison_recipes(), TestNativeIntegration, test_last_token_logits_match_full_head(), test_fp32_alignment_on_bf16_backbone(), test_optimized_native_resume_matches_full_and_rejects_different_recipe(), model()

### Community 27 - "normalize_context_task"
Cohesion: 0.09
Nodes (22): is_permissive_license(), normalize_context_task(), generate_grounded_pool_tasks(), generate_grounded_tasks(), _render(), _sha(), validate_grounded_task(), editing_manifest() (+14 more)

### Community 28 - "test_data_remediation.py"
Cohesion: 0.24
Nodes (13): merge_lineage(), preference(), remediate_records(), record(), test_ast_valid_but_bytecode_invalid_or_warning_target_is_quarantined(), test_canonical_git_patch_batch_including_missing_final_newline(), test_conflicting_event_variants_are_all_quarantined(), test_doc_only_and_warning_targets_are_removed() (+5 more)

### Community 30 - "memory_efficient.py"
Cohesion: 0.08
Nodes (16): joint_visibility_tile(), _kv_slice_bounds(), mask_tile(), sdpa_attention(), sdpa_cross_attention(), _sdpa_supported(), tiled_attention(), _TiledAttention (+8 more)

### Community 31 - "test_gsm8k.py"
Cohesion: 0.16
Nodes (8): FakeTokenizer, fixture_rows(), test_bad_generation_budget_rejected_before_loading_weights(), test_cli_rejects_prediction_from_another_prompt_protocol(), test_release_extraction_and_fixed_denominator(), test_six_generation_paths_cache_assets_and_never_read_gold(), test_target_is_separate_and_shots_use_only_train(), test_verified_preparation_and_input_only_loading()

### Community 32 - "curation.py"
Cohesion: 0.15
Nodes (17): CodeOverlapIndex, curate_paired_sources(), nextcoder_row(), validate_curated_pool_limits(), raw(), test_complete_epoch_training_budget_all_families(), test_cross_source_duplicates_and_nextcoder_variants(), test_disk_index_matches_memory_and_syntax_repairs_are_admitted() (+9 more)

### Community 33 - "test_training_telemetry.py"
Cohesion: 0.17
Nodes (3): test_semantic_identity_allows_comments_and_ui_but_rejects_model_changes(), test_widgets_update_in_place_and_restore_history_without_duplicate_points(), _widget_runtime()

### Community 34 - "run_external_benchmark"
Cohesion: 0.11
Nodes (17): format_crosscodelong_summary(), score_repo_niah_case(), _build_reponiah_cohort(), _collect_int_ids(), extract_generated_tokens(), format_external_prompt(), generate_external_batch(), _load_benchmark_cohort() (+9 more)

### Community 35 - "releases.py"
Cohesion: 0.14
Nodes (16): archive_files(), audit_split_disjointness(), build_release(), digest(), fetch_collection(), main(), publish_release(), rows() (+8 more)

### Community 36 - "code_signature"
Cohesion: 0.19
Nodes (9): code_shingles(), code_signature(), code_tokens(), CodeOverlapMatch, test_indentation_changes_are_not_identical(), test_index_with_legacy_normalization_is_rejected(), test_unparseable_fallback_preserves_whitespace(), test_complete_posting_attestation_survives_read_only_reopen() (+1 more)

### Community 37 - "prepare_context_data.py"
Cohesion: 0.11
Nodes (16): adapt_v4_row(), _all_code_fragment_signatures(), build_gsm8k_fingerprints(), code_fragment_signatures(), _collect_benchmark_quarantine_assets(), completion_from_snapshot(), completions_from_snapshot(), _conversation_to_instruction_context_target() (+8 more)

### Community 38 - "argparse"
Cohesion: 0.11
Nodes (10): compare_predictions(), test_external_activity_reader_does_not_need_running_kernel(), test_paired_bootstrap_and_cohort_rejection(), audit(), emit(), main(), main(), inspect() (+2 more)

### Community 39 - "test_recover_remote_run_ignores_dot_temp_and_heartbeat_files"
Cohesion: 0.15
Nodes (3): download(), test_recover_remote_run_ignores_dot_temp_and_heartbeat_files(), test_recover_remote_run_tolerates_interrupted_recovery_and_rejects_local_only()

### Community 40 - "telemetry.py"
Cohesion: 0.16
Nodes (6): format_duration(), format_stage_display(), _gpu_utilization_snapshot(), LastSeenWidget, phase_category(), test_dashboard_stage_display_formatting()

### Community 41 - "BifocalGemmaConfig"
Cohesion: 0.11
Nodes (9): BifocalGemmaConfig, test_from_pretrained_device_map_and_missing_bridge_validation(), test_from_pretrained_raises_file_not_found_when_weights_missing(), test_generate_multi_eos_per_row_stopping_and_cache_parity(), test_generate_right_padded_matches_left_padded(), test_from_pretrained_backbones_baseline(), test_from_pretrained_backbones_loading(), test_decoupled_full_attn_cross_kv_fp32_master_weights_and_gradients() (+1 more)

### Community 42 - "benchmark.py"
Cohesion: 0.09
Nodes (22): infer_benchmark_weight_tier(), prepare_sampled_benchmark_collection(), resolve_optimal_eval_batch_size(), run_batched_context_benchmark(), activity(), _paired_budget_for(), _render_chat_template(), run_context_benchmark() (+14 more)

### Community 43 - "repository_corpus.py"
Cohesion: 0.07
Nodes (28): ContextWindow, render_window(), select_repository_context(), _terms(), patch_paths(), context_license_evidence(), path_license_evidence(), recognize_license() (+20 more)

### Community 44 - "evaluation/context.py"
Cohesion: 0.07
Nodes (33): _build_paired_eval_header_and_row(), build_repo_niah_case(), _context_already_includes_instruction(), _count_niah_tokens(), decoder_prompt(), _deduplicate_longcodeqa_headers(), _encoded_context_tokens(), encoder_context() (+25 more)

### Community 45 - "BifocalGemmaForCausalLM"
Cohesion: 0.10
Nodes (3): BifocalGemmaForCausalLM, test_bifocalgemma_merge_and_unload(), test_enable_memory_efficient_training_and_softcapping()

### Community 47 - "dynamic_sliding_bifocal_split"
Cohesion: 0.24
Nodes (5): dynamic_sliding_bifocal_split(), _DynamicBlock, _extract_query_terms(), _reassemble_blocks_in_order(), _render_block_group()

### Community 48 - "test_eval_remediation.py"
Cohesion: 0.15
Nodes (8): _CharTokenizer, _DummyEvalModel, test_effective_spec_includes_overflow_fallback_policy(), test_external_runner_resume_and_signature_guard(), test_number_lines_false_preserves_genuine_digit_colon_source_lines(), test_overflow_fallback_recomputes_budget_and_records_metadata(), test_recount_functional_pass_rate_returns_none_on_partial_execution(), _write_mcq_benchmark()

### Community 49 - "SwiGLUDualGateBridge"
Cohesion: 0.12
Nodes (5): NormalizedAlignment, SwiGLUDualGateBridge, test_bridge_init_preserved_across_post_init(), test_swiglu_bridge_loads_legacy_v3_checkpoint_folding_post_norm_weight(), test_swiglu_bridge_non_redundant_single_post_gain()

### Community 50 - "test_dashboard_dependency_state.py"
Cohesion: 0.18
Nodes (15): test_changed_ui_constraint_profile_cannot_bypass_pending_restart(), test_changed_ui_install_becomes_ready_after_restart_without_reinstall(), test_explicit_reinstall_of_loaded_ui_requires_restart_even_at_same_version(), test_inherited_ui_with_different_or_unknown_version_requires_diagnostic_restart(), test_inherited_ui_without_local_metadata_can_install_the_same_loaded_version(), test_install_with_preloaded_pinned_ui_module_requires_restart(), test_matching_loaded_and_installed_ui_version_remains_ready(), test_matrix_launcher_preserves_reported_molab_host_widget_versions() (+7 more)

### Community 51 - "repository_study.py"
Cohesion: 0.24
Nodes (18): get_experiment(), normalized_code(), prepare_crosscode_tasks(), prepare_repoqa_tasks(), score_diagnostics(), fetch_tokenizer_assets(), generate_run(), main() (+10 more)

### Community 52 - "benchmark_upload.py"
Cohesion: 0.07
Nodes (18): is_transient_lfs_pointer_error(), retry_delay(), limited(), test_durable_backoff_shared_across_models_and_final_retries_without_sleep(), fail(), test_fatal_errors_not_hidden(), test_interval_throttles_periodic_upload_but_final_can_flush(), test_keyboard_interrupt_is_not_swallowed() (+10 more)

### Community 53 - "matrix.py"
Cohesion: 0.05
Nodes (29): BenchmarkUploadQueue, benchmark_directory_name(), download_model(), RemoteHeartbeat, target_fingerprint(), _backfill_final_stage(), _build_schedule_for_epochs(), _final_stage_info() (+21 more)

### Community 54 - "test_v4_checkpoint_and_patches.py"
Cohesion: 0.10
Nodes (5): test_fast_pipeline_resume_identity_mismatch_and_corrupt_checkpoint(), test_matrix_resume_accepts_token_identical_prompt_source_reformat(), test_patch_paths_ignores_hunk_body_dash_and_plus_prefixes(), test_v4_milestone_checkpoints_survive_pruning_and_hub_retention(), _write_ready_ckpt()

### Community 55 - "test_repository_corpus.py"
Cohesion: 0.29
Nodes (9): patch_license_evidence(), read_text_archive(), archive(), test_archive_commit_budget_and_static_license(), test_archive_download_retries_incomplete_transport(), read(), test_context_files_are_licensed_separately_from_patch(), test_license_document_include_is_resolved_inside_snapshot() (+1 more)

### Community 58 - "test_v4_architecture.py"
Cohesion: 0.14
Nodes (8): build_native_model(), critical_attention_beta(), test_compute_per_row_cross_query_has_no_host_sync_calls(), test_compute_per_row_cross_query_on_cuda_stays_on_device(), test_compute_per_row_cross_query_vectorized_parity(), test_decoupled_upper_full_attention_cross_kv_topology(), test_sdpa_attention_structured_masks_match_tiled_eager(), test_sdpa_cross_attention_matches_eager_and_handles_all_masked_rows()

### Community 59 - "objectives.py"
Cohesion: 0.08
Nodes (18): chunked_differential_cross_entropy(), chunked_linear_cross_entropy(), compute(), compute_diff_token_weights(), _compute_row_weights(), differential_diff_cross_entropy(), _find_hunk_header_spans(), is_unified_diff_target_tokens() (+10 more)

### Community 60 - "curated_sft.py"
Cohesion: 0.14
Nodes (11): curated_pool_digest(), build_packed_cache(), open_packed_cache(), prepare_curated_training(), tokenize(), tokenize_repository_record(), test_packed_cache_can_be_built_without_tensor_runtime(), test_roundtrip_uses_real_sized_ids_without_modulo_and_verifies_hashes() (+3 more)

### Community 61 - "types"
Cohesion: 0.18
Nodes (4): resolve_diff_token_ids(), test_hunk_span_weight_requires_same_line_close_and_computes_step_loss_with_length_cap(), __init__(), test_resolve_diff_token_ids_includes_hunk_span_and_newline_tokens()

### Community 62 - "test_benchmark_prompt_budget.py"
Cohesion: 0.20
Nodes (4): test_repair_record_type_has_same_prefix_as_explicit_repair_task(), test_shared_budget_uses_full_actual_prompt_without_architecture_specific_truncation(), generate(), TextTokenizer

### Community 63 - "pathlib"
Cohesion: 0.07
Nodes (16): file_digest(), checked_prefix(), recover_remote_run(), _copy_atomic(), retry_delay(), _synchronize_once(), synchronize_run(), atomic_json() (+8 more)

### Community 64 - "build_and_publish_v4_dataset.py"
Cohesion: 0.17
Nodes (15): build_and_verify_mixed_pool(), build_and_verify_release(), _extract_python_fim_from_code(), fetch_all_v4_sources(), _iter_jsonl(), _load_gemma4_tokenizers(), _log(), main() (+7 more)

### Community 66 - "scorer_fingerprint"
Cohesion: 0.10
Nodes (20): completion_metrics(), _extract_match_letter(), extract_mcq_letter(), fallback_letter_regex(), normalize_completion_prediction(), score_context_case(), _sequence_and_identifier_metrics(), strict_letter() (+12 more)

### Community 67 - "torch"
Cohesion: 0.09
Nodes (13): flex_kernel_options(), fused_attention(), attention_tile(), test_flex_backward_head256_sequence_above_small_sequence_branch(), test_flex_joint_gqa_matches_reference_on_cuda(), test_flex_structured_native_masks_across_sequence_lengths(), test_joint_gqa_output_and_gradients_at_native_head_widths(), DummyTrackingTokenizer (+5 more)

### Community 68 - "test_context_tasks.py"
Cohesion: 0.09
Nodes (8): repair_preimage_coverage(), task(), test_eval_role_and_invisible_localization_target_rejected(), test_patch_matrix_tokenization_preserves_target_whitespace_and_collator_alignment(), test_prepare_sweqa_instance_id_ignores_correct_answer(), test_repair_benchmark_requests_same_diff_format_for_pair_and_baseline(), test_repair_requires_visible_preimage_without_refilling_context(), test_tokenize_context_task_preserves_target_indentation_and_newlines()

### Community 69 - "build_repository_corpus"
Cohesion: 0.26
Nodes (4): build_repository_corpus(), prepare_repository_corpus(), RepositoryPreparationLedger, test_preparation_ledger_preserves_records_and_rejects_new_settings()

### Community 72 - "NativeMergedAttention"
Cohesion: 0.14
Nodes (5): _check_transformers_version(), native_config(), NativeMergedAttention, build_joint_visibility(), TestMergedAttentionReference

### Community 74 - "test_pretrained_hf_model.py"
Cohesion: 0.12
Nodes (12): export_matrix_pretrained_model(), _resolve_backbone_weights(), test_pretrained_model_subfolder_support_and_repo_creation(), test_bifocalgemma_bin_serialization_and_dtype(), test_bifocalgemma_config_initialization_and_serialization(), test_bifocalgemma_for_causal_lm_forward_loss_and_generation(), test_bifocalgemma_save_and_from_pretrained_roundtrip(), test_export_matrix_pretrained_model() (+4 more)

### Community 76 - "test_construction_blocks.py"
Cohesion: 0.22
Nodes (3): apply_word_embedding_policy(), EmbeddingPolicyResult, TestWordEmbeddingPolicy

### Community 78 - "examples"
Cohesion: 0.28
Nodes (3): default_training_profiles(), examples(), TestTrainingPolicy

### Community 79 - "configure_full_rank_cross_attention"
Cohesion: 0.12
Nodes (10): configure_full_rank_cross_attention(), compute_step_loss(), extract_trivial_token_ids(), clamped_triton_kernel_options(), ensure_hardware_memory_guards(), _build_tiny_bifocal_model(), test_all_bypass_stage1_frozen_decoder_zero_grad_and_encoder_skip(), test_mixed_encoder_bypass_batch_matches_standalone_logits_and_finite_grads() (+2 more)

### Community 82 - "tokenize_context_task"
Cohesion: 0.22
Nodes (9): _extract_retrieval_candidates(), _is_blocked_retrieval_text(), _resolve_eot_token_id(), _strip_line_number_prefix(), task_prompt(), tokenize_context_task(), _use_disjoint_mode(), test_encoder_retrieval_augmentation_is_deterministic_zero_leak_and_falls_back_cleanly() (+1 more)

### Community 83 - "load_verified_tokenizer"
Cohesion: 0.09
Nodes (18): RepairExample, prepare_editing_records(), split_editing_records(), decode_text(), format_encoder_context(), load_verified_tokenizer(), tokenize_repair_example(), batched_greedy_decode() (+10 more)

### Community 84 - "test_effective_benchmark_protocol.py"
Cohesion: 0.22
Nodes (6): test_effective_allowance(), test_effective_spec_binds_gold_caps_and_runtime_spec(), test_invalid_allowance_fails_explicitly(), test_prepare_sampled_benchmark_collection_invalidates_stale_cache(), test_strict_primary_and_resilient_diagnostic_share_prediction(), test_suite_caps_and_ten_model_allowances()

### Community 85 - "_tiny_model"
Cohesion: 0.11
Nodes (14): build_bifocalgemma_optimizer(), update_policy_learning_rates(), build_bifocalgemma_adamw(), clip_optimizer_group_grads(), _synthetic_cohort(), test_consolidated_optimizer_builder_parity_and_decoder_only_apples_to_apples(), test_matrix_stage_microbatch_invariance_under_heterogeneous_lengths(), test_matrix_stage_multi_epoch_and_zero_freeze_end_to_end() (+6 more)

### Community 89 - "Seq2SeqBatch"
Cohesion: 0.15
Nodes (4): ModelOutput, Seq2SeqBatch, test_forward_prompt_masked_labels_shift_and_noncontiguous_forward_loss(), test_fast_pipeline_batch_edge_cases()

### Community 92 - "test_data_releases.py"
Cohesion: 0.15
Nodes (11): pool(), release(), test_archive_source_escape_rejected(), test_eval_public_and_gold_separate(), test_existing_local_pool_cannot_bypass_pinned_identity(), test_fetch_pinned_pool_roundtrip_and_reuse(), test_moving_revision_rejected_without_network(), test_publish_refuses_public_repo_before_upload() (+3 more)

### Community 96 - "contracts.py"
Cohesion: 0.08
Nodes (12): ensure_assets_on_disk(), load_asset_json(), EvaluationReport, TokenizedRepairExample, build_anti_forgetting_curriculum(), build_v4_curriculum(), classify_v4_bucket(), encode_comprehension_prefix() (+4 more)

### Community 103 - "memory_probe.py"
Cohesion: 0.13
Nodes (12): configure_probe_training(), gpu_memory(), optimizer_bytes(), profile_training_group(), run_length_grid(), synthetic_stress_target(), tensor_bytes(), test_exact_synthetic_lengths_preserve_shift_and_closing_turn() (+4 more)

### Community 109 - "WigglyDashboard"
Cohesion: 0.29
Nodes (6): WigglyDashboard, model_opens(), test_dashboard_created_before_context_registers_all_displayed_models(), test_layout_and_wrappers_remain_stable_after_gc_and_updates(), test_pre_layout_events_are_preserved_in_durable_monitor_and_first_display(), widget_runtime()

### Community 110 - "hashlib"
Cohesion: 0.09
Nodes (13): remote_reset_plan(), reset_local_benchmarks(), reset_state(), source_fingerprints(), WithoutDocstrings, test_remote_reset_is_scoped_and_receipt_hashes_match(), test_reset_archives_benchmark_underscore_keys_too(), test_reset_archives_evaluation_once_without_changing_training() (+5 more)

### Community 114 - "fit_offline_sft"
Cohesion: 0.14
Nodes (17): cpu_tree(), evaluate_sft_loss(), file_digest(), fit_offline_sft(), emit(), model_stage(), restore_sft_checkpoint(), save_sft_checkpoint() (+9 more)

### Community 115 - "test_matrix_runtime_loader.py"
Cohesion: 0.21
Nodes (17): archive_bytes(), loader(), no_network(), settings(), test_bad_download_never_activates_code(), test_corrupt_local_archive_uses_verified_cache(), test_invalid_generation_modes_cannot_publish(), test_local_preview_missing_archive_explains_publication_without_network() (+9 more)

### Community 116 - "make_experiment_spec"
Cohesion: 0.10
Nodes (20): make_experiment_spec(), _prompt_ids_with_metadata(), test_all_ten_batched_runners_execute_shared_allowance_and_reject_changed_gold(), decode(), _line_numbers(), _RecordingTokenizer, _SimpleTokenizer, test_eval_decoder_overflow_backoff_keeps_prefix_within_tight_budget() (+12 more)

### Community 120 - "fit_curated_sft"
Cohesion: 0.29
Nodes (3): run_training_memory_preflight(), fit_curated_sft(), test_curated_resume_rejects_runtime_drift()

### Community 122 - "subprocess"
Cohesion: 0.09
Nodes (13): editing_record(), git_text_lines(), _git_apply(), normalize_swesmith_record(), NormalizedSWESmithRecord, snapshot_hash(), SWESmithRecord, fixture_records() (+5 more)

### Community 130 - "test_molab_remediation.py"
Cohesion: 0.11
Nodes (10): test_clean_notebooks_have_no_embedded_b85_and_valid_runtime_archive(), test_clean_recipe_version_and_constants(), test_fast_notebook_is_clean_without_embedded_b85(), test_matrix_notebooks_strict_line_count_and_ast(), test_mcq_budget_floor_in_v3_benchmark_logic(), matrix_bundle(), main(), render() (+2 more)

### Community 137 - "ExperimentSpec"
Cohesion: 0.12
Nodes (12): BackboneProfile, CheckpointRef, ExperimentSpec, get_v2_experiment(), _pair(), _ref(), validate_experiment_matrix(), BaselineScores (+4 more)

### Community 142 - "JSONLRepairDataset"
Cohesion: 0.09
Nodes (9): collate_fast_batch(), FastTrainingConfig, JSONLRepairDataset, SyntheticRepairDataset, test_warmup_cosine_learning_rate_schedule(), test_fast_training_config_and_pipeline_baseline_single_stage(), test_fast_training_pipeline_features_and_export(), test_fast_training_pipeline_with_jsonl_data_dir() (+1 more)

### Community 173 - "test_context_benchmark_mcq_budget_floor_execution"
Cohesion: 0.18
Nodes (3): FixtureGenerationModel, FixtureTokenizer, test_context_benchmark_mcq_budget_floor_execution()

### Community 177 - "test_offline_sft_training.py"
Cohesion: 0.11
Nodes (5): TestTokenRoleAndDataIdentity, TinyLossModel, limit_threads(), test_cadence_uses_actual_updates_and_final_validation_is_not_duplicated(), test_training_resume_keeps_elapsed_from_step_five_through_ten()

### Community 180 - ".forward"
Cohesion: 0.12
Nodes (8): Bf16FullLinear, _compute_per_row_cross_query(), FullCrossTiledAttention, _norm_weight_dtype(), _owns_cross_kv(), _project_cross_kv(), test_bfloat16_forward_backward_gradient_flow_and_optimizer_step(), test_v3_critical_attention_beta_and_triton_tile_clamping()

### Community 185 - "notebook_launcher.py"
Cohesion: 0.44
Nodes (5): test_notebook_launcher_handles_bifocalgemma_workspace_name_and_tools_provenance(), _expected_bifocalgemma_path(), _normalized_bytes(), prepare_runtime(), _validate_loaded_modules()

### Community 191 - "context_tasks.py"
Cohesion: 0.13
Nodes (23): _anchor_index_for_repair(), _anti_shortcut_budget(), _apply_decoder_chat_template(), _count_context_tokens(), DisjointContextSplit, _DynamicSection, _extract_dynamic_sections(), _extract_numbered_entries() (+15 more)

### Community 197 - "test_molab_matrix_notebooks.py"
Cohesion: 0.06
Nodes (11): test_anti_forgetting_curriculum_balances_comprehension_and_preserves_length(), test_comprehension_targets_stay_inside_baseline_visible_prefix(), test_embedded_bundle_can_be_extracted_and_contains_matrix_support(), test_make_experiment_spec_and_hub_prefix_for_all_ten_models(), test_matrix_baseline_single_stage_resolution(), make_identity(), test_matrix_tokenization_patch_it_encoder_and_query_prefix_contract(), test_notebook_exists_and_is_valid_ast() (+3 more)

## Knowledge Gaps
- **1 isolated node(s):** `bifocalgemma`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 989 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **88 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `BifocalGemmaForCausalLM` connect `BifocalGemmaForCausalLM` to `contracts.py`, `modeling_bifocalgemma.py`, `test_export_matrix_pretrained_model_with_subfolder_and_tokenizer`, `BifocalGemmaConfig`, `test_pretrained_hf_model.py`, `math`, `JSONLRepairDataset`, `test_full_cross_cached_attention_sdpa_guard_fallback_and_non_left_padded_step_valid`, `SwiGLUDualGateBridge`, `.forward`, `bifocalgemma/__init__.py`, `Seq2SeqBatch`, `test_v4_architecture.py`, `memory_efficient.py`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `stable_fingerprint()` (e.g. with `test_generated_preparation_consumes_frozen_raw_repository_pool()` and `test_legacy_paired_manifest_remains_byte_identical()`) actually correct?**
  _`stable_fingerprint()` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bifocalgemma` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `preflight.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11330049261083744 - nodes in this community are weakly interconnected._
- **Why does `load_verified_tokenizer()` connect `load_verified_tokenizer` to `contracts.py`, `build_and_publish_v4_dataset.py`, `build_repository_corpus`, `argparse`, `ExperimentSpec`, `benchmark.py`, `repository_corpus.py`, `evaluation/context.py`, `json`, `hashlib`, `repository_study.py`, `gsm8k.py`, `matrix.py`, `remediation.py`, `subprocess`, `curated_sft.py`, `pathlib`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **Should `modeling_bifocalgemma.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10099573257467995 - nodes in this community are weakly interconnected._
- **Should `test_construction_blocks.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11695906432748537 - nodes in this community are weakly interconnected._