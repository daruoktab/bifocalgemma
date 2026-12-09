# Graph Report - bifocalgemma  (2026-12-09)

## Corpus Check
- 239 files · ~365,361 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 2, .jsonl 2, .toml 2)

## Summary
- 2718 nodes · 7460 edges · 172 communities (88 shown, 84 thin omitted)
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 920 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `68f4030b`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- preflight.py
- TrainingLossLog
- subprocess
- config.py
- test_repository_study.py
- RepairExample
- fast_pipeline.py
- test_notebook_dependencies.py
- tiled_attention
- generation.py
- stable_fingerprint
- matrix.py
- schedule.py
- context_tasks.py
- test_evaluation.py
- FeatureNotReadyError
- test_v4_eval_parity.py
- gsm8k.py
- test_data_remediation.py
- test_v4_data_disjoint.py
- test_recovered_completed_training_and_benchmark_resume_skip_completed_work
- test_fast_pipeline.py
- test_molab_matrix_notebooks.py
- pytest
- patches.py
- FastTrainingPipeline
- modeling_bifocalgemma.py
- RepositorySnapshot
- curation.py
- test_training_telemetry.py
- run_external_benchmark
- json
- prepare_context_data.py
- argparse
- BifocalGemmaConfig
- test_dashboard_dependency_state.py
- BifocalGemmaForCausalLM
- run_batched_context_benchmark
- repository_corpus.py
- decoder_prompt
- run_matrix_training
- load_verified_tokenizer
- test_eval_remediation.py
- load_curated_pool
- _reusable_training_report
- repository_study.py
- benchmark_upload.py
- Any
- test_v4_checkpoint_and_patches.py
- RepairPrediction
- _tiny_model
- test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback
- objectives.py
- data/context.py
- adapters.py
- test_benchmark_prompt_budget.py
- generate_repository_notebook.py
- build_and_publish_v4_dataset.py
- score_context_case
- test_matrix_runtime_loader.py
- test_context_tasks.py
- bifocalgemma/__init__.py
- TiledEncoderAttention
- SwiGLUDualGateBridge
- test_construction_blocks.py
- test_upload_recovery_receipts.py
- fit_offline_sft
- test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention
- run_matrix_stage
- StageLedger
- InferenceCache
- scorer_fingerprint
- Bf16FullLinear
- sys
- RemoteHeartbeat
- bifocalgemma
- benchmark_reset.py
- test_matrix_tokenization_patch_it_encoder_and_query_prefix_contract
- test_export_matrix_pretrained_model_with_subfolder_and_tokenizer
- build_native_tiny_model
- flex_attention.py
- generate_full_matrix_notebooks.py
- test_cross_attention.py
- notebook_launcher.py
- pathlib
- ._prepare_dataloaders
- _extract_retrieval_candidates
- WigglyDashboard
- Float32Alignment
- telemetry.py
- _resolve_eot_token_id
- test_molab_remediation.py
- make_experiment_spec
- test_context_benchmark_mcq_budget_floor_execution
- patch_matrix_tokenization
- .snapshot
- RecordingStream
- test_matrix_quarantine_corrupt_checkpoint_wipes_and_continues
- ExperimentSpec
- resolve_diff_token_ids
- run_length_grid
- CachedAttention
- dependency_state
- cross_attention.py
- NativeTinyModel

## God Nodes (most connected - your core abstractions)
1. `stable_fingerprint()` - 66 edges
2. `atomic_json()` - 61 edges
3. `BifocalGemmaForCausalLM` - 59 edges
4. `run_matrix_training()` - 53 edges
5. `load_verified_tokenizer()` - 51 edges
6. `RepositorySnapshot` - 45 edges
7. `BifocalGemmaConfig` - 42 edges
8. `TokenizedRepairExample` - 41 edges
9. `make_experiment_spec()` - 41 edges
10. `run_matrix_benchmark()` - 41 edges

## Surprising Connections (you probably didn't know these)
- `test_telemetry_history_appends_all_active_stages()` --calls--> `TrainingDashboard`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/training/telemetry.py
- `download()` --calls--> `NativeTinyModel`  [INFERRED]
  tests/test_matrix_schedule_runtime.py → src/bifocalgemma/modeling_bifocalgemma.py
- `test_bifocalgemma_config_initialization_and_serialization()` --calls--> `BifocalGemmaConfig`  [INFERRED]
  tests/test_pretrained_hf_model.py → src/bifocalgemma/configuration_bifocalgemma.py
- `test_pipeline_state_ledger_creation_for_remote_resumption()` --calls--> `StageLedger`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/training/stages.py
- `test_anti_forgetting_curriculum_balances_comprehension_and_preserves_length()` --calls--> `TokenizedRepairExample`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/contracts.py

## Import Cycles
- 2-file cycle: `src/bifocalgemma/evaluation/context.py -> src/bifocalgemma/evaluation/protocol.py -> src/bifocalgemma/evaluation/context.py`

## Communities (172 total, 84 thin omitted)

### Community 0 - "preflight.py"
Cohesion: 0.13
Nodes (13): build_policy_optimizer(), current_capacity(), execution_settings(), _gpu_context(), maximum_probe(), _measure_phase(), seal_report(), select_execution() (+5 more)

### Community 3 - "config.py"
Cohesion: 0.08
Nodes (4): BackboneProfile, EvaluationReport, BaselineScores, test_notebook_stress_helpers_match_shared_library()

### Community 5 - "test_repository_study.py"
Cohesion: 0.10
Nodes (22): canonical_snapshot_hash(), prepare_repository_record(), repository_task_from_row(), RepositoryTask, bounded_threads(), CharacterTokenizer, diff(), ExecutingScoringOptions (+14 more)

### Community 6 - "RepairExample"
Cohesion: 0.11
Nodes (12): editing_record(), git_text_lines(), repository_editing_record(), _git_apply(), normalize_swesmith_record(), NormalizedSWESmithRecord, snapshot_hash(), SWESmithRecord (+4 more)

### Community 7 - "fast_pipeline.py"
Cohesion: 0.07
Nodes (13): ensure_assets_on_disk(), load_asset_json(), Seq2SeqBatch, TokenizedRepairExample, RepairCollator, build_anti_forgetting_curriculum(), encode_comprehension_prefix(), is_comprehension_example() (+5 more)

### Community 8 - "test_notebook_dependencies.py"
Cohesion: 0.11
Nodes (17): simulated_environment(), test_conda_base_is_rejected_before_any_install(), test_cpu_wheel_invalidates_matching_receipt(), test_failed_install_cannot_write_success_receipt(), test_force_reinstall_targets_kernel_and_receipt_skips_next_install(), test_inherited_or_wrong_cuda_torchvision_invalidates_receipt(), test_native_import_diagnostic_preserves_original_dependency_failure(), test_native_import_loads_direct_modules_and_expected_symbols() (+9 more)

### Community 10 - "tiled_attention"
Cohesion: 0.12
Nodes (10): _cuda_supports_sm120_flex(), sdpa_attention(), sdpa_cross_attention(), _sdpa_supported(), _should_use_sdpa_flex(), tiled_attention(), TiledMergedAttention, _try_flash_attn_sliding() (+2 more)

### Community 11 - "generation.py"
Cohesion: 0.29
Nodes (6): decode_text(), format_encoder_context(), generate_diagnostic_text(), generate_patch(), repair_prompt_ids(), _safe_apply_chat_template()

### Community 13 - "stable_fingerprint"
Cohesion: 0.10
Nodes (25): fetch_public(), matched_eval_cohort(), prepare_crosscodelong(), prepare_longcodeqa(), prepare_sweqa(), write_context_eval(), read_arrow_rows(), token_profile() (+17 more)

### Community 14 - "matrix.py"
Cohesion: 0.06
Nodes (25): fit_curated_sft(), _validate_num_epochs(), ProbeLoRALinear, is_zero_weight_decay_bridge_parameter(), GrokOrScaleLoRA, orthogonal_direction(), validate_optimizer_config(), _build_group_schedule() (+17 more)

### Community 15 - "schedule.py"
Cohesion: 0.09
Nodes (27): _build_schedule_for_epochs(), _apportion_strata_counts(), build_shared_schedule(), canonical_schedule_records(), _digest(), _integer(), _json(), _length_bin() (+19 more)

### Community 16 - "context_tasks.py"
Cohesion: 0.10
Nodes (32): _anchor_index_for_repair(), _anti_shortcut_budget(), _apply_decoder_chat_template(), _count_context_tokens(), DisjointContextSplit, dynamic_sliding_bifocal_split(), _DynamicBlock, _DynamicSection (+24 more)

### Community 17 - "test_evaluation.py"
Cohesion: 0.15
Nodes (6): _format_score(), print_comparison_table(), print_repair_comparison_table(), print_repair_experiment_table(), print_v4_parity_comparison_table(), TestEvaluationReporting

### Community 18 - "FeatureNotReadyError"
Cohesion: 0.21
Nodes (4): extract_token_ast_features(), TokenASTFeatures, BuildBlock, FeatureNotReadyError

### Community 19 - "test_v4_eval_parity.py"
Cohesion: 0.07
Nodes (8): MockCausalLM, MockQwenTokenizer, _ProportionalTokenizer, test_external_runner_qwen_bos_none_and_eos_handling(), test_humanevalfix_full_function_pass_at_1_and_recount_diagnostic(), test_reponiah_32k_zero_overflow_for_bifocalgemma_and_qwen25(), test_windowed_file_section_disjoint_split_and_train_eval_parity(), _write_repair_fixture()

### Community 20 - "gsm8k.py"
Cohesion: 0.10
Nodes (22): batched_greedy_decode(), _clean_extracted_number(), digest(), extract_gsm8k_answer(), extract_release_answer(), extract_resilient_answer(), fetch_gsm8k_sources(), fingerprint() (+14 more)

### Community 22 - "test_data_remediation.py"
Cohesion: 0.11
Nodes (24): split_connected_records(), audit_rows(), build_remediated_pool(), event_key(), inspect_structure(), main(), merge_lineage(), preference() (+16 more)

### Community 23 - "test_v4_data_disjoint.py"
Cohesion: 0.12
Nodes (14): build_v4_curriculum(), classify_v4_bucket(), _encoder_token_count(), _CharTokenizer, _load_prepare_module(), _numbered_line_numbers(), test_compound_spdx_license_and_crosscodelong_no_duplicate_missing_code(), test_curated_sft_preserves_shared_schedule_baseline_parity_and_dev_split() (+6 more)

### Community 24 - "test_recovered_completed_training_and_benchmark_resume_skip_completed_work"
Cohesion: 0.10
Nodes (5): test_matrix_entrypoint_local_pool_completed_resume_exports_trained_weights(), download(), local_export(), test_recovered_completed_training_and_benchmark_resume_skip_completed_work(), download()

### Community 25 - "test_fast_pipeline.py"
Cohesion: 0.06
Nodes (17): FastTrainingConfig, DummyTrackingTokenizer, test_anti_forgetting_curriculum_and_stage1_pointer_loss(), test_checkpoint_save_and_resume_lora_scaling(), test_fast_training_pipeline_end_to_end_smoke(), test_jsonl_dataset_query_injection_into_encoder(), test_optimizer_momentum_preserved_stage1_to_stage2(), test_stage1_and_stage2_lora_configuration() (+9 more)

### Community 26 - "test_molab_matrix_notebooks.py"
Cohesion: 0.09
Nodes (7): test_anti_forgetting_curriculum_balances_comprehension_and_preserves_length(), test_comprehension_targets_stay_inside_baseline_visible_prefix(), test_fast_training_config_and_pipeline_baseline_single_stage(), test_pipeline_state_ledger_creation_for_remote_resumption(), test_pointer_loss_gradient_checkpointing_and_trivial_filtering(), test_telemetry_history_appends_all_active_stages(), test_v3_critical_attention_beta_and_triton_tile_clamping()

### Community 27 - "pytest"
Cohesion: 0.06
Nodes (29): normalize_context_task(), generate_grounded_pool_tasks(), generate_grounded_tasks(), _render(), _sha(), validate_grounded_task(), editing_manifest(), validate_context_license_record() (+21 more)

### Community 28 - "patches.py"
Cohesion: 0.14
Nodes (19): _add_missing_git_headers(), apply_patch_to_snapshot(), apply_patch_with_recount(), _apply_validated_patch(), _build_canonical_patch(), diagnose_patch_application(), extract_unified_diff(), _git_text_lines() (+11 more)

### Community 29 - "FastTrainingPipeline"
Cohesion: 0.08
Nodes (3): FastTrainingPipeline, run_fast_training(), configure_probe_training()

### Community 30 - "modeling_bifocalgemma.py"
Cohesion: 0.07
Nodes (11): FullCrossCachedAttention, cached_logits(), _cuda_fused_sdpa_context(), dynamic_layer_checkpointing(), _fused_sdpa_backends(), _get_flash_attn_func(), _ordered_checkpoint_layer_indices(), resolve_uncheckpointed_layer_token_budget() (+3 more)

### Community 31 - "RepositorySnapshot"
Cohesion: 0.18
Nodes (9): RepairExample, RepositoryFile, RepositorySnapshot, example_from_record(), test_dependency_completion_removes_target_and_retains_real_helper(), TestRealOfflineTokenizers, test_missing_old_file_is_still_rejected(), test_modify_add_delete_preserves_unrelated_unicode_bytes() (+1 more)

### Community 32 - "curation.py"
Cohesion: 0.10
Nodes (26): code_shingles(), code_signature(), code_tokens(), CodeOverlapIndex, CodeOverlapMatch, curate_paired_sources(), nextcoder_row(), validate_curated_pool_limits() (+18 more)

### Community 33 - "test_training_telemetry.py"
Cohesion: 0.18
Nodes (3): test_semantic_identity_allows_comments_and_ui_but_rejects_model_changes(), test_widgets_update_in_place_and_restore_history_without_duplicate_points(), _widget_runtime()

### Community 34 - "run_external_benchmark"
Cohesion: 0.12
Nodes (16): _build_reponiah_cohort(), _collect_int_ids(), extract_generated_tokens(), format_external_prompt(), generate_external_batch(), _load_benchmark_cohort(), load_hf_external_model_and_tokenizer(), resolve_external_benchmarks() (+8 more)

### Community 35 - "json"
Cohesion: 0.07
Nodes (34): archive_files(), audit_split_disjointness(), build_release(), digest(), fetch_collection(), main(), publish_release(), rows() (+26 more)

### Community 37 - "prepare_context_data.py"
Cohesion: 0.10
Nodes (23): is_permissive_license(), adapt_v4_row(), _all_code_fragment_signatures(), build_gsm8k_fingerprints(), code_fragment_signatures(), _collect_benchmark_quarantine_assets(), completion_from_snapshot(), completions_from_snapshot() (+15 more)

### Community 38 - "argparse"
Cohesion: 0.08
Nodes (11): compare_predictions(), test_external_activity_reader_does_not_need_running_kernel(), test_paired_bootstrap_and_cohort_rejection(), main(), main(), inspect(), main(), distribution() (+3 more)

### Community 39 - "BifocalGemmaConfig"
Cohesion: 0.08
Nodes (11): BifocalGemmaConfig, _check_transformers_version(), native_config(), test_bfloat16_forward_backward_gradient_flow_and_optimizer_step(), test_bridge_init_preserved_across_post_init(), test_forward_prompt_masked_labels_shift_and_noncontiguous_forward_loss(), test_generate_multi_eos_per_row_stopping_and_cache_parity(), test_generate_right_padded_matches_left_padded() (+3 more)

### Community 40 - "test_dashboard_dependency_state.py"
Cohesion: 0.13
Nodes (16): test_changed_ui_constraint_profile_cannot_bypass_pending_restart(), test_changed_ui_install_becomes_ready_after_restart_without_reinstall(), test_explicit_reinstall_of_loaded_ui_requires_restart_even_at_same_version(), test_inherited_ui_with_different_or_unknown_version_requires_diagnostic_restart(), test_inherited_ui_without_local_metadata_can_install_the_same_loaded_version(), test_install_with_preloaded_pinned_ui_module_requires_restart(), test_matching_loaded_and_installed_ui_version_remains_ready(), test_matrix_launcher_preserves_older_molab_host_marimo_without_restart() (+8 more)

### Community 41 - "BifocalGemmaForCausalLM"
Cohesion: 0.10
Nodes (14): BifocalGemmaForCausalLM, export_matrix_pretrained_model(), _resolve_backbone_weights(), test_cached_logits_decoder_only_not_polluted_by_cross_attention(), test_from_pretrained_device_map_and_missing_bridge_validation(), test_from_pretrained_raises_file_not_found_when_weights_missing(), test_pretrained_model_subfolder_support_and_repo_creation(), test_bifocalgemma_bin_serialization_and_dtype() (+6 more)

### Community 42 - "run_batched_context_benchmark"
Cohesion: 0.14
Nodes (11): infer_benchmark_weight_tier(), prepare_sampled_benchmark_collection(), resolve_optimal_eval_batch_size(), run_batched_context_benchmark(), activity(), run_context_benchmark(), activity(), repair_report_metrics() (+3 more)

### Community 43 - "repository_corpus.py"
Cohesion: 0.06
Nodes (27): count_syntax_warnings(), empty_syntax_warning_summary(), inspect_python_target(), summarize_admitted_warning_records(), ArchiveSnapshotStore, build_repository_corpus(), context_license_evidence(), patch_license_evidence() (+19 more)

### Community 44 - "decoder_prompt"
Cohesion: 0.06
Nodes (37): reserved_output_token_budget(), _build_paired_eval_header_and_row(), build_repo_niah_case(), _context_already_includes_instruction(), _count_niah_tokens(), decoder_prompt(), _deduplicate_longcodeqa_headers(), _encoded_context_tokens() (+29 more)

### Community 45 - "run_matrix_training"
Cohesion: 0.12
Nodes (12): synchronize_matrix(), download_model(), target_fingerprint(), _backfill_final_stage(), run_matrix_benchmark(), snapshot(), run_matrix_training(), run_matrix_training_and_benchmark() (+4 more)

### Community 47 - "load_verified_tokenizer"
Cohesion: 0.18
Nodes (6): CheckpointRef, _pair(), _ref(), load_verified_tokenizer(), tokenize_repair_example(), TestTokenizerVerification

### Community 48 - "test_eval_remediation.py"
Cohesion: 0.16
Nodes (7): _CharTokenizer, _DummyEvalModel, test_effective_spec_includes_overflow_fallback_policy(), test_external_runner_resume_and_signature_guard(), test_number_lines_false_preserves_genuine_digit_colon_source_lines(), test_overflow_fallback_recomputes_budget_and_records_metadata(), _write_mcq_benchmark()

### Community 49 - "load_curated_pool"
Cohesion: 0.23
Nodes (9): export_pool(), curated_pool_digest(), load_curated_pool(), prepare_curated_training(), tokenize(), tokenize_repository_record(), test_frozen_pool_verifies_checksums_before_use(), test_repository_pool_requires_context_license_policy_and_coverage() (+1 more)

### Community 50 - "_reusable_training_report"
Cohesion: 0.20
Nodes (6): _latest_checkpoint_matches(), _local_standalone_export_valid(), _reusable_training_report(), _schedule_signature_matches(), _standalone_export_exists(), _valid_safetensors_file()

### Community 51 - "repository_study.py"
Cohesion: 0.24
Nodes (18): get_experiment(), normalized_code(), prepare_crosscode_tasks(), prepare_repoqa_tasks(), score_diagnostics(), fetch_tokenizer_assets(), generate_run(), main() (+10 more)

### Community 52 - "benchmark_upload.py"
Cohesion: 0.06
Nodes (19): BenchmarkUploadQueue, is_transient_lfs_pointer_error(), retry_delay(), limited(), test_durable_backoff_shared_across_models_and_final_retries_without_sleep(), fail(), test_fatal_errors_not_hidden(), test_interval_throttles_periodic_upload_but_final_can_flush() (+11 more)

### Community 53 - "Any"
Cohesion: 0.22
Nodes (5): _example_sequence_lengths(), _final_stage_info(), pack_window_microbatches(), _resolve_profile_settings(), resolve_training_contract()

### Community 54 - "test_v4_checkpoint_and_patches.py"
Cohesion: 0.09
Nodes (6): test_fast_pipeline_resume_identity_mismatch_and_corrupt_checkpoint(), test_matrix_resume_accepts_token_identical_prompt_source_reformat(), test_patch_paths_ignores_hunk_body_dash_and_plus_prefixes(), test_publish_release_replace_current_deletes_audits(), test_v4_milestone_checkpoints_survive_pruning_and_hub_retention(), _write_ready_ckpt()

### Community 55 - "RepairPrediction"
Cohesion: 0.25
Nodes (3): DeveloperAgent, RepairPrediction, write_swebench_predictions()

### Community 56 - "_tiny_model"
Cohesion: 0.08
Nodes (15): _all_grads_finite(), build_bifocalgemma_optimizer(), extract_trivial_token_ids(), build_bifocalgemma_adamw(), build_partitioned_param_groups(), _resolve_group_settings(), _synthetic_cohort(), test_consolidated_optimizer_builder_parity_and_decoder_only_apples_to_apples() (+7 more)

### Community 58 - "test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback"
Cohesion: 0.09
Nodes (15): critical_attention_beta(), test_compute_per_row_cross_query_on_cuda_stays_on_device(), test_compute_per_row_cross_query_vectorized_parity(), test_cross_scale_frozen_by_default_and_configurable(), test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback(), test_cuda_sm120_sdpa_routes_padded_and_sliding_to_shared_flex_attention(), test_cuda_unpadded_flash_attention_fast_paths_pass_none_mask(), test_decoupled_upper_full_attention_cross_kv_topology() (+7 more)

### Community 59 - "objectives.py"
Cohesion: 0.06
Nodes (25): _resolve_example_diff_flag(), backward_window(), chunked_differential_cross_entropy(), chunked_linear_cross_entropy(), compute(), compute_diff_token_weights(), _compute_row_weights(), compute_example_loss_weights() (+17 more)

### Community 60 - "data/context.py"
Cohesion: 0.48
Nodes (4): ContextWindow, render_window(), select_repository_context(), _terms()

### Community 61 - "adapters.py"
Cohesion: 0.25
Nodes (5): CommitPackFTAdapter, DatasetAdapter, EditPackFTAdapter, SWEGymAdapter, SWESmithAdapter

### Community 62 - "test_benchmark_prompt_budget.py"
Cohesion: 0.20
Nodes (4): test_repair_record_type_has_same_prefix_as_explicit_repair_task(), test_shared_budget_uses_full_actual_prompt_without_architecture_specific_truncation(), generate(), TextTokenizer

### Community 63 - "generate_repository_notebook.py"
Cohesion: 0.33
Nodes (4): main(), render(), source_bundle(), source_bundle_bytes()

### Community 64 - "build_and_publish_v4_dataset.py"
Cohesion: 0.15
Nodes (16): build_and_verify_mixed_pool(), build_and_verify_release(), _build_v4_notices(), _extract_python_fim_from_code(), fetch_all_v4_sources(), _iter_jsonl(), _load_gemma4_tokenizers(), _log() (+8 more)

### Community 66 - "score_context_case"
Cohesion: 0.09
Nodes (15): completion_metrics(), extract_mcq_letter(), normalize_completion_prediction(), score_context_case(), _sequence_and_identifier_metrics(), strict_letter(), _strip_echoed_suffix(), _strip_fim_markers() (+7 more)

### Community 67 - "test_matrix_runtime_loader.py"
Cohesion: 0.38
Nodes (11): archive_bytes(), loader(), no_network(), settings(), test_bad_download_never_activates_code(), test_corrupt_local_archive_uses_verified_cache(), test_local_preview_missing_archive_explains_publication_without_network(), test_release_check_rejects_local_preview() (+3 more)

### Community 68 - "test_context_tasks.py"
Cohesion: 0.10
Nodes (8): repair_preimage_coverage(), task(), test_eval_role_and_invisible_localization_target_rejected(), test_patch_matrix_tokenization_preserves_target_whitespace_and_collator_alignment(), test_prepare_sweqa_instance_id_ignores_correct_answer(), test_repair_benchmark_requests_same_diff_format_for_pair_and_baseline(), test_repair_requires_visible_preimage_without_refilling_context(), test_tokenize_context_task_preserves_target_indentation_and_newlines()

### Community 74 - "SwiGLUDualGateBridge"
Cohesion: 0.05
Nodes (6): NormalizedAlignment, SwiGLUDualGateBridge, TestBifocalGemmaArchitecture, TestGemma4EdgeTopology, test_swiglu_bridge_loads_legacy_v3_checkpoint_folding_post_norm_weight(), test_swiglu_bridge_non_redundant_single_post_gain()

### Community 76 - "test_construction_blocks.py"
Cohesion: 0.22
Nodes (3): apply_word_embedding_policy(), EmbeddingPolicyResult, TestWordEmbeddingPolicy

### Community 77 - "test_upload_recovery_receipts.py"
Cohesion: 0.05
Nodes (9): recover_remote_run(), _copy_atomic(), test_full_then_checkpoint_only_upload_refreshes_receipt_for_cold_resume(), download(), test_recover_remote_run_ignores_dot_temp_and_heartbeat_files(), test_recover_remote_run_tolerates_interrupted_recovery_and_rejects_local_only(), test_recover_remote_run_tolerates_sibling_pretrained_model_exports(), test_standalone_export_requires_matching_remote_contents() (+1 more)

### Community 78 - "fit_offline_sft"
Cohesion: 0.07
Nodes (29): joint_visibility_tile(), encoder_diagnostics(), sample_encoder_mass(), stratified_subset(), cpu_tree(), evaluate_sft_loss(), file_digest(), fit_offline_sft() (+21 more)

### Community 79 - "test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention"
Cohesion: 0.29
Nodes (3): test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention(), create_commit(), make_412()

### Community 80 - "run_matrix_stage"
Cohesion: 0.07
Nodes (23): configure_full_rank_cross_attention(), _resolve_gate_init_tanh(), load_matrix_adapters_for_inference(), _milestone_checkpoint_names(), prune_matrix_checkpoints(), restore_matrix_checkpoint(), restore_optimizer_state_by_name(), save_matrix_checkpoint() (+15 more)

### Community 82 - "StageLedger"
Cohesion: 0.29
Nodes (3): StageLedger, test_matrix_baseline_single_stage_resolution(), make_identity()

### Community 83 - "InferenceCache"
Cohesion: 0.29
Nodes (4): InferenceCache, test_decoupled_full_attn_cross_kv_tiled_vs_cached_parity_and_independence(), test_full_cross_cached_attention_sdpa_guard_fallback_and_non_left_padded_step_valid(), _run_cached()

### Community 84 - "scorer_fingerprint"
Cohesion: 0.10
Nodes (19): _paired_budget_for(), _extract_match_letter(), fallback_letter_regex(), build_effective_benchmark_spec(), effective_generation_budget(), _fingerprint(), gsm8k_report_metrics(), mcq_report_metrics() (+11 more)

### Community 91 - "benchmark_reset.py"
Cohesion: 0.16
Nodes (9): remote_reset_plan(), reset_local_benchmarks(), reset_state(), checked_prefix(), test_remote_reset_is_scoped_and_receipt_hashes_match(), test_reset_archives_benchmark_underscore_keys_too(), test_reset_archives_evaluation_once_without_changing_training(), test_make_experiment_spec_and_hub_prefix_for_all_ten_models() (+1 more)

### Community 97 - "build_native_tiny_model"
Cohesion: 0.06
Nodes (16): build_native_model(), build_native_tiny_model(), NativeMergedAttention, load_local_native_model(), load_sft_adapters_for_inference(), transfer_text_checkpoint(), build_joint_visibility(), gpu_memory() (+8 more)

### Community 101 - "flex_attention.py"
Cohesion: 0.11
Nodes (14): _ensure_dynamo_limits(), flex_kernel_options(), fused_attention(), _get_block_mask(), _make_bi_full_mask_mod(), _make_bi_slide_mask_mod(), _make_causal_full_mask_mod(), _make_causal_slide_mask_mod() (+6 more)

### Community 102 - "generate_full_matrix_notebooks.py"
Cohesion: 0.21
Nodes (7): test_invalid_generation_modes_cannot_publish(), test_publication_only_adds_verified_immutable_runtime(), download(), format_code(), main(), matrix_bundle(), render_notebook()

### Community 103 - "test_cross_attention.py"
Cohesion: 0.12
Nodes (13): attention_tile(), _kv_slice_bounds(), mask_tile(), _TiledAttention, test_flex_attention_sm120_options_cross_and_dynamic_shapes_zero_recompiles_on_cuda(), test_flex_backward_head256_sequence_above_small_sequence_branch(), attention(), test_flex_block_mask_cache_is_scoped_by_batch_and_window() (+5 more)

### Community 104 - "notebook_launcher.py"
Cohesion: 0.44
Nodes (5): test_notebook_launcher_handles_bifocalgemma_workspace_name_and_tools_provenance(), _expected_bifocalgemma_path(), _normalized_bytes(), prepare_runtime(), _validate_loaded_modules()

### Community 105 - "pathlib"
Cohesion: 0.08
Nodes (17): file_digest(), build_packed_cache(), open_packed_cache(), PackedTokenizedDataset, benchmark_directory_name(), _synchronize_once(), synchronize_run(), atomic_json() (+9 more)

### Community 107 - "._prepare_dataloaders"
Cohesion: 0.15
Nodes (4): collate_fast_batch(), JSONLRepairDataset, SyntheticRepairDataset, test_fast_training_pipeline_features_and_export()

### Community 108 - "_extract_retrieval_candidates"
Cohesion: 0.50
Nodes (3): _extract_retrieval_candidates(), _is_blocked_retrieval_text(), _strip_line_number_prefix()

### Community 109 - "WigglyDashboard"
Cohesion: 0.24
Nodes (6): WigglyDashboard, model_opens(), test_dashboard_created_before_context_registers_all_displayed_models(), test_layout_and_wrappers_remain_stable_after_gc_and_updates(), test_pre_layout_events_are_preserved_in_durable_monitor_and_first_display(), widget_runtime()

### Community 113 - "telemetry.py"
Cohesion: 0.13
Nodes (8): format_duration(), format_stage_display(), _gpu_utilization_snapshot(), loss_chart(), render_dashboard(), LastSeenWidget, phase_category(), test_dashboard_stage_display_formatting()

### Community 115 - "test_molab_remediation.py"
Cohesion: 0.12
Nodes (6): test_clean_notebooks_have_no_embedded_b85_and_valid_runtime_archive(), test_clean_recipe_version_and_constants(), test_fast_notebook_is_clean_without_embedded_b85(), test_matrix_notebooks_strict_line_count_and_ast(), test_matrix_quarantine_legacy_checkpoint_vs_clean_resume(), test_mcq_budget_floor_in_v3_benchmark_logic()

### Community 116 - "make_experiment_spec"
Cohesion: 0.11
Nodes (22): make_experiment_spec(), tokenize_context_task(), _line_numbers(), _RecordingTokenizer, _SimpleTokenizer, test_encoder_retrieval_augmentation_is_deterministic_zero_leak_and_falls_back_cleanly(), test_eval_decoder_overflow_backoff_keeps_prefix_within_tight_budget(), test_grounded_line_lookup_stays_in_encoder_and_reconstruction_targets_exact_line() (+14 more)

### Community 118 - "test_context_benchmark_mcq_budget_floor_execution"
Cohesion: 0.18
Nodes (3): FixtureGenerationModel, FixtureTokenizer, test_context_benchmark_mcq_budget_floor_execution()

### Community 120 - "patch_matrix_tokenization"
Cohesion: 0.25
Nodes (4): format_query_injected_context(), patch_matrix_tokenization(), safe_load_verified_tokenizer(), safe_tokenize_context_task()

### Community 137 - "ExperimentSpec"
Cohesion: 0.15
Nodes (7): ExperimentSpec, get_v2_experiment(), validate_experiment_matrix(), _initialization_plan(), main(), run_native_smoke(), TestConstructionEntrypoints

### Community 142 - "resolve_diff_token_ids"
Cohesion: 0.33
Nodes (3): resolve_diff_token_ids(), __init__(), test_resolve_diff_token_ids_includes_hunk_span_and_newline_tokens()

### Community 172 - "run_length_grid"
Cohesion: 0.40
Nodes (4): run_length_grid(), test_length_grid_matches_baseline_budget_and_stops_after_failure(), probe(), test_notebook_sweep_persists_results_per_case()

### Community 180 - "cross_attention.py"
Cohesion: 0.14
Nodes (8): _compute_per_row_cross_query(), FullCrossTiledAttention, _norm_weight_dtype(), _owns_cross_kv(), precompute_decoder_cross_kv(), _project_cross_kv(), test_compute_per_row_cross_query_has_no_host_sync_calls(), test_cross_kv_precompute_and_probe_lora_bf16_fast_exit_parity()

### Community 197 - "NativeTinyModel"
Cohesion: 0.10
Nodes (22): ModelOutput, NativeTinyModel, configure_memory_efficient_training(), run_training_memory_preflight(), unified_recipe(), v4_group_defaults(), examples(), make_model() (+14 more)

## Knowledge Gaps
- **1 isolated node(s):** `bifocalgemma`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 1039 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **84 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `run_batched_context_benchmark()` connect `run_batched_context_benchmark` to `preflight.py`, `score_context_case`, `fast_pipeline.py`, `pathlib`, `ExperimentSpec`, `generation.py`, `decoder_prompt`, `stable_fingerprint`, `matrix.py`, `load_verified_tokenizer`, `run_matrix_training`, `test_eval_remediation.py`, `gsm8k.py`, `scorer_fingerprint`, `FastTrainingPipeline`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `stable_fingerprint()` (e.g. with `test_generated_preparation_consumes_frozen_raw_repository_pool()` and `test_legacy_paired_manifest_remains_byte_identical()`) actually correct?**
  _`stable_fingerprint()` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bifocalgemma` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `preflight.py` be split into smaller, more focused modules?**
  _Cohesion score 0.13405797101449277 - nodes in this community are weakly interconnected._
- **Why does `atomic_json()` connect `pathlib` to `preflight.py`, `stable_fingerprint`, `matrix.py`, `schedule.py`, `run_external_benchmark`, `json`, `prepare_context_data.py`, `argparse`, `run_batched_context_benchmark`, `decoder_prompt`, `run_matrix_training`, `benchmark_upload.py`, `build_and_publish_v4_dataset.py`, `test_upload_recovery_receipts.py`, `fit_offline_sft`, `run_matrix_stage`, `StageLedger`, `RemoteHeartbeat`, `benchmark_reset.py`, `test_cross_attention.py`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **Should `config.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07686274509803921 - nodes in this community are weakly interconnected._
- **Why does `stable_fingerprint()` connect `stable_fingerprint` to `preflight.py`, `RepairExample`, `matrix.py`, `test_data_remediation.py`, `test_v4_data_disjoint.py`, `test_recovered_completed_training_and_benchmark_resume_skip_completed_work`, `pytest`, `curation.py`, `json`, `prepare_context_data.py`, `run_batched_context_benchmark`, `repository_corpus.py`, `decoder_prompt`, `run_matrix_training`, `load_curated_pool`, `_reusable_training_report`, `Any`, `StageLedger`, `pathlib`, `make_experiment_spec`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._