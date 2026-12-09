# Graph Report - bifocalgemma  (2026-12-09)

## Corpus Check
- 239 files · ~365,171 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 2, .jsonl 2, .toml 2)

## Summary
- 2710 nodes · 7450 edges · 179 communities (94 shown, 85 thin omitted)
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 919 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `b80cb91e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- preflight.py
- wiggly_dashboard.py
- subprocess
- contracts.py
- test_repository_study.py
- RepairExample
- TokenizedRepairExample
- test_notebook_dependencies.py
- test_memory_efficient_training.py
- tokenization.py
- pathlib
- math
- schedule.py
- context_tasks.py
- test_evaluation.py
- dataclasses
- test_v4_eval_parity.py
- gsm8k.py
- test_data_remediation.py
- test_v4_data_disjoint.py
- test_recovered_completed_training_and_benchmark_resume_skip_completed_work
- test_fast_pipeline.py
- build_native_tiny_model
- pytest
- patches.py
- FastTrainingPipeline
- modeling_bifocalgemma.py
- training/offline_sft.py
- curation.py
- test_training_telemetry.py
- run_external_benchmark
- json
- prepare_context_data.py
- collections
- configuration_bifocalgemma.py
- test_dashboard_dependency_state.py
- BifocalGemmaForCausalLM
- run_batched_context_benchmark
- repository_corpus.py
- decoder_prompt
- run_matrix_benchmark
- repository.py
- test_eval_remediation.py
- json
- _reusable_training_report
- repository_study.py
- benchmark_upload.py
- matrix.py
- test_v4_checkpoint_and_patches.py
- TestBifocalGemmaArchitecture
- test_v4_optimizer_schedule.py
- test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback
- objectives.py
- data/context.py
- hashlib
- test_benchmark_prompt_budget.py
- test_gsm8k.py
- build_and_publish_v4_dataset.py
- score_context_case
- test_matrix_runtime_loader.py
- test_context_tasks.py
- curriculum.py
- NativeMergedAttention
- SwiGLUDualGateBridge
- test_construction_blocks.py
- test_upload_recovery_receipts.py
- examples
- test_effective_benchmark_protocol.py
- test_v4_architecture.py
- memory_probe.py
- greedy_decode
- scorer_fingerprint
- dynamic_layer_checkpointing
- sys
- test_editing_manifest.py
- bifocalgemma
- copy
- build_repo_niah_case
- split_disjoint_context
- checkpoint_transfer.py
- flex_attention.py
- time
- test_cross_attention.py
- notebook_launcher.py
- audit_context_release.py
- ._prepare_dataloaders
- WigglyDashboard
- checkpoint.py
- telemetry.py
- eval_external_baselines.py
- test_molab_remediation.py
- make_experiment_spec
- test_context_benchmark_mcq_budget_floor_execution
- PackedTokenizedDataset
- patch_matrix_tokenization
- load_asset_json
- _gpu_utilization_snapshot
- .snapshot
- RecordingStream
- test_matrix_quarantine_legacy_checkpoint_vs_clean_resume
- test_matrix_quarantine_corrupt_checkpoint_wipes_and_continues
- ExperimentSpec
- _ProportionalTokenizer
- types
- run_length_grid
- CachedAttention
- dependency_state
- cross_attention.py
- test_all_ten_batched_runners_execute_shared_allowance_and_reject_changed_gold
- test_fast_pipeline_respects_learnable_cross_scale_default_and_override
- test_molab_matrix_notebooks.py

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
- `decode()` --calls--> `GreedyGeneration`  [INFERRED]
  tests/test_effective_benchmark_protocol.py → src/bifocalgemma/inference/generation.py
- `download()` --calls--> `NativeTinyModel`  [INFERRED]
  tests/test_matrix_schedule_runtime.py → src/bifocalgemma/modeling_bifocalgemma.py
- `test_pipeline_state_ledger_creation_for_remote_resumption()` --calls--> `StageLedger`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/training/stages.py
- `test_v3_critical_attention_beta_and_triton_tile_clamping()` --calls--> `_compute_per_row_cross_query()`  [INFERRED]
  tests/test_molab_matrix_notebooks.py → src/bifocalgemma/models/cross_attention.py
- `test_gsm8k_no_space_hash_fix_and_resilient_accuracy_surfacing()` --calls--> `score_context_case()`  [INFERRED]
  tests/test_v4_eval_parity.py → src/bifocalgemma/evaluation/context.py

## Import Cycles
- 2-file cycle: `src/bifocalgemma/evaluation/context.py -> src/bifocalgemma/evaluation/protocol.py -> src/bifocalgemma/evaluation/context.py`

## Communities (179 total, 85 thin omitted)

### Community 0 - "preflight.py"
Cohesion: 0.11
Nodes (14): build_policy_optimizer(), GrokOrScaleLoRA, orthogonal_direction(), validate_optimizer_config(), current_capacity(), execution_settings(), _gpu_context(), maximum_probe() (+6 more)

### Community 1 - "wiggly_dashboard.py"
Cohesion: 0.22
Nodes (3): LastSeenWidget, phase_category(), TrainingLossLog

### Community 2 - "subprocess"
Cohesion: 0.15
Nodes (8): canonical_snapshot_hash(), NativeTaskResult, score_python_patch(), summarize_native_results(), test_static_helpers_and_official_tokenizer_class_do_not_import_torch(), test_repository_notebook_bundle_is_synchronized(), test_native_score_pass_fail_disabled_and_runtime(), test_unittest_results_and_early_exit_do_not_false_pass()

### Community 3 - "contracts.py"
Cohesion: 0.10
Nodes (3): EvaluationReport, TestTokenRoleAndDataIdentity, test_notebook_stress_helpers_match_shared_library()

### Community 5 - "test_repository_study.py"
Cohesion: 0.12
Nodes (16): prepare_repository_record(), prepare_repository_record_with_snapshot(), repository_task_from_row(), RepositoryTask, CharacterTokenizer, diff(), ExecutingScoringOptions, fixture() (+8 more)

### Community 6 - "RepairExample"
Cohesion: 0.18
Nodes (8): _git_apply(), normalize_swesmith_record(), NormalizedSWESmithRecord, snapshot_hash(), SWESmithRecord, fixture_records(), TestSWESmithContract, TestTokenizerVerification

### Community 7 - "TokenizedRepairExample"
Cohesion: 0.08
Nodes (13): Seq2SeqBatch, TokenizedRepairExample, RepairCollator, __getattr__(), run_training_memory_preflight(), __getattr__(), synthetic_stress_target(), patch_cross_entropy() (+5 more)

### Community 8 - "test_notebook_dependencies.py"
Cohesion: 0.11
Nodes (17): simulated_environment(), test_conda_base_is_rejected_before_any_install(), test_cpu_wheel_invalidates_matching_receipt(), test_failed_install_cannot_write_success_receipt(), test_force_reinstall_targets_kernel_and_receipt_skips_next_install(), test_inherited_or_wrong_cuda_torchvision_invalidates_receipt(), test_native_import_diagnostic_preserves_original_dependency_failure(), test_native_import_loads_direct_modules_and_expected_symbols() (+9 more)

### Community 10 - "test_memory_efficient_training.py"
Cohesion: 0.25
Nodes (13): configure_memory_efficient_training(), bounded_threads(), examples(), make_model(), test_bf16_many_query_tiles_do_not_accumulate_bf16_kv_rounding(), test_chunked_head_softcap_and_ignored_labels_preserve_loss_and_gradients(), test_failure_records_stage_lengths_ids_and_no_completion(), test_full_stack_loss_logits_and_adapter_gradients_match_eager() (+5 more)

### Community 11 - "tokenization.py"
Cohesion: 0.11
Nodes (13): DeveloperAgent, RepairExample, RepairPrediction, example_from_record(), decode_text(), format_encoder_context(), tokenize_repair_example(), write_swebench_predictions() (+5 more)

### Community 13 - "pathlib"
Cohesion: 0.06
Nodes (33): fetch_public(), matched_eval_cohort(), prepare_crosscodelong(), prepare_longcodeqa(), prepare_sweqa(), write_context_eval(), file_digest(), curated_pool_digest() (+25 more)

### Community 14 - "math"
Cohesion: 0.09
Nodes (21): fit_curated_sft(), ProbeLoRALinear, _build_group_schedule(), build_training_groups(), configure_policy_model(), default_training_profiles(), Float32Alignment, training_policy_table() (+13 more)

### Community 15 - "schedule.py"
Cohesion: 0.10
Nodes (26): _apportion_strata_counts(), build_shared_schedule(), canonical_schedule_records(), _digest(), _integer(), _json(), _length_bin(), persist_shared_schedule() (+18 more)

### Community 16 - "context_tasks.py"
Cohesion: 0.11
Nodes (25): _anti_shortcut_budget(), _apply_decoder_chat_template(), _count_context_tokens(), DisjointContextSplit, dynamic_sliding_bifocal_split(), _DynamicBlock, _DynamicSection, _extract_dynamic_sections() (+17 more)

### Community 17 - "test_evaluation.py"
Cohesion: 0.14
Nodes (7): BaselineScores, _format_score(), print_comparison_table(), print_repair_comparison_table(), print_repair_experiment_table(), print_v4_parity_comparison_table(), TestEvaluationReporting

### Community 18 - "dataclasses"
Cohesion: 0.12
Nodes (9): CommitPackFTAdapter, DatasetAdapter, EditPackFTAdapter, SWEGymAdapter, SWESmithAdapter, extract_token_ast_features(), TokenASTFeatures, BuildBlock (+1 more)

### Community 19 - "test_v4_eval_parity.py"
Cohesion: 0.10
Nodes (7): MockCausalLM, MockQwenTokenizer, test_external_runner_qwen_bos_none_and_eos_handling(), test_gsm8k_no_space_hash_fix_and_resilient_accuracy_surfacing(), test_humanevalfix_full_function_pass_at_1_and_recount_diagnostic(), test_windowed_file_section_disjoint_split_and_train_eval_parity(), _write_repair_fixture()

### Community 20 - "gsm8k.py"
Cohesion: 0.15
Nodes (16): _clean_extracted_number(), digest(), extract_gsm8k_answer(), extract_release_answer(), extract_resilient_answer(), fetch_gsm8k_sources(), fingerprint(), generate_gsm8k() (+8 more)

### Community 22 - "test_data_remediation.py"
Cohesion: 0.11
Nodes (23): split_connected_records(), audit_rows(), build_remediated_pool(), event_key(), inspect_structure(), main(), merge_lineage(), preference() (+15 more)

### Community 23 - "test_v4_data_disjoint.py"
Cohesion: 0.15
Nodes (10): _CharTokenizer, _load_prepare_module(), _numbered_line_numbers(), test_compound_spdx_license_and_crosscodelong_no_duplicate_missing_code(), test_disjoint_split_completion_zero_overlap_and_three_way_parity(), test_mixed_pool_v4_admits_foundation_before_patch_and_quarantines_context_pool(), test_mixed_pool_v4_curriculum_grounded_and_curated_sft(), test_multifunction_completion_extraction_removes_single_return_cap() (+2 more)

### Community 24 - "test_recovered_completed_training_and_benchmark_resume_skip_completed_work"
Cohesion: 0.10
Nodes (5): test_matrix_entrypoint_local_pool_completed_resume_exports_trained_weights(), download(), local_export(), test_recovered_completed_training_and_benchmark_resume_skip_completed_work(), download()

### Community 25 - "test_fast_pipeline.py"
Cohesion: 0.11
Nodes (7): DummyTrackingTokenizer, test_anti_forgetting_curriculum_and_stage1_pointer_loss(), test_checkpoint_save_and_resume_lora_scaling(), test_fast_training_pipeline_end_to_end_smoke(), test_jsonl_dataset_query_injection_into_encoder(), test_optimizer_momentum_preserved_stage1_to_stage2(), test_warmup_cosine_learning_rate_schedule()

### Community 26 - "build_native_tiny_model"
Cohesion: 0.24
Nodes (3): build_native_tiny_model(), TestNativeIntegration, test_last_token_logits_match_full_head()

### Community 27 - "pytest"
Cohesion: 0.22
Nodes (10): normalize_context_task(), generate_grounded_pool_tasks(), generate_grounded_tasks(), _render(), _sha(), validate_grounded_task(), parent(), test_evaluation_and_unlicensed_sources_rejected() (+2 more)

### Community 28 - "patches.py"
Cohesion: 0.12
Nodes (23): RepositoryFile, RepositorySnapshot, _add_missing_git_headers(), apply_patch_to_snapshot(), apply_patch_with_recount(), _apply_validated_patch(), _build_canonical_patch(), diagnose_patch_application() (+15 more)

### Community 30 - "modeling_bifocalgemma.py"
Cohesion: 0.06
Nodes (15): FullCrossCachedAttention, cached_logits(), build_joint_visibility(), _cuda_fused_sdpa_context(), _cuda_supports_sm120_flex(), _fused_sdpa_backends(), _get_flash_attn_func(), joint_visibility_tile() (+7 more)

### Community 31 - "training/offline_sft.py"
Cohesion: 0.20
Nodes (11): encoder_diagnostics(), stratified_subset(), cpu_tree(), evaluate_sft_loss(), file_digest(), restore_sft_checkpoint(), save_sft_checkpoint(), validation_batches() (+3 more)

### Community 32 - "curation.py"
Cohesion: 0.08
Nodes (31): code_signature(), CodeOverlapIndex, curate_paired_sources(), export_pool(), nextcoder_row(), validate_curated_pool_limits(), count_syntax_warnings(), empty_syntax_warning_summary() (+23 more)

### Community 33 - "test_training_telemetry.py"
Cohesion: 0.18
Nodes (3): test_semantic_identity_allows_comments_and_ui_but_rejects_model_changes(), test_widgets_update_in_place_and_restore_history_without_duplicate_points(), _widget_runtime()

### Community 34 - "run_external_benchmark"
Cohesion: 0.14
Nodes (13): format_crosscodelong_summary(), _build_reponiah_cohort(), _collect_int_ids(), extract_generated_tokens(), format_external_prompt(), generate_external_batch(), _load_benchmark_cohort(), load_hf_external_model_and_tokenizer() (+5 more)

### Community 35 - "json"
Cohesion: 0.09
Nodes (26): archive_files(), audit_split_disjointness(), build_release(), digest(), fetch_collection(), main(), publish_release(), rows() (+18 more)

### Community 37 - "prepare_context_data.py"
Cohesion: 0.10
Nodes (24): is_permissive_license(), adapt_v4_row(), _all_code_fragment_signatures(), benchmarks(), build_gsm8k_fingerprints(), code_fragment_signatures(), _collect_benchmark_quarantine_assets(), completion_from_snapshot() (+16 more)

### Community 38 - "collections"
Cohesion: 0.16
Nodes (5): main(), distribution(), main(), profile(), main()

### Community 39 - "configuration_bifocalgemma.py"
Cohesion: 0.10
Nodes (3): _check_transformers_version(), native_config(), BifocalGemmaPreTrainedModel

### Community 40 - "test_dashboard_dependency_state.py"
Cohesion: 0.18
Nodes (12): test_changed_ui_constraint_profile_cannot_bypass_pending_restart(), test_changed_ui_install_becomes_ready_after_restart_without_reinstall(), test_explicit_reinstall_of_loaded_ui_requires_restart_even_at_same_version(), test_inherited_ui_with_different_or_unknown_version_requires_diagnostic_restart(), test_inherited_ui_without_local_metadata_can_install_the_same_loaded_version(), test_install_with_preloaded_pinned_ui_module_requires_restart(), test_matching_loaded_and_installed_ui_version_remains_ready(), test_matrix_launcher_preserves_reported_molab_host_widget_versions() (+4 more)

### Community 41 - "BifocalGemmaForCausalLM"
Cohesion: 0.05
Nodes (34): BifocalGemmaConfig, BifocalGemmaForCausalLM, export_matrix_pretrained_model(), _resolve_backbone_weights(), FastTrainingConfig, test_bfloat16_forward_backward_gradient_flow_and_optimizer_step(), test_bridge_init_preserved_across_post_init(), test_cached_logits_decoder_only_not_polluted_by_cross_attention() (+26 more)

### Community 42 - "run_batched_context_benchmark"
Cohesion: 0.21
Nodes (11): prepare_sampled_benchmark_collection(), run_batched_context_benchmark(), activity(), run_context_benchmark(), activity(), fit_offline_sft(), emit(), model_stage() (+3 more)

### Community 43 - "repository_corpus.py"
Cohesion: 0.08
Nodes (20): ArchiveSnapshotStore, build_repository_corpus(), context_license_evidence(), patch_license_evidence(), path_license_evidence(), prepare_repository_corpus(), read_text_archive(), recognize_license() (+12 more)

### Community 44 - "decoder_prompt"
Cohesion: 0.09
Nodes (28): reserved_output_token_budget(), _build_paired_eval_header_and_row(), _context_already_includes_instruction(), decoder_prompt(), _deduplicate_longcodeqa_headers(), encoder_context(), _extract_full_python_code(), greedy_decode() (+20 more)

### Community 45 - "run_matrix_benchmark"
Cohesion: 0.13
Nodes (9): reset_local_benchmarks(), _backfill_final_stage(), run_matrix_benchmark(), check_legacy_artifacts(), progress(), latest_checkpoint(), StageLedger, test_reset_archives_benchmark_underscore_keys_too() (+1 more)

### Community 47 - "repository.py"
Cohesion: 0.17
Nodes (12): read_arrow_rows(), token_profile(), audit_repository_sources(), build_benchmark_index(), build_full_pool(), rows(), fetch_benchmark_files(), main() (+4 more)

### Community 48 - "test_eval_remediation.py"
Cohesion: 0.16
Nodes (7): _CharTokenizer, _DummyEvalModel, test_effective_spec_includes_overflow_fallback_policy(), test_external_runner_resume_and_signature_guard(), test_number_lines_false_preserves_genuine_digit_colon_source_lines(), test_overflow_fallback_recomputes_budget_and_records_metadata(), _write_mcq_benchmark()

### Community 49 - "json"
Cohesion: 0.16
Nodes (10): compare_predictions(), test_remote_reset_is_scoped_and_receipt_hashes_match(), test_exact_benchmark_release_preserves_training_identity_and_rejects_model_changes(), test_paired_bootstrap_and_cohort_rejection(), test_view_record_json_is_lossless_and_gsm_shots_are_explicit(), audit(), emit(), main() (+2 more)

### Community 50 - "_reusable_training_report"
Cohesion: 0.14
Nodes (7): _latest_checkpoint_matches(), _local_standalone_export_valid(), _reusable_training_report(), _schedule_signature_matches(), _standalone_export_exists(), _valid_safetensors_file(), test_standalone_export_requires_matching_remote_contents()

### Community 51 - "repository_study.py"
Cohesion: 0.24
Nodes (18): get_experiment(), normalized_code(), prepare_crosscode_tasks(), prepare_repoqa_tasks(), score_diagnostics(), fetch_tokenizer_assets(), generate_run(), main() (+10 more)

### Community 52 - "benchmark_upload.py"
Cohesion: 0.07
Nodes (19): BenchmarkUploadQueue, is_transient_lfs_pointer_error(), retry_delay(), limited(), test_durable_backoff_shared_across_models_and_final_retries_without_sleep(), fail(), test_fatal_errors_not_hidden(), test_interval_throttles_periodic_upload_but_final_can_flush() (+11 more)

### Community 53 - "matrix.py"
Cohesion: 0.10
Nodes (13): target_fingerprint(), _build_schedule_for_epochs(), _example_sequence_lengths(), _final_stage_info(), pack_window_microbatches(), _resolve_profile_settings(), resolve_training_contract(), run_matrix_training() (+5 more)

### Community 54 - "test_v4_checkpoint_and_patches.py"
Cohesion: 0.08
Nodes (6): test_fast_pipeline_resume_identity_mismatch_and_corrupt_checkpoint(), test_matrix_resume_accepts_token_identical_prompt_source_reformat(), test_patch_paths_ignores_hunk_body_dash_and_plus_prefixes(), test_publish_release_replace_current_deletes_audits(), test_v4_milestone_checkpoints_survive_pruning_and_hub_retention(), _write_ready_ckpt()

### Community 56 - "test_v4_optimizer_schedule.py"
Cohesion: 0.07
Nodes (23): build_bifocalgemma_optimizer(), is_cross_bridge_parameter(), is_zero_weight_decay_bridge_parameter(), v4_group_defaults(), v4_optimizer_defaults(), build_bifocalgemma_adamw(), build_partitioned_param_groups(), classify_bifocalgemma_parameter() (+15 more)

### Community 58 - "test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback"
Cohesion: 0.07
Nodes (18): configure_full_rank_cross_attention(), clamped_triton_kernel_options(), critical_attention_beta(), ensure_hardware_memory_guards(), test_compute_per_row_cross_query_on_cuda_stays_on_device(), test_compute_per_row_cross_query_vectorized_parity(), test_cross_scale_frozen_by_default_and_configurable(), test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback() (+10 more)

### Community 59 - "objectives.py"
Cohesion: 0.06
Nodes (27): _resolve_example_diff_flag(), backward_window(), chunked_differential_cross_entropy(), chunked_linear_cross_entropy(), compute(), compute_diff_token_weights(), _compute_row_weights(), compute_example_loss_weights() (+19 more)

### Community 60 - "data/context.py"
Cohesion: 0.48
Nodes (4): ContextWindow, render_window(), select_repository_context(), _terms()

### Community 61 - "hashlib"
Cohesion: 0.16
Nodes (8): code_shingles(), code_tokens(), CodeOverlapMatch, editing_record(), git_text_lines(), repository_editing_record(), refresh_patch_targets(), TestOfflineEditing

### Community 62 - "test_benchmark_prompt_budget.py"
Cohesion: 0.20
Nodes (4): test_repair_record_type_has_same_prefix_as_explicit_repair_task(), test_shared_budget_uses_full_actual_prompt_without_architecture_specific_truncation(), generate(), TextTokenizer

### Community 63 - "test_gsm8k.py"
Cohesion: 0.17
Nodes (8): FakeTokenizer, fixture_rows(), test_bad_generation_budget_rejected_before_loading_weights(), test_cli_rejects_prediction_from_another_prompt_protocol(), test_release_extraction_and_fixed_denominator(), test_six_generation_paths_cache_assets_and_never_read_gold(), test_target_is_separate_and_shots_use_only_train(), test_verified_preparation_and_input_only_loading()

### Community 64 - "build_and_publish_v4_dataset.py"
Cohesion: 0.15
Nodes (17): atomic_json(), build_and_verify_mixed_pool(), build_and_verify_release(), _build_v4_notices(), _extract_python_fim_from_code(), fetch_all_v4_sources(), _iter_jsonl(), _load_gemma4_tokenizers() (+9 more)

### Community 66 - "score_context_case"
Cohesion: 0.10
Nodes (14): completion_metrics(), extract_mcq_letter(), normalize_completion_prediction(), score_context_case(), _sequence_and_identifier_metrics(), strict_letter(), _strip_echoed_suffix(), _strip_fim_markers() (+6 more)

### Community 67 - "test_matrix_runtime_loader.py"
Cohesion: 0.24
Nodes (14): archive_bytes(), loader(), no_network(), settings(), test_bad_download_never_activates_code(), test_corrupt_local_archive_uses_verified_cache(), test_invalid_generation_modes_cannot_publish(), test_local_preview_missing_archive_explains_publication_without_network() (+6 more)

### Community 68 - "test_context_tasks.py"
Cohesion: 0.09
Nodes (8): repair_preimage_coverage(), task(), test_eval_role_and_invisible_localization_target_rejected(), test_patch_matrix_tokenization_preserves_target_whitespace_and_collator_alignment(), test_prepare_sweqa_instance_id_ignores_correct_answer(), test_repair_benchmark_requests_same_diff_format_for_pair_and_baseline(), test_repair_requires_visible_preimage_without_refilling_context(), test_tokenize_context_task_preserves_target_indentation_and_newlines()

### Community 69 - "curriculum.py"
Cohesion: 0.22
Nodes (7): build_anti_forgetting_curriculum(), build_v4_curriculum(), classify_v4_bucket(), encode_comprehension_prefix(), _encoder_token_count(), is_comprehension_example(), synthesize_comprehension_examples()

### Community 74 - "SwiGLUDualGateBridge"
Cohesion: 0.14
Nodes (4): NormalizedAlignment, SwiGLUDualGateBridge, test_swiglu_bridge_loads_legacy_v3_checkpoint_folding_post_norm_weight(), test_swiglu_bridge_non_redundant_single_post_gain()

### Community 76 - "test_construction_blocks.py"
Cohesion: 0.22
Nodes (3): apply_word_embedding_policy(), EmbeddingPolicyResult, TestWordEmbeddingPolicy

### Community 77 - "test_upload_recovery_receipts.py"
Cohesion: 0.07
Nodes (8): recover_remote_run(), _copy_atomic(), retry_windows_file_operation(), test_full_then_checkpoint_only_upload_refreshes_receipt_for_cold_resume(), download(), test_recover_remote_run_ignores_dot_temp_and_heartbeat_files(), test_recover_remote_run_tolerates_interrupted_recovery_and_rejects_local_only(), test_recover_remote_run_tolerates_sibling_pretrained_model_exports()

### Community 78 - "examples"
Cohesion: 0.13
Nodes (6): examples(), TestOfflineSFT, TinyLossModel, TestTrainingPolicy, test_cadence_uses_actual_updates_and_final_validation_is_not_duplicated(), test_training_resume_keeps_elapsed_from_step_five_through_ten()

### Community 79 - "test_effective_benchmark_protocol.py"
Cohesion: 0.16
Nodes (9): _paired_budget_for(), effective_generation_budget(), test_effective_allowance(), test_effective_spec_binds_gold_caps_and_runtime_spec(), test_invalid_allowance_fails_explicitly(), test_prepare_sampled_benchmark_collection_invalidates_stale_cache(), test_strict_primary_and_resilient_diagnostic_share_prediction(), test_suite_caps_and_ten_model_allowances() (+1 more)

### Community 80 - "test_v4_architecture.py"
Cohesion: 0.19
Nodes (10): _all_grads_finite(), run_matrix_stage(), fixture_data(), fixture_model(), test_all_ten_real_stage_loaders_consume_identical_windows(), test_interrupted_optimizer_boundary_resume_matches_uninterrupted(), test_length_grouped_microbatch_packing_preserves_gradients_and_backoff(), test_partial_backward_oom_replays_entire_window_without_double_gradient() (+2 more)

### Community 82 - "memory_probe.py"
Cohesion: 0.24
Nodes (6): configure_probe_training(), gpu_memory(), optimizer_bytes(), profile_training_group(), tensor_bytes(), TestMemoryProbe

### Community 83 - "greedy_decode"
Cohesion: 0.10
Nodes (11): batched_greedy_decode(), infer_benchmark_weight_tier(), resolve_optimal_eval_batch_size(), greedy_decode(), GreedyGeneration, InferenceCache, test_full_cross_cached_attention_sdpa_guard_fallback_and_non_left_padded_step_valid(), _run_cached() (+3 more)

### Community 84 - "scorer_fingerprint"
Cohesion: 0.13
Nodes (13): _extract_match_letter(), fallback_letter_regex(), build_effective_benchmark_spec(), _fingerprint(), gsm8k_report_metrics(), mcq_report_metrics(), _positive_integer(), repair_report_metrics() (+5 more)

### Community 85 - "dynamic_layer_checkpointing"
Cohesion: 0.13
Nodes (6): _resolve_gate_init_tanh(), dynamic_layer_checkpointing(), _ordered_checkpoint_layer_indices(), resolve_uncheckpointed_layer_token_budget(), TestGemma4EdgeTopology, test_dynamic_token_budget_layer_checkpointing_priority_parity_and_restore()

### Community 89 - "test_editing_manifest.py"
Cohesion: 0.26
Nodes (8): editing_manifest(), repository_row(), test_conflicting_repository_hashes_are_rejected(), test_generated_preparation_consumes_frozen_raw_repository_pool(), test_legacy_paired_manifest_remains_byte_identical(), test_raw_and_normalized_repository_manifests_are_identical(), test_raw_repository_manifest_derives_hashes_without_mutation(), test_repository_eval_is_rejected()

### Community 91 - "copy"
Cohesion: 0.19
Nodes (6): remote_reset_plan(), reset_state(), checked_prefix(), RemoteHeartbeat, retry_delay(), test_make_experiment_spec_and_hub_prefix_for_all_ten_models()

### Community 92 - "build_repo_niah_case"
Cohesion: 0.16
Nodes (9): build_repo_niah_case(), _count_niah_tokens(), _encoded_context_tokens(), generate_repo_niah_haystack(), make_distractor_python_chunk(), _prompt_ids_impl(), _render_niah_prompt_tokens(), test_reponiah_32k_zero_overflow_for_bifocalgemma_and_qwen25() (+1 more)

### Community 96 - "split_disjoint_context"
Cohesion: 0.23
Nodes (10): _anchor_index_for_repair(), _extract_numbered_entries(), format_numbered_code(), _is_numbered_block(), _render_entries(), _split_crosscodelong_context(), split_disjoint_context(), _number_lines() (+2 more)

### Community 97 - "checkpoint_transfer.py"
Cohesion: 0.14
Nodes (6): build_native_model(), load_local_native_model(), load_sft_adapters_for_inference(), transfer_text_checkpoint(), TestCheckpointTransfer, test_local_loader_preflights_and_preserves_shared_words()

### Community 101 - "flex_attention.py"
Cohesion: 0.10
Nodes (13): _ensure_dynamo_limits(), flex_kernel_options(), _get_block_mask(), _make_bi_full_mask_mod(), _make_bi_slide_mask_mod(), _make_causal_full_mask_mod(), _make_causal_slide_mask_mod(), _make_cross_mask_mod() (+5 more)

### Community 102 - "time"
Cohesion: 0.17
Nodes (4): test_external_activity_reader_does_not_need_running_kernel(), inspect(), main(), main()

### Community 103 - "test_cross_attention.py"
Cohesion: 0.10
Nodes (18): fused_attention(), attention_tile(), _kv_slice_bounds(), mask_tile(), sdpa_attention(), tiled_attention(), _TiledAttention, test_flex_attention_sm120_options_cross_and_dynamic_shapes_zero_recompiles_on_cuda() (+10 more)

### Community 104 - "notebook_launcher.py"
Cohesion: 0.38
Nodes (6): test_matrix_launcher_preserves_older_molab_host_marimo_without_restart(), test_notebook_launcher_handles_bifocalgemma_workspace_name_and_tools_provenance(), _expected_bifocalgemma_path(), _normalized_bytes(), prepare_runtime(), _validate_loaded_modules()

### Community 105 - "audit_context_release.py"
Cohesion: 0.36
Nodes (5): audit_pool(), audit_views(), main(), main(), source_notices()

### Community 107 - "._prepare_dataloaders"
Cohesion: 0.13
Nodes (3): collate_fast_batch(), JSONLRepairDataset, SyntheticRepairDataset

### Community 109 - "WigglyDashboard"
Cohesion: 0.29
Nodes (6): WigglyDashboard, model_opens(), test_dashboard_created_before_context_registers_all_displayed_models(), test_layout_and_wrappers_remain_stable_after_gc_and_updates(), test_pre_layout_events_are_preserved_in_durable_monitor_and_first_display(), widget_runtime()

### Community 110 - "checkpoint.py"
Cohesion: 0.14
Nodes (12): load_matrix_adapters_for_inference(), _milestone_checkpoint_names(), prune_matrix_checkpoints(), restore_matrix_checkpoint(), restore_optimizer_state_by_name(), save_matrix_checkpoint(), synchronize_matrix(), snapshot() (+4 more)

### Community 113 - "telemetry.py"
Cohesion: 0.15
Nodes (6): format_duration(), loss_chart(), render_dashboard(), TrainingDashboard, test_monitor_escapes_errors_updates_validation_and_exports_html(), test_telemetry_history_appends_all_active_stages()

### Community 114 - "eval_external_baselines.py"
Cohesion: 0.32
Nodes (4): test_eval_external_baselines_cli_dry_run(), _flatten_csv_args(), main(), parse_args()

### Community 115 - "test_molab_remediation.py"
Cohesion: 0.09
Nodes (14): source_fingerprints(), WithoutDocstrings, test_clean_notebooks_have_no_embedded_b85_and_valid_runtime_archive(), test_clean_recipe_version_and_constants(), test_fast_notebook_is_clean_without_embedded_b85(), test_matrix_notebooks_strict_line_count_and_ast(), format_code(), main() (+6 more)

### Community 116 - "make_experiment_spec"
Cohesion: 0.12
Nodes (20): make_experiment_spec(), _resolve_eot_token_id(), tokenize_context_task(), _line_numbers(), _RecordingTokenizer, _SimpleTokenizer, test_encoder_retrieval_augmentation_is_deterministic_zero_leak_and_falls_back_cleanly(), test_eval_decoder_overflow_backoff_keeps_prefix_within_tight_budget() (+12 more)

### Community 118 - "test_context_benchmark_mcq_budget_floor_execution"
Cohesion: 0.18
Nodes (3): FixtureGenerationModel, FixtureTokenizer, test_context_benchmark_mcq_budget_floor_execution()

### Community 120 - "patch_matrix_tokenization"
Cohesion: 0.25
Nodes (4): format_query_injected_context(), patch_matrix_tokenization(), safe_load_verified_tokenizer(), safe_tokenize_context_task()

### Community 122 - "_gpu_utilization_snapshot"
Cohesion: 0.33
Nodes (3): format_stage_display(), _gpu_utilization_snapshot(), test_dashboard_stage_display_formatting()

### Community 137 - "ExperimentSpec"
Cohesion: 0.12
Nodes (11): BackboneProfile, CheckpointRef, ExperimentSpec, get_v2_experiment(), _pair(), _ref(), validate_experiment_matrix(), _initialization_plan() (+3 more)

### Community 172 - "run_length_grid"
Cohesion: 0.40
Nodes (4): run_length_grid(), test_length_grid_matches_baseline_budget_and_stops_after_failure(), probe(), test_notebook_sweep_persists_results_per_case()

### Community 180 - "cross_attention.py"
Cohesion: 0.11
Nodes (9): Bf16FullLinear, _compute_per_row_cross_query(), FullCrossTiledAttention, _norm_weight_dtype(), _owns_cross_kv(), precompute_decoder_cross_kv(), _project_cross_kv(), test_compute_per_row_cross_query_has_no_host_sync_calls() (+1 more)

### Community 197 - "test_molab_matrix_notebooks.py"
Cohesion: 0.05
Nodes (22): ModelOutput, NativeTinyModel, unified_recipe(), test_cached_uncached_and_batched_greedy_decode_equivalence(), test_configure_full_rank_cross_attention_v3_specs(), test_configure_matrix_stage_parameter_freezing_paired_and_baseline(), test_embedded_bundle_can_be_extracted_and_contains_matrix_support(), test_fast_training_config_and_pipeline_baseline_single_stage() (+14 more)

## Knowledge Gaps
- **1 isolated node(s):** `bifocalgemma`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 1032 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **85 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `stable_fingerprint()` connect `pathlib` to `curation.py`, `preflight.py`, `json`, `prepare_context_data.py`, `audit_context_release.py`, `run_batched_context_benchmark`, `repository_corpus.py`, `decoder_prompt`, `run_matrix_benchmark`, `repository.py`, `json`, `_reusable_training_report`, `matrix.py`, `test_data_remediation.py`, `test_recovered_completed_training_and_benchmark_resume_skip_completed_work`, `test_editing_manifest.py`, `test_v4_optimizer_schedule.py`, `hashlib`?**
  _High betweenness centrality (0.032) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `stable_fingerprint()` (e.g. with `test_generated_preparation_consumes_frozen_raw_repository_pool()` and `test_legacy_paired_manifest_remains_byte_identical()`) actually correct?**
  _`stable_fingerprint()` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bifocalgemma` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `preflight.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11330049261083744 - nodes in this community are weakly interconnected._
- **Why does `atomic_json()` connect `build_and_publish_v4_dataset.py` to `preflight.py`, `subprocess`, `pathlib`, `schedule.py`, `modeling_bifocalgemma.py`, `run_external_benchmark`, `prepare_context_data.py`, `run_batched_context_benchmark`, `decoder_prompt`, `run_matrix_benchmark`, `json`, `_reusable_training_report`, `benchmark_upload.py`, `matrix.py`, `test_upload_recovery_receipts.py`, `copy`, `time`, `test_cross_attention.py`, `audit_context_release.py`, `checkpoint.py`, `eval_external_baselines.py`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Should `subprocess` be split into smaller, more focused modules?**
  _Cohesion score 0.1471861471861472 - nodes in this community are weakly interconnected._
- **Why does `BifocalGemmaForCausalLM` connect `BifocalGemmaForCausalLM` to `.generate`, `configuration_bifocalgemma.py`, `._prepare_dataloaders`, `greedy_decode`, `cross_attention.py`, `dynamic_layer_checkpointing`, `test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback`, `modeling_bifocalgemma.py`?**
  _High betweenness centrality (0.018) - this node is a cross-community bridge._