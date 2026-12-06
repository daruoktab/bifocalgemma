# Graph Report - bifocalgemma  (2026-12-06)

## Corpus Check
- 239 files · ~364,931 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 2, .jsonl 2, .toml 2)

## Summary
- 2703 nodes · 7443 edges · 184 communities (91 shown, 93 thin omitted)
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 919 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `12d38220`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- preflight.py
- wiggly_dashboard.py
- subprocess
- pathlib
- test_repository_study.py
- RepairExample
- TokenizedRepairExample
- test_notebook_dependencies.py
- test_memory_efficient_training.py
- FeatureNotReadyError
- load_verified_tokenizer
- policy.py
- schedule.py
- context_tasks.py
- test_evaluation.py
- configure_policy_model
- test_v4_eval_parity.py
- gsm8k.py
- test_data_remediation.py
- test_v4_data_disjoint.py
- test_recovered_completed_training_and_benchmark_resume_skip_completed_work
- test_v4_checkpoint_and_patches.py
- build_native_tiny_model
- pytest
- patches.py
- FastTrainingPipeline
- memory_efficient.py
- copy
- curation.py
- test_training_telemetry.py
- run_external_benchmark
- json
- prepare_context_data.py
- collections
- BifocalGemmaConfig
- test_dashboard_dependency_state.py
- BifocalGemmaForCausalLM
- run_batched_context_benchmark
- repository_corpus.py
- decoder_prompt
- stable_fingerprint
- remediation.py
- test_eval_remediation.py
- dynamic_sliding_bifocal_split
- tiled_attention
- repository_study.py
- benchmark_upload.py
- matrix.py
- test_v4_checkpoint_and_patches.py
- TestBifocalGemmaArchitecture
- configure_matrix_stage
- test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback
- objectives.py
- re
- test_pretrained_hf_model.py
- test_benchmark_prompt_budget.py
- test_gsm8k.py
- build_and_publish_v4_dataset.py
- evaluation/context.py
- test_matrix_runtime_loader.py
- test_context_tasks.py
- test_v4_optimizer_schedule.py
- NativeMergedAttention
- TestTokenRoleAndDataIdentity
- test_construction_blocks.py
- test_upload_recovery_receipts.py
- examples
- generate_full_matrix_notebooks.py
- test_v4_architecture.py
- memory_probe.py
- batched_greedy_decode
- protocol.py
- configure_full_rank_cross_attention
- sys
- _all_grads_finite
- bifocalgemma
- optimizers.py
- bifocalgemma/__init__.py
- strict_letter
- checkpoint_transfer.py
- flex_attention.py
- io
- test_cross_attention.py
- notebook_launcher.py
- patch_cross_entropy
- ._prepare_dataloaders
- JSONLRepairDataset
- WigglyDashboard
- stages.py
- telemetry.py
- test_molab_remediation.py
- make_experiment_spec
- test_context_benchmark_mcq_budget_floor_execution
- PackedTokenizedDataset
- Seq2SeqBatch
- .from_pretrained_backbones
- .update_widgets
- .__init__
- RecordingStream
- InferenceCache
- test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention
- ExperimentSpec
- _ProportionalTokenizer
- types
- run_length_grid
- test_matrix_entrypoint_local_pool_completed_resume_exports_trained_weights
- objectives.py
- test_benchmark_vram_upgrades_chunked_encode_macro_sort_and_tier_budgets
- _DynamicBlock
- test_export_matrix_pretrained_model_with_subfolder_and_tokenizer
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
- `test_gsm8k_no_space_hash_fix_and_resilient_accuracy_surfacing()` --calls--> `score_context_case()`  [INFERRED]
  tests/test_v4_eval_parity.py → src/bifocalgemma/evaluation/context.py
- `fake_batched_decode()` --calls--> `GreedyGeneration`  [INFERRED]
  tests/test_v4_eval_parity.py → src/bifocalgemma/inference/generation.py
- `decode()` --calls--> `GreedyGeneration`  [INFERRED]
  tests/test_effective_benchmark_protocol.py → src/bifocalgemma/inference/generation.py
- `download()` --calls--> `NativeTinyModel`  [INFERRED]
  tests/test_matrix_schedule_runtime.py → src/bifocalgemma/modeling_bifocalgemma.py
- `test_bifocalgemma_config_initialization_and_serialization()` --calls--> `BifocalGemmaConfig`  [INFERRED]
  tests/test_pretrained_hf_model.py → src/bifocalgemma/configuration_bifocalgemma.py

## Import Cycles
- 2-file cycle: `src/bifocalgemma/evaluation/context.py -> src/bifocalgemma/evaluation/protocol.py -> src/bifocalgemma/evaluation/context.py`

## Communities (184 total, 93 thin omitted)

### Community 0 - "preflight.py"
Cohesion: 0.20
Nodes (9): current_capacity(), execution_settings(), _gpu_context(), maximum_probe(), _measure_phase(), seal_report(), select_execution(), save() (+1 more)

### Community 3 - "pathlib"
Cohesion: 0.05
Nodes (9): ensure_assets_on_disk(), load_asset_json(), BackboneProfile, ProbeLoRALinear, test_checkpoint_save_and_resume_lora_scaling(), test_optimizer_momentum_preserved_stage1_to_stage2(), test_stage1_and_stage2_lora_configuration(), TestTokenizerVerification (+1 more)

### Community 5 - "test_repository_study.py"
Cohesion: 0.10
Nodes (17): canonical_snapshot_hash(), NativeTaskResult, score_python_patch(), summarize_native_results(), CharacterTokenizer, diff(), ExecutingScoringOptions, fixture() (+9 more)

### Community 6 - "RepairExample"
Cohesion: 0.22
Nodes (7): _git_apply(), normalize_swesmith_record(), NormalizedSWESmithRecord, snapshot_hash(), SWESmithRecord, fixture_records(), TestSWESmithContract

### Community 7 - "TokenizedRepairExample"
Cohesion: 0.09
Nodes (15): TokenizedRepairExample, RepairCollator, __getattr__(), validate_curated_pool_limits(), run_training_memory_preflight(), fit_curated_sft(), synthetic_stress_target(), TestDataAndLoss (+7 more)

### Community 8 - "test_notebook_dependencies.py"
Cohesion: 0.11
Nodes (14): simulated_environment(), test_conda_base_is_rejected_before_any_install(), test_cpu_wheel_invalidates_matching_receipt(), test_failed_install_cannot_write_success_receipt(), test_force_reinstall_targets_kernel_and_receipt_skips_next_install(), test_inherited_or_wrong_cuda_torchvision_invalidates_receipt(), test_native_import_diagnostic_preserves_original_dependency_failure(), test_native_import_loads_direct_modules_and_expected_symbols() (+6 more)

### Community 10 - "test_memory_efficient_training.py"
Cohesion: 0.24
Nodes (12): bounded_threads(), examples(), make_model(), test_bf16_many_query_tiles_do_not_accumulate_bf16_kv_rounding(), test_chunked_head_softcap_and_ignored_labels_preserve_loss_and_gradients(), test_failure_records_stage_lengths_ids_and_no_completion(), test_full_stack_loss_logits_and_adapter_gradients_match_eager(), test_mixed_precision_backbone_fp32_adapters_match_native() (+4 more)

### Community 11 - "FeatureNotReadyError"
Cohesion: 0.06
Nodes (24): DeveloperAgent, EvaluationReport, RepairExample, RepairPrediction, CommitPackFTAdapter, DatasetAdapter, EditPackFTAdapter, SWEGymAdapter (+16 more)

### Community 13 - "load_verified_tokenizer"
Cohesion: 0.10
Nodes (18): CheckpointRef, curated_pool_digest(), editing_record(), git_text_lines(), load_curated_pool(), prepare_editing_records(), repository_editing_record(), split_editing_records() (+10 more)

### Community 14 - "policy.py"
Cohesion: 0.19
Nodes (6): _build_group_schedule(), build_training_groups(), Float32Alignment, training_policy_table(), validate_training_policy(), classify_bifocalgemma_parameter()

### Community 15 - "schedule.py"
Cohesion: 0.09
Nodes (28): _schedule_signature_matches(), _apportion_strata_counts(), build_shared_schedule(), canonical_schedule_records(), _digest(), _integer(), _json(), _length_bin() (+20 more)

### Community 16 - "context_tasks.py"
Cohesion: 0.12
Nodes (23): _anchor_index_for_repair(), DisjointContextSplit, _DynamicSection, _extract_dynamic_sections(), _extract_numbered_entries(), _extract_retrieval_candidates(), format_numbered_code(), _is_blocked_retrieval_text() (+15 more)

### Community 17 - "test_evaluation.py"
Cohesion: 0.14
Nodes (7): BaselineScores, _format_score(), print_comparison_table(), print_repair_comparison_table(), print_repair_experiment_table(), print_v4_parity_comparison_table(), TestEvaluationReporting

### Community 18 - "configure_policy_model"
Cohesion: 0.13
Nodes (15): ModelOutput, NativeTinyModel, configure_memory_efficient_training(), configure_policy_model(), unified_recipe(), v4_group_defaults(), test_cached_uncached_and_batched_greedy_decode_equivalence(), test_configure_full_rank_cross_attention_v3_specs() (+7 more)

### Community 19 - "test_v4_eval_parity.py"
Cohesion: 0.10
Nodes (6): MockCausalLM, MockQwenTokenizer, test_eval_external_baselines_cli_dry_run(), test_external_runner_qwen_bos_none_and_eos_handling(), test_gsm8k_no_space_hash_fix_and_resilient_accuracy_surfacing(), test_humanevalfix_full_function_pass_at_1_and_recount_diagnostic()

### Community 20 - "gsm8k.py"
Cohesion: 0.17
Nodes (13): digest(), fetch_gsm8k_sources(), fingerprint(), generate_gsm8k(), generate_run(), gsm8k_prompt_ids(), load_gsm8k(), main() (+5 more)

### Community 22 - "test_data_remediation.py"
Cohesion: 0.20
Nodes (15): merge_lineage(), preference(), remediate_records(), record(), test_ast_valid_but_bytecode_invalid_or_warning_target_is_quarantined(), test_canonical_git_patch_batch_including_missing_final_newline(), test_conflicting_event_variants_are_all_quarantined(), test_doc_only_and_warning_targets_are_removed() (+7 more)

### Community 23 - "test_v4_data_disjoint.py"
Cohesion: 0.14
Nodes (11): _CharTokenizer, _load_prepare_module(), _numbered_line_numbers(), test_compound_spdx_license_and_crosscodelong_no_duplicate_missing_code(), test_disjoint_split_completion_zero_overlap_and_three_way_parity(), test_disjoint_split_crosscodelong_repair_and_qa_layouts(), test_mixed_pool_v4_admits_foundation_before_patch_and_quarantines_context_pool(), test_mixed_pool_v4_curriculum_grounded_and_curated_sft() (+3 more)

### Community 25 - "test_v4_checkpoint_and_patches.py"
Cohesion: 0.14
Nodes (3): test_fast_pipeline_resume_identity_mismatch_and_corrupt_checkpoint(), test_matrix_resume_accepts_token_identical_prompt_source_reformat(), test_patch_paths_ignores_hunk_body_dash_and_plus_prefixes()

### Community 26 - "build_native_tiny_model"
Cohesion: 0.14
Nodes (6): build_native_tiny_model(), comparison_recipes(), TestNativeIntegration, test_fp32_alignment_on_bf16_backbone(), test_optimized_native_resume_matches_full_and_rejects_different_recipe(), model()

### Community 27 - "pytest"
Cohesion: 0.06
Nodes (23): build_anti_forgetting_curriculum(), build_v4_curriculum(), classify_v4_bucket(), encode_comprehension_prefix(), _encoder_token_count(), is_comprehension_example(), synthesize_comprehension_examples(), generate_grounded_pool_tasks() (+15 more)

### Community 28 - "patches.py"
Cohesion: 0.12
Nodes (24): RepositoryFile, RepositorySnapshot, _add_missing_git_headers(), apply_patch_to_snapshot(), apply_patch_with_recount(), _apply_validated_patch(), _build_canonical_patch(), diagnose_patch_application() (+16 more)

### Community 30 - "memory_efficient.py"
Cohesion: 0.09
Nodes (11): _cuda_fused_sdpa_context(), _cuda_supports_sm120_flex(), dynamic_layer_checkpointing(), _fused_sdpa_backends(), _get_flash_attn_func(), joint_visibility_tile(), _ordered_checkpoint_layer_indices(), resolve_uncheckpointed_layer_token_budget() (+3 more)

### Community 31 - "copy"
Cohesion: 0.12
Nodes (11): remote_reset_plan(), reset_local_benchmarks(), reset_state(), encoder_diagnostics(), stratified_subset(), evaluate_sft_loss(), validation_batches(), _validation_item_length() (+3 more)

### Community 32 - "curation.py"
Cohesion: 0.10
Nodes (25): code_shingles(), code_signature(), code_tokens(), CodeOverlapIndex, CodeOverlapMatch, curate_paired_sources(), nextcoder_row(), count_syntax_warnings() (+17 more)

### Community 34 - "run_external_benchmark"
Cohesion: 0.11
Nodes (17): format_crosscodelong_summary(), score_repo_niah_case(), _build_reponiah_cohort(), _collect_int_ids(), extract_generated_tokens(), format_external_prompt(), generate_external_batch(), _load_benchmark_cohort() (+9 more)

### Community 35 - "json"
Cohesion: 0.05
Nodes (43): normalize_context_task(), archive_files(), audit_split_disjointness(), build_release(), digest(), fetch_collection(), main(), publish_release() (+35 more)

### Community 37 - "prepare_context_data.py"
Cohesion: 0.09
Nodes (23): ArchiveSnapshotStore, test_failed_download_removes_partial_bytes(), adapt_v4_row(), _all_code_fragment_signatures(), build_gsm8k_fingerprints(), code_fragment_signatures(), _collect_benchmark_quarantine_assets(), completion_from_snapshot() (+15 more)

### Community 38 - "collections"
Cohesion: 0.16
Nodes (3): distribution(), main(), profile()

### Community 39 - "BifocalGemmaConfig"
Cohesion: 0.09
Nodes (12): BifocalGemmaConfig, _check_transformers_version(), native_config(), FullCrossTiledAttention, test_bfloat16_forward_backward_gradient_flow_and_optimizer_step(), test_bridge_init_preserved_across_post_init(), test_generate_multi_eos_per_row_stopping_and_cache_parity(), test_generate_right_padded_matches_left_padded() (+4 more)

### Community 40 - "test_dashboard_dependency_state.py"
Cohesion: 0.18
Nodes (15): test_changed_ui_constraint_profile_cannot_bypass_pending_restart(), test_changed_ui_install_becomes_ready_after_restart_without_reinstall(), test_explicit_reinstall_of_loaded_ui_requires_restart_even_at_same_version(), test_inherited_ui_with_different_or_unknown_version_requires_diagnostic_restart(), test_inherited_ui_without_local_metadata_can_install_the_same_loaded_version(), test_install_with_preloaded_pinned_ui_module_requires_restart(), test_matching_loaded_and_installed_ui_version_remains_ready(), test_matrix_launcher_preserves_reported_molab_host_widget_versions() (+7 more)

### Community 41 - "BifocalGemmaForCausalLM"
Cohesion: 0.14
Nodes (10): BifocalGemmaForCausalLM, test_cached_logits_decoder_only_not_polluted_by_cross_attention(), test_from_pretrained_device_map_and_missing_bridge_validation(), test_from_pretrained_raises_file_not_found_when_weights_missing(), test_pretrained_model_subfolder_support_and_repo_creation(), test_bifocalgemma_bin_serialization_and_dtype(), test_bifocalgemma_merge_and_unload(), test_bifocalgemma_save_and_from_pretrained_roundtrip() (+2 more)

### Community 42 - "run_batched_context_benchmark"
Cohesion: 0.16
Nodes (12): decode_text(), prepare_sampled_benchmark_collection(), run_batched_context_benchmark(), activity(), run_context_benchmark(), activity(), repair_report_metrics(), fit_offline_sft() (+4 more)

### Community 43 - "repository_corpus.py"
Cohesion: 0.11
Nodes (14): build_repository_corpus(), context_license_evidence(), patch_license_evidence(), prepare_repository_corpus(), read_text_archive(), RepositoryPreparationLedger, archive(), test_archive_commit_budget_and_static_license() (+6 more)

### Community 44 - "decoder_prompt"
Cohesion: 0.10
Nodes (17): reserved_output_token_budget(), _context_already_includes_instruction(), decoder_prompt(), _deduplicate_longcodeqa_headers(), encoder_context(), _has_disjoint_structured_context(), _normalize_fim_cursor_marker(), _parse_file_sections() (+9 more)

### Community 45 - "stable_fingerprint"
Cohesion: 0.18
Nodes (15): fetch_public(), matched_eval_cohort(), prepare_crosscodelong(), prepare_longcodeqa(), prepare_sweqa(), write_context_eval(), stable_fingerprint(), build_packed_cache() (+7 more)

### Community 47 - "remediation.py"
Cohesion: 0.08
Nodes (28): export_pool(), file_digest(), read_arrow_rows(), split_connected_records(), token_profile(), audit_repository_sources(), build_benchmark_index(), build_full_pool() (+20 more)

### Community 48 - "test_eval_remediation.py"
Cohesion: 0.16
Nodes (7): _CharTokenizer, _DummyEvalModel, test_effective_spec_includes_overflow_fallback_policy(), test_external_runner_resume_and_signature_guard(), test_number_lines_false_preserves_genuine_digit_colon_source_lines(), test_overflow_fallback_recomputes_budget_and_records_metadata(), _write_mcq_benchmark()

### Community 49 - "dynamic_sliding_bifocal_split"
Cohesion: 0.19
Nodes (11): _anti_shortcut_budget(), _apply_decoder_chat_template(), _count_context_tokens(), dynamic_sliding_bifocal_split(), _extract_query_terms(), _hash_unit(), _maybe_build_encoder_retrieval_row(), _strip_duplicate_longcodeqa_question() (+3 more)

### Community 50 - "tiled_attention"
Cohesion: 0.17
Nodes (8): sdpa_attention(), sdpa_cross_attention(), _sdpa_supported(), _should_use_sdpa_flex(), tiled_attention(), _try_flash_attn_sliding(), test_kv_sliced_tiled_and_sdpa_attention_exact_forward_backward_parity(), test_sdpa_attention_safe_fallback_on_float64_and_custom_float_mask()

### Community 51 - "repository_study.py"
Cohesion: 0.12
Nodes (26): normalized_code(), prepare_crosscode_tasks(), prepare_repoqa_tasks(), score_diagnostics(), git_environment(), GitSnapshotStore, prepare_repository_record(), prepare_repository_record_with_snapshot() (+18 more)

### Community 52 - "benchmark_upload.py"
Cohesion: 0.08
Nodes (19): BenchmarkUploadQueue, retry_delay(), limited(), test_durable_backoff_shared_across_models_and_final_retries_without_sleep(), fail(), test_external_activity_reader_does_not_need_running_kernel(), test_fatal_errors_not_hidden(), test_interval_throttles_periodic_upload_but_final_can_flush() (+11 more)

### Community 53 - "matrix.py"
Cohesion: 0.05
Nodes (35): benchmark_directory_name(), download_model(), target_fingerprint(), _backfill_final_stage(), _build_schedule_for_epochs(), _example_sequence_lengths(), _final_stage_info(), _latest_checkpoint_matches() (+27 more)

### Community 54 - "test_v4_checkpoint_and_patches.py"
Cohesion: 0.13
Nodes (3): test_publish_release_replace_current_deletes_audits(), test_v4_milestone_checkpoints_survive_pruning_and_hub_retention(), _write_ready_ckpt()

### Community 55 - "TestBifocalGemmaArchitecture"
Cohesion: 0.09
Nodes (3): NormalizedAlignment, SwiGLUDualGateBridge, TestBifocalGemmaArchitecture

### Community 56 - "configure_matrix_stage"
Cohesion: 0.18
Nodes (7): build_bifocalgemma_optimizer(), build_bifocalgemma_adamw(), build_partitioned_param_groups(), configure_matrix_stage(), _resolve_group_settings(), test_consolidated_optimizer_builder_parity_and_decoder_only_apples_to_apples(), test_per_group_grad_clipping_isolates_gate_scalars_and_gate_proj_from_bridge()

### Community 58 - "test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback"
Cohesion: 0.08
Nodes (17): critical_attention_beta(), test_compute_per_row_cross_query_on_cuda_stays_on_device(), test_compute_per_row_cross_query_vectorized_parity(), test_cross_scale_frozen_by_default_and_configurable(), test_cuda_fused_sdpa_head_dim_512_forward_backward_parity_and_no_math_fallback(), test_cuda_sm120_sdpa_routes_padded_and_sliding_to_shared_flex_attention(), test_cuda_unpadded_flash_attention_fast_paths_pass_none_mask(), test_decoupled_upper_full_attention_cross_kv_topology() (+9 more)

### Community 59 - "objectives.py"
Cohesion: 0.05
Nodes (30): _resolve_example_diff_flag(), backward_window(), chunked_differential_cross_entropy(), chunked_linear_cross_entropy(), compute(), compute_diff_token_weights(), _compute_row_weights(), compute_example_loss_weights() (+22 more)

### Community 60 - "re"
Cohesion: 0.14
Nodes (10): ContextWindow, render_window(), select_repository_context(), repair_preimage_coverage(), _terms(), path_license_evidence(), recognize_license(), resolved_license() (+2 more)

### Community 61 - "test_pretrained_hf_model.py"
Cohesion: 0.15
Nodes (8): export_matrix_pretrained_model(), FastTrainingConfig, test_bifocalgemma_config_initialization_and_serialization(), test_bifocalgemma_for_causal_lm_forward_loss_and_generation(), test_export_matrix_pretrained_model(), test_export_matrix_pretrained_model_baseline(), test_fast_pipeline_skips_training_when_already_completed(), test_fast_training_config_step_reconciliation()

### Community 62 - "test_benchmark_prompt_budget.py"
Cohesion: 0.20
Nodes (4): test_repair_record_type_has_same_prefix_as_explicit_repair_task(), test_shared_budget_uses_full_actual_prompt_without_architecture_specific_truncation(), generate(), TextTokenizer

### Community 63 - "test_gsm8k.py"
Cohesion: 0.16
Nodes (9): assets(), FakeTokenizer, fixture_rows(), test_bad_generation_budget_rejected_before_loading_weights(), test_cli_rejects_prediction_from_another_prompt_protocol(), test_release_extraction_and_fixed_denominator(), test_six_generation_paths_cache_assets_and_never_read_gold(), test_target_is_separate_and_shots_use_only_train() (+1 more)

### Community 64 - "build_and_publish_v4_dataset.py"
Cohesion: 0.15
Nodes (16): is_permissive_license(), build_and_verify_mixed_pool(), build_and_verify_release(), _build_v4_notices(), fetch_all_v4_sources(), _iter_jsonl(), _load_gemma4_tokenizers(), _log() (+8 more)

### Community 66 - "evaluation/context.py"
Cohesion: 0.09
Nodes (28): _build_paired_eval_header_and_row(), build_repo_niah_case(), completion_metrics(), _count_niah_tokens(), _encoded_context_tokens(), _extract_full_python_code(), generate_repo_niah_haystack(), greedy_decode() (+20 more)

### Community 67 - "test_matrix_runtime_loader.py"
Cohesion: 0.38
Nodes (11): archive_bytes(), loader(), no_network(), settings(), test_bad_download_never_activates_code(), test_corrupt_local_archive_uses_verified_cache(), test_local_preview_missing_archive_explains_publication_without_network(), test_release_check_rejects_local_preview() (+3 more)

### Community 68 - "test_context_tasks.py"
Cohesion: 0.11
Nodes (6): task(), test_eval_role_and_invisible_localization_target_rejected(), test_patch_matrix_tokenization_preserves_target_whitespace_and_collator_alignment(), test_prepare_sweqa_instance_id_ignores_correct_answer(), test_repair_benchmark_requests_same_diff_format_for_pair_and_baseline(), test_tokenize_context_task_preserves_target_indentation_and_newlines()

### Community 69 - "test_v4_optimizer_schedule.py"
Cohesion: 0.24
Nodes (9): update_policy_learning_rates(), _synthetic_cohort(), test_build_training_groups_supports_unified_v4_all_families_and_legacy(), test_matrix_stage_microbatch_invariance_under_heterogeneous_lengths(), test_matrix_stage_multi_epoch_and_zero_freeze_end_to_end(), test_six_group_partitioning_and_argon_116_invariants(), test_stage2_alignment_groups_never_inherit_decayed_stage1_lr_wsd_and_cosine(), test_zero_freeze_asymmetric_warmup_mode() (+1 more)

### Community 76 - "test_construction_blocks.py"
Cohesion: 0.22
Nodes (3): apply_word_embedding_policy(), EmbeddingPolicyResult, TestWordEmbeddingPolicy

### Community 77 - "test_upload_recovery_receipts.py"
Cohesion: 0.06
Nodes (13): editing_manifest(), repository_row(), test_conflicting_repository_hashes_are_rejected(), test_generated_preparation_consumes_frozen_raw_repository_pool(), test_legacy_paired_manifest_remains_byte_identical(), test_raw_and_normalized_repository_manifests_are_identical(), test_raw_repository_manifest_derives_hashes_without_mutation(), test_repository_eval_is_rejected() (+5 more)

### Community 78 - "examples"
Cohesion: 0.15
Nodes (10): cpu_tree(), file_digest(), restore_sft_checkpoint(), save_sft_checkpoint(), default_training_profiles(), optimizer_group_manifest(), fit_repository_sft(), examples() (+2 more)

### Community 79 - "generate_full_matrix_notebooks.py"
Cohesion: 0.20
Nodes (8): test_invalid_generation_modes_cannot_publish(), test_publication_only_adds_verified_immutable_runtime(), download(), test_embedded_bundle_can_be_extracted_and_contains_matrix_support(), format_code(), main(), matrix_bundle(), render_notebook()

### Community 80 - "test_v4_architecture.py"
Cohesion: 0.25
Nodes (8): fixture_data(), fixture_model(), test_all_ten_real_stage_loaders_consume_identical_windows(), test_interrupted_optimizer_boundary_resume_matches_uninterrupted(), test_length_grouped_microbatch_packing_preserves_gradients_and_backoff(), test_partial_backward_oom_replays_entire_window_without_double_gradient(), test_stage1_to_stage2_continuous_warmup_offset_and_per_group_grad_norms(), test_trained_adapters_export_reload_logit_parity()

### Community 82 - "memory_probe.py"
Cohesion: 0.27
Nodes (6): configure_probe_training(), gpu_memory(), optimizer_bytes(), profile_training_group(), tensor_bytes(), TestMemoryProbe

### Community 83 - "batched_greedy_decode"
Cohesion: 0.29
Nodes (4): batched_greedy_decode(), infer_benchmark_weight_tier(), resolve_optimal_eval_batch_size(), test_v4_config_constants_and_external_registry()

### Community 84 - "protocol.py"
Cohesion: 0.09
Nodes (21): _paired_budget_for(), _clean_extracted_number(), extract_gsm8k_answer(), extract_release_answer(), extract_resilient_answer(), build_effective_benchmark_spec(), effective_generation_budget(), _fingerprint() (+13 more)

### Community 91 - "optimizers.py"
Cohesion: 0.24
Nodes (5): build_policy_optimizer(), GrokOrScaleLoRA, orthogonal_direction(), validate_optimizer_config(), test_shared_numbers_and_orthogonal_zero_factor_bootstrap()

### Community 96 - "strict_letter"
Cohesion: 0.20
Nodes (6): _extract_match_letter(), extract_mcq_letter(), fallback_letter_regex(), strict_letter(), test_short_answer_scoring_rejects_unrequested_prose(), test_resilient_mcq_uses_terminal_final_answer_after_questioned_candidate()

### Community 97 - "checkpoint_transfer.py"
Cohesion: 0.17
Nodes (6): build_native_model(), load_local_native_model(), load_sft_adapters_for_inference(), transfer_text_checkpoint(), TestCheckpointTransfer, test_local_loader_preflights_and_preserves_shared_words()

### Community 101 - "flex_attention.py"
Cohesion: 0.11
Nodes (14): _ensure_dynamo_limits(), flex_kernel_options(), fused_attention(), _get_block_mask(), _make_bi_full_mask_mod(), _make_bi_slide_mask_mod(), _make_causal_full_mask_mod(), _make_causal_slide_mask_mod() (+6 more)

### Community 102 - "io"
Cohesion: 0.31
Nodes (4): main(), render(), source_bundle(), source_bundle_bytes()

### Community 103 - "test_cross_attention.py"
Cohesion: 0.11
Nodes (13): attention_tile(), build_joint_visibility(), _kv_slice_bounds(), mask_tile(), _TiledAttention, test_flex_attention_sm120_options_cross_and_dynamic_shapes_zero_recompiles_on_cuda(), test_flex_backward_head256_sequence_above_small_sequence_branch(), attention() (+5 more)

### Community 104 - "notebook_launcher.py"
Cohesion: 0.38
Nodes (6): test_matrix_launcher_preserves_older_molab_host_marimo_without_restart(), test_notebook_launcher_handles_bifocalgemma_workspace_name_and_tools_provenance(), _expected_bifocalgemma_path(), _normalized_bytes(), prepare_runtime(), _validate_loaded_modules()

### Community 105 - "patch_cross_entropy"
Cohesion: 0.12
Nodes (5): __getattr__(), patch_cross_entropy(), TestOfflineSFT, TinyLossModel, test_training_resume_keeps_elapsed_from_step_five_through_ten()

### Community 109 - "WigglyDashboard"
Cohesion: 0.35
Nodes (6): WigglyDashboard, model_opens(), test_dashboard_created_before_context_registers_all_displayed_models(), test_layout_and_wrappers_remain_stable_after_gc_and_updates(), test_pre_layout_events_are_preserved_in_durable_monitor_and_first_display(), widget_runtime()

### Community 110 - "stages.py"
Cohesion: 0.06
Nodes (23): is_transient_lfs_pointer_error(), load_matrix_adapters_for_inference(), _milestone_checkpoint_names(), prune_matrix_checkpoints(), restore_matrix_checkpoint(), restore_optimizer_state_by_name(), save_matrix_checkpoint(), synchronize_matrix() (+15 more)

### Community 113 - "telemetry.py"
Cohesion: 0.11
Nodes (9): format_duration(), _gpu_utilization_snapshot(), loss_chart(), render_dashboard(), resource_snapshot(), TrainingDashboard, test_monitor_escapes_errors_updates_validation_and_exports_html(), test_telemetry_history_appends_all_active_stages() (+1 more)

### Community 115 - "test_molab_remediation.py"
Cohesion: 0.10
Nodes (7): test_clean_notebooks_have_no_embedded_b85_and_valid_runtime_archive(), test_clean_recipe_version_and_constants(), test_fast_notebook_is_clean_without_embedded_b85(), test_matrix_notebooks_strict_line_count_and_ast(), test_matrix_quarantine_corrupt_checkpoint_wipes_and_continues(), test_matrix_quarantine_legacy_checkpoint_vs_clean_resume(), test_mcq_budget_floor_in_v3_benchmark_logic()

### Community 116 - "make_experiment_spec"
Cohesion: 0.12
Nodes (19): make_experiment_spec(), tokenize_context_task(), _line_numbers(), _RecordingTokenizer, _SimpleTokenizer, test_encoder_retrieval_augmentation_is_deterministic_zero_leak_and_falls_back_cleanly(), test_eval_decoder_overflow_backoff_keeps_prefix_within_tight_budget(), test_grounded_line_lookup_stays_in_encoder_and_reconstruction_targets_exact_line() (+11 more)

### Community 118 - "test_context_benchmark_mcq_budget_floor_execution"
Cohesion: 0.18
Nodes (3): FixtureGenerationModel, FixtureTokenizer, test_context_benchmark_mcq_budget_floor_execution()

### Community 120 - "Seq2SeqBatch"
Cohesion: 0.25
Nodes (3): Seq2SeqBatch, test_forward_prompt_masked_labels_shift_and_noncontiguous_forward_loss(), test_fast_pipeline_batch_edge_cases()

### Community 121 - ".from_pretrained_backbones"
Cohesion: 0.25
Nodes (3): _resolve_backbone_weights(), test_from_pretrained_backbones_baseline(), test_from_pretrained_backbones_loading()

### Community 122 - ".update_widgets"
Cohesion: 0.22
Nodes (3): format_stage_display(), phase_category(), test_dashboard_stage_display_formatting()

### Community 124 - "RecordingStream"
Cohesion: 0.25
Nodes (4): _SilentStream, test_widgets_update_in_place_and_restore_history_without_duplicate_points(), _widget_runtime(), RecordingStream

### Community 130 - "InferenceCache"
Cohesion: 0.29
Nodes (4): InferenceCache, test_decoupled_full_attn_cross_kv_tiled_vs_cached_parity_and_independence(), test_full_cross_cached_attention_sdpa_guard_fallback_and_non_left_padded_step_valid(), _run_cached()

### Community 134 - "test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention"
Cohesion: 0.29
Nodes (3): test_synchronize_matrix_retains_stage1_milestone_and_retries_412_contention(), create_commit(), make_412()

### Community 137 - "ExperimentSpec"
Cohesion: 0.15
Nodes (10): ExperimentSpec, get_experiment(), get_v2_experiment(), _pair(), _ref(), validate_experiment_matrix(), _initialization_plan(), main() (+2 more)

### Community 172 - "run_length_grid"
Cohesion: 0.40
Nodes (4): run_length_grid(), test_length_grid_matches_baseline_budget_and_stops_after_failure(), probe(), test_notebook_sweep_persists_results_per_case()

### Community 173 - "test_matrix_entrypoint_local_pool_completed_resume_exports_trained_weights"
Cohesion: 0.33
Nodes (3): test_matrix_entrypoint_local_pool_completed_resume_exports_trained_weights(), download(), local_export()

### Community 174 - "objectives.py"
Cohesion: 0.08
Nodes (9): configure_full_rank_cross_attention(), FullCrossCachedAttention, _resolve_gate_init_tanh(), cached_logits(), CachedAttention, is_cross_bridge_parameter(), is_zero_weight_decay_bridge_parameter(), clamped_triton_kernel_options() (+1 more)

### Community 180 - "cross_attention.py"
Cohesion: 0.12
Nodes (8): Bf16FullLinear, _compute_per_row_cross_query(), _norm_weight_dtype(), _owns_cross_kv(), precompute_decoder_cross_kv(), _project_cross_kv(), test_compute_per_row_cross_query_has_no_host_sync_calls(), test_cross_kv_precompute_and_probe_lora_bf16_fast_exit_parity()

### Community 197 - "test_molab_matrix_notebooks.py"
Cohesion: 0.07
Nodes (10): test_fast_training_config_and_pipeline_baseline_single_stage(), test_make_experiment_spec_and_hub_prefix_for_all_ten_models(), test_matrix_baseline_single_stage_resolution(), make_identity(), test_matrix_tokenization_patch_it_encoder_and_query_prefix_contract(), test_notebook_exists_and_is_valid_ast(), test_notebook_has_correct_metadata_and_per_model_hf_repo(), test_pipeline_state_ledger_creation_for_remote_resumption() (+2 more)

## Knowledge Gaps
- **1 isolated node(s):** `bifocalgemma`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 1026 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **93 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `load_verified_tokenizer()` connect `load_verified_tokenizer` to `build_and_publish_v4_dataset.py`, `evaluation/context.py`, `json`, `pathlib`, `prepare_context_data.py`, `collections`, `run_batched_context_benchmark`, `repository_corpus.py`, `FeatureNotReadyError`, `stable_fingerprint`, `stages.py`, `remediation.py`, `JSONLRepairDataset`, `repository_study.py`, `gsm8k.py`, `matrix.py`, `test_gsm8k.py`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `stable_fingerprint()` (e.g. with `test_generated_preparation_consumes_frozen_raw_repository_pool()` and `test_legacy_paired_manifest_remains_byte_identical()`) actually correct?**
  _`stable_fingerprint()` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bifocalgemma` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `pathlib` be split into smaller, more focused modules?**
  _Cohesion score 0.054385964912280704 - nodes in this community are weakly interconnected._
- **Why does `TokenizedRepairExample` connect `TokenizedRepairExample` to `preflight.py`, `pathlib`, `ExperimentSpec`, `test_memory_efficient_training.py`, `FeatureNotReadyError`, `load_verified_tokenizer`, `context_tasks.py`, `configure_policy_model`, `pytest`, `memory_efficient.py`, `copy`, `stable_fingerprint`, `test_v4_optimizer_schedule.py`, `test_upload_recovery_receipts.py`, `examples`, `test_v4_architecture.py`, `memory_probe.py`, `JSONLRepairDataset`, `make_experiment_spec`, `PackedTokenizedDataset`, `Seq2SeqBatch`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **Should `test_repository_study.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1010752688172043 - nodes in this community are weakly interconnected._
- **Why does `bootstrap_notebook_dependencies()` connect `test_dashboard_dependency_state.py` to `test_notebook_dependencies.py`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._