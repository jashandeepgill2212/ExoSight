export interface MetricStat {
  mean: number;
  std?: number;
  std_ddof1?: number;
  min?: number;
  max?: number;
  n_seeds?: number;
}

export interface ExplorerProvenance {
  source_name: string;
  source_table: string;
  snapshot_retrieved_utc: string;
  is_live_feed: boolean;
  label_column: string;
  release_alignment_status: string;
  provenance_note: string;
}

export interface ExplorerCandidate {
  kepid: number | null;
  kepoi_name: string;
  koi_disposition: string;
  koi_period_days: number | null;
  koi_time0bk_bkjd: number | null;
  koi_duration_hours: number | null;
  koi_depth_ppm: number | null;
  multiplicity_on_kepid: number;
  cohort_track: string;
  acquisition_status: string;
  split: string | null;
  is_representative_koi: boolean;
}

export interface ExplorerListResponse {
  provenance: ExplorerProvenance;
  catalogue_summary: {
    total_rows: number;
    unique_kepids: number;
    disposition_counts: Record<string, number>;
    cohort_track_counts_rows: Record<string, number>;
    acquisition_status_counts_rows: Record<string, number>;
    missing_value_counts: Record<string, number>;
  };
  pagination: {
    page: number;
    page_size: number;
    total_matching: number;
    total_pages: number;
  };
  items: ExplorerCandidate[];
}

export interface ExplorerDetailResponse {
  provenance: ExplorerProvenance;
  candidate: ExplorerCandidate;
  siblings_on_host_star: ExplorerCandidate[];
  unavailable_fields_note: string;
}

export interface ComparisonGroupTrackB {
  group: string;
  group_label: string;
  role: string;
  n_seeds: number;
  is_ablation_ch0_only: boolean;
  is_deterministic_logreg: boolean;
  test_target_mean: Record<string, MetricStat | null>;
  test_target_median: Record<string, MetricStat | null>;
  test_window_correlated: Record<string, MetricStat | null>;
  single_koi_subset_n37_exploratory: Record<string, MetricStat | null>;
  validation: {
    target_mean: Record<string, MetricStat | null>;
    window_correlated: Record<string, MetricStat | null>;
  } | null;
  calibration: {
    target_ece_5bins_mean: number | null;
    target_ece_5bins_std: number | null;
    window_ece_10bins_mean: number | null;
  };
  seed42_bootstrap_95_ci: {
    n_single_class_replicates: number;
    n_replicates_requested: number;
    target_level_mean_prob: Record<string, { ci_95: [number, number] | null; n_valid_replicates: number }>;
  } | null;
}

export interface ComparisonConfigTrackA {
  config_name: string;
  role: string;
  cnn: {
    n_seeds: number;
    test_target_mean: Record<string, MetricStat | null> | null;
    test_window_correlated: Record<string, MetricStat | null> | null;
    validation: { target_mean: Record<string, MetricStat | null> } | null;
    seed42_bootstrap_95_ci: {
      target_level?: Record<string, { ci_95: [number, number] | null; n_valid_replicates: number }>;
    } | null;
  };
  logreg: {
    deterministic_lbfgs: boolean;
    test_target_mean: Record<string, number | null> | null;
    test_window_correlated: Record<string, number | null> | null;
    validation: { target_mean: Record<string, MetricStat | null> } | null;
    seed42_bootstrap_95_ci: {
      target_level?: Record<string, { ci_95: [number, number] | null; n_valid_replicates: number }>;
    } | null;
  };
}

export interface SplitCovariateRow {
  split: string;
  n_targets: number;
  n_confirmed: number;
  n_false_positive: number;
  median_depth_confirmed_ppm: number | null;
  median_depth_fp_ppm: number | null;
  median_period_confirmed_days: number | null;
  median_period_fp_days: number | null;
  multi_koi_confirmed_count: number;
  multi_koi_fp_count: number;
}

export interface ComparisonResponse {
  source_status: string;
  track_a: {
    protocol: string;
    test_independent_stars: number;
    usable_targets: number;
    note: string;
    configurations: ComparisonConfigTrackA[];
  };
  track_b: {
    protocol: string;
    total_runs: number;
    b2_acquired_targets: number;
    b3_usable_targets: number;
    test_independent_stars: number;
    single_koi_subset_note: string;
    val_test_fp_depth_shift: {
      explanation: string;
      splits: SplitCovariateRow[];
    };
    groups: ComparisonGroupTrackB[];
    ch0_ablation_comparison: {
      ablation_scope: string;
      cnn_delta_roc_auc_mean: number;
      logreg_delta_roc_auc_mean: number;
      note: string;
    };
    separation_note: string;
    eligible_cohort_prevalence_note: string;
  };
  scientific_disclaimer: string;
}

export interface ConservationTotals {
  raw_cadences: number;
  removed_nonfinite_time: number;
  removed_nonfinite_flux: number;
  removed_nonpositive_flux: number;
  removed_quality_flag: number;
  duplicate_timestamp_groups: number;
  removed_duplicate_timestamps: number;
  cadences_after_dedup: number;
  removed_positive_outliers: number;
  removed_isolated_negative_glitches: number;
  clean_cadences: number;
}

export interface OverlapStats {
  nonfinite_time_count: number;
  bitmask_flagged_raw_count: number;
  intersection_nonfinite_time_and_bitmask: number;
  union_nonfinite_time_or_bitmask: number;
  nonfinite_time_only: number;
  bitmask_flagged_finite_time_only: number;
}

export interface DataQualityResponse {
  verification_scope: string;
  served_from_cache: boolean;
  cache_ttl_seconds: number;
  verification_disclaimer: string;
  label_provenance: {
    label_column: string;
    release_alignment_status: string;
    warning: string | null;
  };
  track_a: {
    acquisition_status: string;
    targets_in_manifest: number;
    targets_verified: number;
    targets_usable: number;
    unique_fits_files: number;
    issues_count: number;
    excluded_targets: Array<{ kepid: number; kepoi_name: string; koi_disposition: string; reason: string }>;
    conservation_default: ConservationTotals;
    conservation_default_exact: boolean;
    conservation_hard: ConservationTotals;
    conservation_hard_exact: boolean;
    overlap_diagnostics: {
      default_bitmask: OverlapStats;
      hard_bitmask: OverlapStats;
    };
    invalid_flux_err_sanitized: number;
    configurations: Array<{
      config_name: string;
      targets_usable: number;
      targets_rejected: number;
      total_windows: number;
      windows_confirmed: number;
      windows_false_positive: number;
      conservation_exact_passed: boolean;
      sibling_core_overlap_windows: number;
      sibling_oot_masked_windows: number;
    }>;
  };
  track_b: {
    acquisition_status: string;
    targets_acquired: number;
    targets_usable_after_b3: number;
    unique_fits_files: number;
    disk_usage_mb: Record<string, number>;
    issues_count: number;
    b2_to_b3_note: string;
    attrition_cases: Array<{
      kepid: number;
      kepoi_name: string;
      disposition: string;
      split: string;
      koi_period_days: number;
      reason: string;
    }>;
    multi_koi_fp_by_split: Record<string, number>;
    multi_koi_fp_note: string;
    conservation_default: ConservationTotals;
    conservation_default_exact: boolean;
    conservation_hard: ConservationTotals;
    conservation_hard_exact: boolean;
    overlap_diagnostics: {
      nonfinite_time_vs_default_bitmask: OverlapStats;
      nonfinite_time_vs_hard_bitmask: OverlapStats;
    };
    nan_time_overlap_explanation: string;
    invalid_flux_err_sanitized: number;
    configurations: Array<{
      config_name: string;
      targets_input: number;
      targets_usable: number;
      targets_rejected: number;
      total_windows: number;
      windows_confirmed: number;
      windows_false_positive: number;
      conservation_exact_passed: boolean;
      sibling_core_overlap_windows: number;
      sibling_oot_masked_windows: number;
      oot_fallback_055_windows: number;
      windows_with_core_nonzero_quality: number;
    }>;
    stage_b4_verification: {
      test_set_firewall_verified: boolean;
      pre_vs_post_hashes_identical: boolean;
      v1_mismatches: number;
      b1_hashes_verified: string;
      b3_tensor_label_meta_hashes_verified: string;
    };
  };
}

export interface LabTargetItem {
  track: "trackA" | "trackB";
  kepid: number;
  kepoi_name: string;
  koi_disposition: string;
  split: string | null;
  usable: boolean;
  available_policies: string[];
}

export interface LabTargetListResponse {
  total_available_targets: number;
  total_matching: number;
  cache_stats: { capacity: number; current_size: number; hits: number; misses: number; evictions: number };
  items: LabTargetItem[];
}

export interface LightCurveResponse {
  target: {
    track: string;
    kepid: number;
    kepoi_name: string;
    koi_disposition: string;
    split: string | null;
    usable_in_track: boolean;
    policy: string;
    quality_bitmask_name: string;
    quality_bitmask_value: number;
    sibling_policy_description: string;
  };
  time_convention: { system: string; definition: string; bjd_offset: number; cadence_days_nominal: number };
  ephemeris: {
    available: boolean;
    koi_period_days: number | null;
    koi_time0bk_bkjd: number | null;
    koi_time0_bjd: number | null;
    koi_duration_hours: number | null;
    koi_depth_ppm_catalog: number | null;
  };
  quarters_available: number[];
  selected_quarter: number | null;
  conservation: ConservationTotals;
  invalid_flux_err_sanitized: number;
  missing_cadence_summary: {
    raw_total_rows: number;
    nonfinite_time_rows: number;
    nonfinite_pdcsap_flux_rows: number;
    gaps_in_selected_cleaned: Array<{ start_bkjd: number; end_bkjd: number; duration_days: number }>;
  };
  representations: {
    raw_observed_flux: {
      description: string;
      source_points: number;
      returned_points: number;
      downsampled_envelope: boolean;
      points: Array<{ time_bkjd: number; flux: number }>;
    };
    cleaned_and_global_normalized_flux: {
      description: string;
      source_points: number;
      returned_points: number;
      downsampled_envelope: boolean;
      global_median_flux: number | null;
      points: Array<{ time_bkjd: number; cleaned_flux: number; global_norm_flux: number | null }>;
    };
    phase_folded_normalized: {
      available: boolean;
      period_days?: number;
      epoch_bkjd?: number;
      duration_days?: number;
      downsampled?: boolean;
      source_observation_count?: number;
      reason?: string;
      points: Array<{ phase_days: number; phase_frac: number; norm_flux: number | null }>;
    };
    transit_centered: {
      available: boolean;
      reason?: string;
      window_half_width_days?: number;
      transit_core_half_days?: number;
      oot_exclusion_half_days?: number;
      selected_epoch_index: number | null;
      selected_midpoint_bkjd?: number;
      selected_midpoint_bjd?: number;
      measured_dip_ppm?: number | null;
      oot_median_flux?: number;
      oot_fallback_055_used?: boolean;
      sibling_oot_cadences_excluded?: number;
      epochs_total_predicted?: number;
      epochs_usable?: number;
      epochs: Array<{
        epoch_index: number;
        midpoint_bkjd: number;
        midpoint_bjd: number;
        observed_cadences: number;
        usable: boolean;
        rejection_reason: string | null;
        sibling_core_overlap: boolean;
        sibling_oot_overlap: boolean;
      }>;
      local_observed_points: Array<{
        rel_days: number;
        time_bkjd: number;
        cleaned_flux: number;
        local_norm_flux: number;
      }>;
      model_input_window: {
        shape: [number, number];
        note: string;
        ch0_shape_normalized: number[];
        ch1_signed_log_relative: number[];
      } | null;
    };
  };
  cache_stats: { capacity: number; current_size: number; hits: number; misses: number; evictions: number };
  scientific_disclaimer: string;
}

export interface DiagnosticIndicator {
  id: string;
  title: string;
  status: "Available" | "Insufficient Data" | "Not Computable";
  value: Record<string, unknown> | null;
  unit: string;
  summary: string;
  method_formula: string;
  observations_used: Record<string, number>;
  data_availability: string;
  limitations: string;
}

export interface DiagnosticsResponse {
  target: {
    track: string;
    kepid: number;
    kepoi_name: string;
    koi_disposition: string;
    split: string | null;
    policy: string;
    quality_bitmask_name: string;
    quality_bitmask_value: number;
  };
  headline_classification_notice: string;
  indicators: DiagnosticIndicator[];
  unavailable_external_diagnostics: Array<{ name: string; status: string; reason: string }>;
  label_provenance: string;
}

export interface UncertaintySampleItem {
  test_index: number;
  kepid: number;
  kepoi_name: string;
  koi_disposition: string;
  epoch_index: number;
  seed42_saved_prob: number;
}

export interface UncertaintySampleDetail {
  ensemble_group: string;
  input_mode: string;
  test_index: number;
  kepid: number;
  kepoi_name: string;
  koi_disposition: string;
  epoch_index: number;
  window: [number[], number[]];
}

export interface ExplainResponse {
  model_group: string;
  model_label: string;
  input_mode: string;
  ch1_zeroed_in_memory: boolean;
  seed: number;
  checkpoint_name: string;
  parameter_count: number;
  best_epoch: number;
  prediction: {
    logit: number;
    probability_positive: number;
    probability_negative: number;
    predicted_class: string;
    threshold: number;
  };
  input_window: {
    shape: [number, number];
    ch0_shape_normalized: number[];
    ch1_signed_log_relative: number[];
  };
  methods: {
    integrated_gradients?: {
      baseline_description: string;
      steps: number;
      logit_input: number;
      logit_baseline: number;
      target_delta_logit: number;
      attribution_sum: number;
      completeness_abs_error: number;
      completeness_rel_error: number;
      convergence_half_steps_abs_error: number;
      ch0: number[];
      ch1: number[];
      combined: number[];
      top_positive_bins: number[];
      top_negative_bins: number[];
    };
    input_x_gradient?: {
      ch0_signed: number[];
      ch1_signed: number[];
      ch0_abs: number[];
      ch1_abs: number[];
      combined_signed: number[];
    };
    occlusion?: {
      window_width: number;
      baseline_replacement: string;
      ch0_prob_drop: number[];
      ch1_prob_drop: number[];
      combined_prob_drop: number[];
      combined_logit_drop: number[];
      perturbation_summary: {
        prob_original: number;
        max_drop_bin: number;
        prob_after_max_drop: number;
        max_prob_drop: number;
        max_gain_bin: number;
        prob_after_max_gain: number;
        max_prob_gain: number;
      };
    };
  };
  combined_overlay: number[];
  scientific_interpretation: string;
}

export interface UncertaintyResponse {
  ensemble_group: string;
  ensemble_label: string;
  input_mode: string;
  ch1_zeroed_in_memory: boolean;
  seeds: number[];
  threshold: number;
  per_seed_predictions: Array<{
    seed: number;
    checkpoint_name: string;
    probability_positive: number;
    probability_negative: number;
    predicted_class: string;
    predicted_label: number;
  }>;
  summary: {
    mean_probability: number;
    std_probability_ddof1: number;
    min_probability: number;
    max_probability: number;
    range_probability: number;
    votes_confirmed: number;
    votes_false_positive: number;
    majority_class: string;
    is_unanimous: boolean;
    classification_stability: number;
  };
  saved_prediction_verification: {
    match_mode: string;
    kepid?: number;
    kepoi_name?: string;
    koi_disposition_archive?: string;
    epoch_index?: number;
    seed42_saved_cnn_prob?: number;
    seed42_live_cnn_prob?: number;
    seed42_abs_diff?: number;
    matches_within_1e5?: boolean;
    note?: string;
  };
  cnn_vs_logreg_diagnostic: {
    available: boolean;
    saved_logreg_prob?: number;
    logreg_predicted_class?: string;
    cnn_mean_minus_logreg?: number;
    abs_disagreement?: number;
    class_disagreement?: boolean;
    note: string;
  } | null;
  cached_ensemble_groups: number;
  scientific_distinction: string;
}

export interface ScientificReportResponse {
  report_title: string;
  report_version: string;
  api_version: string;
  protocol_track_b: string;
  generated_at_utc: string;
  output_format: string;
  warnings: string[];
  mandatory_disclosures: string[];
  sections: {
    overview: { title: string; objective: string };
    catalogue: { provenance: ExplorerProvenance; summary: ExplorerListResponse["catalogue_summary"] } | null;
    model_config: Record<string, unknown> | null;
    comparison: ComparisonResponse | null;
    quality: DataQualityResponse | null;
    xai_example: Record<string, unknown> | null;
    uncertainty_example: Record<string, unknown> | null;
  };
  reproducibility_artifacts: string[];
}
