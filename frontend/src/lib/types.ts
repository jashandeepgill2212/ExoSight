export interface HealthResponse {
  status: string;
  api_version: string;
  model_loaded: boolean;
  model_name: string;
  device: string;
  checkpoint_name: string | null;
  best_epoch: number | null;
  error: string | null;
}

export interface EvalMetricSlice {
  n_samples: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  specificity: number;
  roc_auc: number | null;
  pr_auc: number | null;
}

export interface ModelInfoResponse {
  model_name: string;
  checkpoint_available: boolean;
  checkpoint_name: string;
  best_epoch: number | null;
  architecture_summary: string[];
  input_shape: [number, number];
  supported_channels: string[];
  parameter_count: number;
  trainable_parameter_count: number;
  class_mapping: Record<string, string>;
  classification_threshold: number;
  training_device: string;
  inference_device: string;
  training_summary: {
    usable_targets?: number;
    total_windows?: number;
    windows_confirmed?: number;
    windows_false_positive?: number;
    candidate_excluded?: boolean;
    splits?: Record<
      string,
      {
        unique_targets?: number;
        total_windows?: number;
      }
    >;
    epochs_completed?: number;
    optimizer?: string;
    loss?: string;
  };
  evaluation_summary: {
    threshold: number;
    window_level_test: EvalMetricSlice;
    target_level_test_mean: EvalMetricSlice;
    note: string;
  } | null;
  experimental_notice: string;
  disclaimer: string;
}

export interface SingleWindowPrediction {
  index: number;
  predicted_class: string;
  predicted_label: number;
  probability_positive: number;
  probability_negative: number;
}

export interface PredictionResponse {
  model_name: string;
  device: string;
  threshold: number;
  batch_size: number;
  input_mode: string;
  predictions: SingleWindowPrediction[];
  disclaimer: string;
}

export type TransitWindowMatrix = [number[], number[]];

export interface ParsedWindowResult {
  ok: boolean;
  window?: TransitWindowMatrix;
  error?: string;
  summary?: string;
}
