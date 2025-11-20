// Shared TypeScript types for DeepLeague 2025

export interface ModelInfo {
  id: string;
  name: string;
  architecture: string;
  created_at: string;
  updated_at: string;
  metrics: ModelMetrics;
  config: ModelConfig;
  file_path: string;
  file_size: number;
  tags: string[];
}

export interface ModelMetrics {
  map50?: number;
  map?: number;
  precision?: number;
  recall?: number;
  f1_score?: number;
  inference_time_ms?: number;
}

export interface ModelConfig {
  image_size: number;
  num_classes: number;
  confidence_threshold: number;
  iou_threshold: number;
  [key: string]: any;
}

export interface TrainingJob {
  id: string;
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';
  progress: number;
  current_epoch: number;
  total_epochs: number;
  model_type: string;
  dataset_path: string;
  config: TrainingConfig;
  metrics: TrainingMetrics;
  created_at: string;
  started_at?: string;
  completed_at?: string;
  error_message?: string;
}

export interface TrainingConfig {
  model_type: string;
  epochs: number;
  batch_size: number;
  learning_rate: number;
  image_size: number;
  augmentation: boolean;
  [key: string]: any;
}

export interface TrainingMetrics {
  train_loss?: number;
  val_loss?: number;
  map50?: number;
  map?: number;
  learning_rate?: number;
  gpu_memory?: number;
  epoch_time?: number;
  history: MetricHistory[];
}

export interface MetricHistory {
  epoch: number;
  train_loss: number;
  val_loss: number;
  map50: number;
  map: number;
  learning_rate: number;
  timestamp: string;
}

export interface InferenceJob {
  id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  progress: number;
  source_type: 'video' | 'image' | 'youtube' | 'twitch' | 'realtime';
  source_path: string;
  model_id: string;
  output_path: string;
  config: InferenceConfig;
  results?: InferenceResults;
  created_at: string;
  started_at?: string;
  completed_at?: string;
  error_message?: string;
}

export interface InferenceConfig {
  confidence_threshold: number;
  iou_threshold: number;
  save_frames: boolean;
  save_video: boolean;
  save_json: boolean;
  [key: string]: any;
}

export interface InferenceResults {
  total_frames: number;
  processed_frames: number;
  total_detections: number;
  average_confidence: number;
  processing_time: number;
  fps: number;
  detections: Detection[];
}

export interface Detection {
  frame_id: number;
  timestamp: number;
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2]
  track_id?: number;
}

export interface Dataset {
  id: string;
  name: string;
  path: string;
  type: 'coco' | 'yolo' | 'voc' | 'custom';
  num_images: number;
  num_annotations: number;
  classes: string[];
  splits: {
    train: number;
    val: number;
    test: number;
  };
  created_at: string;
  updated_at: string;
}

export interface SystemInfo {
  platform: string;
  arch: string;
  cpu_count: number;
  memory_total: number;
  memory_available: number;
  gpu_available: boolean;
  gpu_name?: string;
  gpu_memory?: number;
  cuda_version?: string;
  pytorch_version?: string;
  backend_status: 'online' | 'offline' | 'error';
}

export interface BackendLog {
  level: 'info' | 'warning' | 'error' | 'debug';
  message: string;
  timestamp: string;
  source?: string;
}

export interface AppConfig {
  theme: 'dark' | 'light' | 'auto';
  language: string;
  backend_url: string;
  auto_start_backend: boolean;
  gpu_device: string;
  default_model: string;
  [key: string]: any;
}

export type NotificationType = 'success' | 'error' | 'warning' | 'info';

export interface Notification {
  id: string;
  type: NotificationType;
  title: string;
  message: string;
  duration?: number;
  timestamp: string;
}
