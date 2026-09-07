export type EnvScore = {
  env_name: string;
  score: number;
  samples?: number;
  duration_sec?: number;
  error?: string;
};

export type MinerLog = {
  level: string;
  source: string;
  message: string;
};

export type MinerRow = {
  task_id: string;
  uid?: number;
  hotkey: string;
  coldkey?: string | null;
  coldkey_short?: string | null;
  display_name: string;
  model_name: string;
  hf_repo: string;
  hf_commit: string;
  hf_url?: string | null;
  hf_repo_url?: string | null;
  round_num: number;
  status: string;
  eval_status?: string | null;
  burn_status?: string | null;
  board_status?: string;
  success: boolean;
  rank?: number | null;
  avg_score?: number | null;
  weight?: number | null;
  delta_vs_base?: number | null;
  tasks_passed?: { passed: number; total: number } | null;
  env_list: string[];
  env_scores: EnvScore[];
  eval_duration_sec?: number | null;
  eval_started_at?: string | null;
  eval_finished_at?: string | null;
  scored_at?: string | null;
  eval_error?: string;
  seed?: number | string | null;
  block_hash?: string | null;
  drand_round?: number | null;
  drand_random?: string | null;
  model_hash?: string | null;
  commit_block?: number | null;
  burn_block?: number | null;
  burn_tx_hash?: string | null;
  commit_block_timestamp?: number | null;
  reject_reason?: string | null;
  submitted_at?: string | null;
  updated_at?: string | null;
  created_at?: string | null;
  queue_position?: number | null;
  evaltime_min?: number | null;
  audit: {
    score_json_url?: string;
    logs_url?: string;
    env_hash?: string;
  };
  logs: MinerLog[];
  sim?: string | null;
};

export type DashboardPayload = {
  generated_at: string;
  upstream: string;
  health: { status?: string; timestamp?: string };
  control: {
    round?: number;
    status?: string;
    payment?: { enabled?: boolean; burn_rate_tao?: number };
    dataset?: { version?: string; train_url?: string; val_url?: string };
    training?: Record<string, unknown>;
  };
  round?: {
    id: number;
    label: string;
    status: string;
    network?: string;
    submission_count?: number;
    base_model?: { name: string; hf_repo: string };
    champion?: {
      miner_hotkey: string;
      miner_name?: string;
      model_name?: string;
      score: number;
      held?: boolean;
    };
  };
  challenge: {
    margin: number;
    king_score?: number | null;
    required_score?: number | null;
  };
  stats: {
    miner_rows: number;
    unique_hotkeys: number;
    submission_count_reported?: number;
    status_counts: Record<string, number>;
    weights_assigned: number;
    rejection_total: number;
  };
  queue_summary?: Record<string, number>;
  weights: Record<string, number>;
  scores: Record<string, number>;
  dataset: {
    version?: string;
    train?: Record<string, unknown>;
    val?: Record<string, unknown>;
  };
  benchmark_meta?: Record<string, unknown>;
  rejections?: { rejections?: unknown[]; total?: number };
  miners: MinerRow[];
  leaderboard?: {
    baseline?: {
      model_name?: string;
      hf_repo?: string;
      score?: { mean?: number };
    };
  };
  my_miner?: {
    hotkey_ss58: string;
    hotkey_tail: string;
    hf_user: string;
    hf_username_fullname?: string;
    hf_user_valid?: boolean;
    hf_repo_id: string;
    hf_repo_url: string;
    legacy_wrong_repo?: string;
    protocol_ok?: boolean;
    model_name: string;
    local_model_dir?: string;
    notes?: string[];
  } | null;
};
