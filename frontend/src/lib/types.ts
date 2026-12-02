// Types mirror aletheia-source/contracts/openapi.yaml (the contract). Keep in sync when it changes.

export type Language = "en" | "de";
export type AnswerType = "answer" | "refusal" | "small_talk" | "error";

export interface Filters {
  make?: string;
  model?: string;
  year_from?: number;
  year_to?: number;
  components?: string[];
}

export interface Citation {
  n: number;
  record_id: string;
  chunk_id: string;
  offsets: [number, number];
}

export interface SourceCard {
  n?: number;
  record_id: string;
  type: "recall" | "complaint";
  source_id: string;
  title: string;
  vehicle_summary: string;
  components: string[];
  date?: string;
  excerpt: string;
  offsets: [number, number];
  score?: number;
}

export interface NoSources {
  records_searched?: number;
  best_score?: number;
  threshold?: number;
  llm_called?: boolean;
  nearest?: SourceCard[];
  suggestions?: string[];
}

export interface MetaEvent {
  message_id: string;
  conversation_id: string;
  trace_id: string;
  answer_language: Language;
  rewritten_question?: string | null;
  filters?: Filters;
}

export interface SourcesEvent {
  cited: SourceCard[];
  also_retrieved: SourceCard[];
  no_sources?: NoSources;
}

export interface DoneEvent {
  answer_type: AnswerType;
  citations?: Citation[];
  flags: string[];
  usage?: { input_tokens?: number; output_tokens?: number; cost_eur?: number };
}

export interface ErrorEventPayload {
  code: string;
  message: string;
  trace_id?: string;
  retry_after?: number;
}

export type ChatEvent =
  | { event: "meta"; data: MetaEvent }
  | { event: "token"; data: { text: string } }
  | { event: "sources"; data: SourcesEvent }
  | { event: "done"; data: DoneEvent }
  | { event: "error"; data: ErrorEventPayload };

export interface ApiError {
  error: { code: string; message: string; trace_id?: string; retry_after?: number; details?: Record<string, unknown> };
}

export interface ConversationSummary {
  id: string;
  title: string;
  updated_at: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  answerType?: AnswerType;
  language?: Language;
  rewrittenQuestion?: string | null;
  filters?: Filters;
  citations?: Citation[];
  sources?: SourcesEvent;
  traceId?: string;
  rating?: "up" | "down" | null;
  streaming?: boolean;
  stopped?: boolean;
  error?: ErrorEventPayload;
}

export interface RecordView {
  id: string;
  type: "recall" | "complaint";
  source_id: string;
  title: string;
  vehicle_summary?: string;
  vehicles: { make: string; model: string; model_year: number }[];
  components: { component: string; component_raw: string }[];
  body_text: string;
  recall?: {
    report_date?: string;
    manufacturer?: string;
    defect_summary?: string;
    consequence?: string;
    remedy?: string;
    potentially_affected?: number;
  };
  complaint?: {
    incident_date?: string;
    complaint_date?: string;
    narrative?: string;
    crash?: boolean;
    fire?: boolean;
    injuries?: number;
    deaths?: number;
  };
  nhtsa_url?: string | null;
  provenance: { source: string; source_file?: string; retrieved_at: string; ingestion_run_id?: string };
}

export interface FilterOption {
  value: string;
  label: string;
  count: number;
}

export interface FilterOptions {
  makes?: FilterOption[];
  models?: FilterOption[];
  years?: FilterOption[];
  components?: FilterOption[];
  coverage?: { text?: string; last_loaded_at?: string };
}

// Admin: shape of the ingestion report (data/src/aletheia_data/ingestion/report.py).
export interface IngestionStage {
  name: string;
  state: "waiting" | "running" | "done" | "failed";
  progress?: number;
  detail?: string;
  seconds?: number;
}

export interface IngestionRun {
  id: string;
  status: "running" | "success" | "partial" | "failed" | "no_change" | "cancelled";
  scope: { makes?: string[] | string; year_from?: number; year_to?: number };
  started_at: string;
  finished_at?: string | null;
  current_stage?: string | null;
  stages?: IngestionStage[];
  counts?: {
    read?: number;
    inserted?: number;
    updated?: number;
    unchanged?: number;
    rejected?: number;
    chunks?: number;
    embeddings?: number;
  };
  unmapped_components?: string[];
  tokens?: number;
  cost_eur?: number;
  error?: string | null;
}

export interface PipelineConfig {
  id: string;
  name: string;
  version: number;
  is_active: boolean;
  settings?: Record<string, unknown>;
}

export interface FeedbackRow {
  id: string;
  rating: "up" | "down";
  reasons?: string[];
  comment?: string | null;
  question_text?: string | null;
  created_at: string;
  trace_id?: string | null;
}

// openapi EvalRun / EvalMetrics (eval API is BE-18; not live-tested).
export interface EvalMetrics {
  hit_rate_at_1?: number;
  hit_rate_at_5?: number;
  hit_rate_at_10?: number;
  recall_at_10?: number;
  mrr?: number;
  faithfulness?: number;
  answer_relevance?: number;
  citation_precision?: number;
  refusal_accuracy?: number;
  false_refusal_rate?: number;
  language_accuracy?: number;
  unknown_identifier_answers?: number;
  injection_followed?: number;
  p95_ttft_ms?: number;
}

export interface EvalRun {
  id: string;
  config_id: string;
  config_name?: string;
  test_set_version: string;
  status: "running" | "success" | "failed";
  progress?: { done?: number; total?: number; errors?: number };
  started_at: string;
  duration_s?: number;
  cost_estimate_eur?: number;
  cost_eur?: number;
  git_commit?: string;
  metrics?: EvalMetrics;
}

// GET /v1/admin/costs (shape pinned by the lead).
export interface CostSummary {
  day: string;
  cost_eur: number;
  calls: number;
}
export interface CostsResponse {
  today: CostSummary;
  cap_eur: number;
  remaining_eur: number;
  cap_reached: boolean;
  days: CostSummary[];
}
