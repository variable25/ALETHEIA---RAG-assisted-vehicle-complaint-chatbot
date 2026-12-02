import { readChatEvents } from "./sse";
import type {
  ApiError,
  ChatEvent,
  Filters,
  FilterOptions,
  IngestionRun,
  Language,
  PipelineConfig,
  RecordView,
  ConversationSummary,
  ChatMessage,
  CostsResponse,
  EvalRun,
  FeedbackRow,
} from "./types";

/** Every call goes to /api/* (Next.js route handlers), never to the backend directly (C-04). */
const BASE = "/api/v1";

export class ApiRequestError extends Error {
  constructor(
    public status: number,
    public body: ApiError["error"] | null,
  ) {
    super(body?.message ?? `Request failed (${status})`);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    credentials: "same-origin",
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!response.ok) {
    let body: ApiError["error"] | null = null;
    try {
      body = ((await response.json()) as ApiError).error;
    } catch {
      body = null;
    }
    throw new ApiRequestError(response.status, body);
  }
  // 201/202/204 may carry no body (feedback, cancel, login): never parse an empty body.
  const text = await response.text();
  if (!text) return undefined as T;
  return JSON.parse(text) as T;
}

export interface ChatParams {
  question: string;
  conversationId?: string;
  filters?: Filters;
  uiLanguage?: Language;
  signal?: AbortSignal;
}

/** POST /v1/chat. Yields SSE events; an HTTP error before the stream becomes an `error` event. */
export async function* streamChat(params: ChatParams): AsyncGenerator<ChatEvent> {
  const response = await fetch(`${BASE}/chat`, {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({
      question: params.question,
      conversation_id: params.conversationId,
      filters: params.filters && Object.keys(params.filters).length ? params.filters : undefined,
      ui_language: params.uiLanguage,
    }),
    signal: params.signal,
  });
  if (!response.ok) {
    let error: ApiError["error"] = { code: "internal_error", message: "Something went wrong." };
    try {
      error = ((await response.json()) as ApiError).error;
    } catch {
      /* keep the generic error */
    }
    yield { event: "error", data: { code: error.code, message: error.message, trace_id: error.trace_id, retry_after: error.retry_after } };
    return;
  }
  yield* readChatEvents(response);
}

export const getRecord = (id: string) => request<RecordView>(`/records/${encodeURIComponent(id)}`);
export const getFilters = (make?: string) =>
  request<FilterOptions>(`/filters${make ? `?make=${encodeURIComponent(make)}` : ""}`);
export const listConversations = () => request<ConversationSummary[]>("/conversations");
export interface ConversationDetail extends ConversationSummary {
  messages: {
    id: string;
    role: "user" | "assistant";
    text: string;
    answer_type?: ChatMessage["answerType"];
    language?: Language;
    rewritten_question?: string | null;
    filters?: Filters;
    citations?: ChatMessage["citations"];
    sources?: import("./types").SourceCard[];
    rating?: "up" | "down" | null;
    trace_id?: string;
  }[];
}
export const getConversation = (id: string) => request<ConversationDetail>(`/conversations/${id}`);
export const deleteConversation = (id: string) => request<void>(`/conversations/${id}`, { method: "DELETE" });
export const sendFeedback = (body: { message_id: string; rating: "up" | "down"; reasons?: string[]; comment?: string }) =>
  request<void>("/feedback", { method: "POST", body: JSON.stringify(body) });

export const adminLogin = (username: string, password: string) =>
  request<void>("/admin/login", { method: "POST", body: JSON.stringify({ username, password }) });
export const adminLogout = () => request<void>("/admin/logout", { method: "POST" });
export const listIngestionRuns = () => request<IngestionRun[]>("/admin/ingestion-runs");
export const getIngestionRun = (id: string) => request<IngestionRun>(`/admin/ingestion-runs/${id}`);
export const startIngestionRun = (scope: { makes?: string[] | string; year_from?: number; year_to?: number }) =>
  request<IngestionRun>("/admin/ingestion-runs", { method: "POST", body: JSON.stringify(scope) });
export const cancelIngestionRun = (id: string) =>
  request<void>(`/admin/ingestion-runs/${id}/cancel`, { method: "POST" });
export const listConfigs = () => request<PipelineConfig[]>("/admin/configs");
export const listFeedback = (params: { rating?: "up" | "down"; reason?: string } = {}) => {
  const query = new URLSearchParams();
  if (params.rating) query.set("rating", params.rating);
  if (params.reason) query.set("reason", params.reason);
  const qs = query.toString();
  return request<FeedbackRow[]>(`/admin/feedback${qs ? `?${qs}` : ""}`);
};
export const listEvalRuns = () => request<EvalRun[]>("/admin/eval-runs");
export const getCosts = () => request<CostsResponse>("/admin/costs");
export const activateConfig = (id: string) => request<void>(`/admin/configs/${id}/activate`, { method: "POST" });
