import { randomUUID } from "node:crypto";
import type { NextRequest } from "next/server";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const BACKEND_URL = process.env.BACKEND_URL ?? "http://localhost:8000";

// Headers that must not be copied between hops.
const HOP_BY_HOP = new Set(["connection", "keep-alive", "transfer-encoding", "te", "upgrade", "host", "content-length"]);

/**
 * Proxy /api/* to the FastAPI backend (C-04: the browser never calls the backend or holds a key).
 * Adds X-Request-ID (FR-OBS-03), forwards cookies, and streams the body through so SSE is not buffered.
 */
async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }): Promise<Response> {
  const { path } = await context.params;
  const target = new URL(`${BACKEND_URL}/${path.join("/")}`);
  target.search = request.nextUrl.search;

  const headers = new Headers();
  request.headers.forEach((value, key) => {
    if (!HOP_BY_HOP.has(key.toLowerCase())) headers.set(key, value);
  });
  const requestId = request.headers.get("x-request-id") ?? randomUUID();
  headers.set("x-request-id", requestId);

  const hasBody = !["GET", "HEAD"].includes(request.method);
  let upstream: Response;
  try {
    upstream = await fetch(target, {
      method: request.method,
      headers,
      body: hasBody ? request.body : undefined,
      // @ts-expect-error duplex is required by Node's fetch for streamed request bodies
      duplex: hasBody ? "half" : undefined,
      redirect: "manual",
      signal: request.signal, // the user pressed Stop: close the upstream stream too
    });
  } catch {
    return Response.json(
      { error: { code: "service_unavailable", message: "The service is not reachable right now.", trace_id: requestId } },
      { status: 503, headers: { "x-request-id": requestId } },
    );
  }

  const responseHeaders = new Headers();
  upstream.headers.forEach((value, key) => {
    const name = key.toLowerCase();
    if (HOP_BY_HOP.has(name) || name === "content-encoding") return;
    // append, not set: several Set-Cookie headers (session + admin) must all reach the browser
    if (name === "set-cookie") responseHeaders.append(key, value);
    else responseHeaders.set(key, value);
  });
  responseHeaders.set("x-request-id", requestId);
  if ((upstream.headers.get("content-type") ?? "").includes("text/event-stream")) {
    responseHeaders.set("cache-control", "no-cache, no-transform");
    responseHeaders.set("x-accel-buffering", "no");
  }
  return new Response(upstream.body, { status: upstream.status, headers: responseHeaders });
}

export { proxy as GET, proxy as POST, proxy as PATCH, proxy as DELETE, proxy as PUT };
