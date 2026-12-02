# frontend/ — Web app

Next.js (App Router) + TypeScript + Tailwind. The design is Direction D, Warm Archive (`docs/design/design-spec.md`).

```
src/app/        /chat, /records/[id], /login, /admin (ingestion), /admin/configs, /admin/feedback, /privacy, and
                /api/[...path] (route handler that proxies to the backend, adds X-Request-ID, streams SSE)
src/components/ composer (filters, 1-6 lines), messages (citation chips, refusal, errors, feedback), sources panel
src/lib/        API client, SSE parser, i18n (messages/en.json, messages/de.json), citation helpers, types
tests/          Vitest + Testing Library
```

Run: `pnpm install`, then `BACKEND_URL=http://localhost:8000 pnpm dev` (port 3000). `pnpm build`, `pnpm test`, `pnpm lint` (type check).

- The browser only calls `/api/*` (C-04). `BACKEND_URL` is a server-side variable.
- All UI strings are in `messages/*.json`; answers follow the language of the question, not the UI language.
- The sources panel opens for cited answers and for refusals, never for small talk or errors (D-15).
- Admin pages poll every 2 s while an ingestion run is active and read the report shape of the Data module.
