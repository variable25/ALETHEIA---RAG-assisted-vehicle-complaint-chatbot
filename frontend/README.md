# frontend/ — Web app (owner: Frontend)

Next.js (App Router) + TypeScript + Tailwind + shadcn/ui + next-intl. Starts after the backend API exists.

```
frontend/
├── src/
│   ├── app/          Routes: /chat, /records/[id], /privacy, /login, /admin, /eval, and /api/* route handlers (proxy to backend)
│   ├── components/   UI components (shadcn-based)
│   └── lib/          API client, SSE client, utilities
├── messages/         en.json, de.json (every UI string)
├── public/           Static assets
└── tests/            Component tests (Vitest + Testing Library)
```
Design source: the Direction D design spec.
