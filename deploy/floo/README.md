# Deploy Tracely to Floo

[Floo](https://getfloo.com) runs web apps in production with managed Postgres, sign-in,
scheduled jobs, file storage, secrets, and logs, all managed by your agent through its
[MCP server](https://getfloo.com/docs/guides/mcp). That covers Tracely's two web services
and its registry database. It does **not** cover the whole stack: ClickHouse, Redis, an
S3-compatible blob store, and the Celery worker still run elsewhere (any managed service
or container host), and this guide wires the two halves together. If you want all seven
services on one platform, use [`deploy/railway/`](../railway/README.md) or
[`deploy/coolify/`](../coolify/README.md) instead.

| Service | Where it runs | Public? | Notes |
|---|---|---|---|
| **backend** | Floo app, `Dockerfile.backend` | **yes** | FastAPI; public domain = the OTLP ingest endpoint for SDK/CI. `TRACELY_ROLE=api` (the default) runs migrations, then uvicorn on `$PORT` |
| **frontend** | Floo app, `frontend/Dockerfile.railway` | **yes** | Next.js UI; reaches the backend at its public URL (`TRACELY_API`) |
| **Postgres** | Floo managed Postgres | no | Registry DB. Migration `0005` runs `CREATE EXTENSION vector`, so confirm the `vector` extension is available on your Floo database first; if it is not, point `DATABASE_URL` at an external pgvector Postgres instead |
| **ClickHouse** | external | no | Events/scores; HTTP on 8123. Must be reachable from the backend and worker |
| **Redis** | external | no | Celery broker + result backend. Floo's scheduled jobs do not replace the broker |
| **MinIO / S3** | external | no | S3 blob store (raw OTLP = source of truth); bucket auto-created by the backend on boot |
| **worker** | external container host | no | Same `Dockerfile.backend` image with `TRACELY_ROLE=worker` and `CELERY_BEAT=true` on exactly one replica (see [`guides/DEPLOY.md`](../../guides/DEPLOY.md) §3) |

## 1. Connect your agent to Floo

Add Floo's remote MCP server to your agent's MCP config (exact syntax varies by client;
see the [Floo MCP docs](https://getfloo.com/docs/guides/mcp)):

```json
{
  "mcpServers": {
    "floo": {
      "url": "https://api.getfloo.com/mcp",
      "headers": { "Authorization": "Bearer ${FLOO_KEY}" }
    }
  }
}
```

`FLOO_KEY` is your Floo API key; OAuth sign-in works too where your client supports it.

## 2. Provision the external dependencies

Stand up ClickHouse, Redis, and MinIO (or any S3-compatible store) wherever you run
containers, plus the worker from this repo's `Dockerfile.backend` with
`TRACELY_ROLE=worker`. They need network paths to each other and, for ClickHouse/Redis/S3,
inbound access from the Floo-hosted backend; keep them off the public internet where you
can (private networking, IP allow-list, or a tunnel), since the backend now reaches them
across networks instead of over a platform-private mesh.

## 3. Create the two Floo apps and set environment variables

Ask your agent to create two Floo apps from this repo, one per web service, with a Floo
managed Postgres attached to the backend:

- **backend** — build from `Dockerfile.backend`, health check `GET /health`, public domain on.
- **frontend** — build from `frontend/Dockerfile.railway`, health check `GET /api/health`,
  public domain on.

Copy the variables from [`.env.floo.example`](./.env.floo.example). The shared block
(Postgres/ClickHouse/Redis/S3/auth) goes on the **backend** and on the external **worker**,
with identical values. Must-set by hand:

- **`SESSION_SECRET`** (backend+worker, for `AUTH_MODE=local`) — `openssl rand -hex 32`.
- **`SECRETS_ENCRYPTION_KEY`** (backend+worker, same value on both) — `openssl rand -hex 32`.
  Without it, workspaces can't save their OpenRouter key (no LLM judges).
- **`AUTH_MODE`** (backend+worker) and **`NEXT_PUBLIC_AUTH_MODE`** (frontend) — keep them
  equal (`local` for self-host, `clerk` for hosted SaaS). `NEXT_PUBLIC_AUTH_MODE` is also a
  **build** variable on the frontend: it is inlined into the client bundle at `next build`.

## 4. Deploy

Deploy the backend first: on boot it runs the ClickHouse DDL, `alembic upgrade head`,
seeding, and S3 bucket creation (all idempotent), then serves the API. The worker may
restart a few times until the schema exists; that self-heals. Then deploy the frontend
with `TRACELY_API` set to the backend's public Floo URL.

## 5. Post-deploy

- **Self-host (`local`)**: open the frontend's Floo domain → **Create your workspace** →
  you're the OWNER. Invite teammates from **Settings → Team**. Your ingest key is under
  **Settings → API keys**.
- **Point the SDK/CI at the backend's public domain** for trace ingest:
  ```python
  tracely.init(endpoint="https://<backend-public-domain>", api_key="<ingest-key>")
  ```
- **Harden it**: work through [`guides/DEPLOY.md`](../../guides/DEPLOY.md) — the
  refuse-to-boot guards, backups, the worker pool, and the post-deploy verification all
  apply unchanged. Note `TRACELY_ENV=prod` here (not a platform name), so the prod guards
  are on from the first boot.

## Notes & gotchas

- **No private mesh.** Unlike Railway/Coolify, frontend→backend and backend→dependency
  traffic crosses public URLs, so `TRACELY_API`, `APP_BASE_URL`, `FRONTEND_ORIGIN`, and the
  worker's `INTERNAL_API_URL` are all public `https://` origins, and the external
  dependencies need their own access controls.
- **pgvector is the one database question.** Everything else about the registry DB is
  plain Postgres; the `vector` extension (migration `0005`) is the part to verify on Floo's
  managed Postgres before committing to it, with an external pgvector instance as the
  fallback that changes nothing else in this guide.
- **`NEXT_PUBLIC_AUTH_MODE` is build-time-inlined.** Changing it requires a frontend rebuild.
- **Rotate the dev key.** Seeding creates the well-known `tracely_dev_key` for continuity.
  On a public deployment, mint a fresh ingest key and retire it (it's a project secret).
