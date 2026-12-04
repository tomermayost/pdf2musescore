# PDF to MuseScore — Bug Report Cloudflare Worker

Minimal serverless proxy that accepts privacy-sanitized JSON bug reports and user feedback from `pdf2musescore`, deduplicates open crash/error GitHub Issues by `fingerprint`, and returns the resulting GitHub Issue URL without embedding any GitHub credentials in the desktop app.

## Endpoints

- `GET /health` → `200 { "ok": true, "service": "pdf2musescore-bug-report", "auth_mode": "github-app" | "pat" | "unconfigured", "triage_auth_mode": "github-app" | "pat" | "unconfigured" }`
- `POST /` → Accepts either `BugReport.to_payload()` JSON **or** `multipart/form-data` (`payload` JSON + optional `file` binary, up to 10 MB PDF/PNG/JPG/WebP/BMP/TIFF when the user explicitly opts in):
  - `kind: "auto-report"` (default): Searches open issues for `fp:<fingerprint>` (with short-TTL in-isolate cache and strongly-consistent Issues List fallback), appends a `+1 occurrence` comment on matches, or creates an issue labeled `["bug", "auto-report"]`.
  - `kind: "feedback"`: Requires `user_note` of at least 10 characters and creates an issue labeled `["user-feedback"]` without deduplicating against other users' feedback.
  - When an attachment is included, it is uploaded as a Draft Release Asset in the private triage repository (`TRIAGE_GITHUB_REPO`, e.g. `tomermayost/pdf2musescore-triage`) under a random UUID filename; only a maintainer-only link and size appear in the public issue, and draft releases older than 14 days are auto-deleted.

## 1. Create a GitHub App Bot (Recommended)

Using a dedicated GitHub App means issues are opened by `<app-name>[bot]` (not your personal account), so **GitHub automatically sends you email/bell notifications** on every new report, and **secrets never expire**.

1. Open **GitHub Settings → Developer settings → GitHub Apps → New GitHub App**.
2. Set:
   - **GitHub App name:** e.g. `pdf2musescore-bot`
   - **Homepage URL:** `https://github.com/tomermayost/pdf2musescore`
   - **Webhook:** uncheck **Active**
   - **Repository permissions → Issues:** `Read and write` *(Metadata: Read-only is selected automatically)*
   - **Where can this GitHub App be installed?:** `Only on this account`
3. Click **Create GitHub App**, note the **App ID**, scroll down and click **Generate a private key** (downloads a `.pem` file).
4. Click **Install App** in the left sidebar → install on **Only select repositories → `tomermayost/pdf2musescore`**. Copy the numeric **Installation ID** from the resulting URL (`.../installations/<INSTALLATION_ID>`).

*(Legacy fallback: a Fine-Grained PAT stored as `GITHUB_TOKEN` still works, though issues opened under your own user account won't trigger GitHub email notifications.)*

## 1b. Dedicated Triage Vault GitHub App (for Opt-In Private Attachments)

To keep permissions strictly separated and avoid any cloud storage billing, user-opted debug attachments go into a **private** repository (`tomermayost/pdf2musescore-triage`) as daily Draft Release Assets (`triage-YYYY-MM-DD`, auto-deleted after 14 days).

1. Ensure the private repository `tomermayost/pdf2musescore-triage` exists (`isPrivate: true`).
2. Create a second minimal GitHub App (e.g. `pdf2musescore-triage-vault`):
   - **Webhook:** uncheck **Active**
   - **Repository permissions → Contents:** `Read and write` *(Metadata: Read-only is selected automatically; no Issues/Actions permissions needed)*
   - **Where can this GitHub App be installed?:** `Only on this account`
3. Generate a private key (`.pem`), install the App on **Only select repositories → `tomermayost/pdf2musescore-triage`**, and configure the Worker secrets:
   ```powershell
   cd workers
   npx wrangler secret put TRIAGE_GITHUB_APP_ID
   npx wrangler secret put TRIAGE_GITHUB_APP_INSTALLATION_ID
   Get-Content -Raw "C:\path\to\triage-vault.private-key.pem" | npx wrangler secret put TRIAGE_GITHUB_APP_PRIVATE_KEY
   npx wrangler deploy
   ```

## 2. Create GitHub Labels

In your repository's **Issues → Labels** (or via `gh label create`), ensure these labels exist:
- `auto-report`
- `user-feedback`

## 3. Deploy to Cloudflare Workers

`workers/wrangler.toml` is already configured alongside `bug_report_worker.js` (with zero secrets inside):

```powershell
cd workers
npx wrangler login
npx wrangler secret put GITHUB_APP_ID
npx wrangler secret put GITHUB_APP_INSTALLATION_ID
Get-Content -Raw "C:\path\to\your-app.private-key.pem" | npx wrangler secret put GITHUB_APP_PRIVATE_KEY
npx wrangler deploy
```

> **Security:** Never commit private keys or tokens to git or embed them in Python code. They live exclusively in Cloudflare encrypted Worker secrets.

## 4. Rate Limiting

`workers/wrangler.toml` configures Cloudflare's **Native Rate Limiting binding** (`[[ratelimits]]` — `REPORT_RATE_LIMITER`, 5 `POST` requests per 60 seconds per IP across the edge POP, free on the Workers Free plan), backed by a secondary per-isolate 10-minute window inside `bug_report_worker.js`.

## 5. Run Worker Unit Tests

Requires Node.js 18+ (zero npm dependencies):

```powershell
node --test workers/bug_report_worker.test.mjs
```

## 6. Configure `pdf2musescore`

The live endpoint is wired by default in `src/pdf2musescore/config.py`, and can be overridden per user:

- **Per-user config (`%APPDATA%\pdf2musescore\config.toml`):**
  ```toml
  bug_report_url = "https://pdf2musescore-bug-report.tomermayost.workers.dev"
  ```
- **Environment override:** `PDF2MSCZ_BUG_REPORT_URL=""` (disables proxy submission and opens a pre-filled GitHub Issue page in the user's default browser instead).
