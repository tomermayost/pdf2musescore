# PDF to MuseScore — Bug Report Cloudflare Worker

Minimal serverless proxy that accepts privacy-sanitized JSON bug reports and user feedback from `pdf2musescore`, deduplicates open crash/error GitHub Issues by `fingerprint`, and returns the resulting GitHub Issue URL without embedding any GitHub token in the desktop app.

## Endpoints

- `GET /health` → `200 { "ok": true, "service": "pdf2musescore-bug-report" }`
- `POST /` → Accepts `BugReport.to_payload()` JSON:
  - `kind: "auto-report"` (default): Searches open issues for `fp:<fingerprint>` (plus short-TTL in-memory cache), appends a `+1 occurrence` comment on matches, or creates an issue labeled `["bug", "auto-report"]`.
  - `kind: "feedback"`: Requires non-empty `user_note` and creates an issue labeled `["user-feedback"]` without deduplicating against other users' feedback.

## 1. Create a Fine-Grained GitHub Token

1. Open **GitHub Settings → Developer settings → Personal access tokens → Fine-grained tokens**.
2. Create a token scoped **only** to the `tomermayost/pdf2musescore` repository.
3. Grant **Repository permissions**:
   - **Issues**: Read and write (the only write permission required).
   - **Metadata**: Read-only (automatically included).
4. Copy the generated token (you will store it as a Cloudflare Secret below).

## 2. Create GitHub Labels

In your repository's **Issues → Labels** (or via `gh label create`), ensure these labels exist:
- `auto-report`
- `user-feedback`

## 3. Deploy to Cloudflare Workers

`workers/wrangler.toml` is already configured alongside `bug_report_worker.js` (with zero secrets inside):

```powershell
cd workers
npx wrangler login
npx wrangler secret put GITHUB_TOKEN
npx wrangler deploy
```

> **Security:** Never commit `GITHUB_TOKEN` to git or embed it in Python code. It lives exclusively in Cloudflare encrypted Worker secrets.

## 4. Recommended Cloudflare Edge Rate Limiting

`bug_report_worker.js` includes a lightweight per-isolate IP limit (5 reports per 10 minutes). For strict global rate limiting across all Cloudflare edge POPs, add a free **Security → WAF → Rate limiting rule** on your Worker route (e.g., max 10 `POST` requests per IP per hour).

## 5. Run Worker Unit Tests

Requires Node.js 18+ (zero npm dependencies):

```powershell
node --test workers/bug_report_worker.test.mjs
```

## 6. Configure `pdf2musescore`

Once deployed (e.g. `https://pdf2musescore-bug-report.<subdomain>.workers.dev`), wire it in one of three ways:

- **Default for all users:** Set `DEFAULT_BUG_REPORT_URL` in `src/pdf2musescore/config.py`.
- **Per-user config (`%APPDATA%\pdf2musescore\config.toml`):**
  ```toml
  bug_report_url = "https://pdf2musescore-bug-report.<subdomain>.workers.dev"
  ```
- **Environment override:** `PDF2MSCZ_BUG_REPORT_URL=https://...`

When `bug_report_url` is blank/unset, the app's **Send Bug Report** / **Send Feedback** button automatically falls back to opening a pre-filled GitHub Issue page in the user's default browser.
