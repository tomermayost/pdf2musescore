/**
 * Cloudflare Worker: anonymous bug-report & feedback proxy -> GitHub Issues with deduplication.
 *
 * Preferred Auth (GitHub App Bot — posts as `<app>[bot]`, triggers owner emails, never expires):
 *   GITHUB_APP_ID, GITHUB_APP_INSTALLATION_ID, GITHUB_APP_PRIVATE_KEY
 * Fallback Auth (Fine-grained PAT):
 *   GITHUB_TOKEN
 * Private Triage Vault Auth (dedicated GitHub App or PAT scoped only to TRIAGE_GITHUB_REPO):
 *   TRIAGE_GITHUB_APP_ID, TRIAGE_GITHUB_APP_INSTALLATION_ID, TRIAGE_GITHUB_APP_PRIVATE_KEY (or TRIAGE_GITHUB_TOKEN)
 * Vars:
 *   GITHUB_REPO (optional, defaults to "tomermayost/pdf2musescore")
 *   TRIAGE_GITHUB_REPO (optional, defaults to "tomermayost/pdf2musescore-triage")
 *   REPORT_RATE_LIMITER (optional Cloudflare [[ratelimits]] binding)
 */

const RATE_WINDOW_MS = 10 * 60 * 1000;
const RATE_MAX_REQ = 5;
const FP_CACHE_TTL_MS = 2 * 60 * 1000;
const TOKEN_REFRESH_MARGIN_MS = 5 * 60 * 1000;
const DEFAULT_TOKEN_TTL_MS = 50 * 60 * 1000;
const MAX_BODY_BYTES = 65_536;
const MIN_FEEDBACK_NOTE_CHARS = 10;
const MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024;
const MAX_MULTIPART_BYTES = MAX_ATTACHMENT_BYTES + MAX_BODY_BYTES + 256 * 1024;
const ATTACHMENT_RETENTION_DAYS = 14;
const TRIAGE_TAG_PREFIX = "triage-";

const ipHits = new Map();
const recentFpCache = new Map();
const textEncoder = new TextEncoder();
const cachedAppTokens = new Map();

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });

function encodeDerLength(len) {
  if (len < 128) return [len];
  const bytes = [];
  let rem = len;
  while (rem > 0) {
    bytes.unshift(rem & 0xff);
    rem >>= 8;
  }
  return [0x80 | bytes.length, ...bytes];
}

export function wrapPkcs1ToPkcs8(pkcs1Bytes) {
  const version = [0x02, 0x01, 0x00];
  const algId = [
    0x30, 0x0d, 0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01, 0x05, 0x00,
  ];
  const octetHeader = [0x04, ...encodeDerLength(pkcs1Bytes.length)];
  const innerLen = version.length + algId.length + octetHeader.length + pkcs1Bytes.length;
  const seqHeader = [0x30, ...encodeDerLength(innerLen)];
  const out = new Uint8Array(seqHeader.length + innerLen);
  let offset = 0;
  for (const part of [seqHeader, version, algId, octetHeader]) {
    out.set(part, offset);
    offset += part.length;
  }
  out.set(pkcs1Bytes, offset);
  return out;
}

function bytesToBase64Url(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i += 1) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

export async function importPrivateKey(pem) {
  const normalized = String(pem || "").replace(/\\n/g, "\n").trim();
  const isPkcs1 = normalized.includes("BEGIN RSA PRIVATE KEY");
  const isPkcs8 = normalized.includes("BEGIN PRIVATE KEY");
  if (!isPkcs1 && !isPkcs8) {
    throw new Error("Unsupported PEM format: expected PKCS#1 or PKCS#8 private key");
  }
  const b64 = normalized
    .replace(/-----BEGIN [A-Z0-9 ]+-----/g, "")
    .replace(/-----END [A-Z0-9 ]+-----/g, "")
    .replace(/\s+/g, "");
  const bin = atob(b64);
  const derBytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    derBytes[i] = bin.charCodeAt(i);
  }
  const pkcs8Bytes = isPkcs1 ? wrapPkcs1ToPkcs8(derBytes) : derBytes;
  return crypto.subtle.importKey(
    "pkcs8",
    pkcs8Bytes,
    { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
    false,
    ["sign"]
  );
}

export async function createGitHubAppJwt(
  appId,
  privateKeyPem,
  nowSec = Math.floor(Date.now() / 1000)
) {
  const headerB64 = bytesToBase64Url(textEncoder.encode(JSON.stringify({ alg: "RS256", typ: "JWT" })));
  const payloadB64 = bytesToBase64Url(
    textEncoder.encode(
      JSON.stringify({
        iat: nowSec - 60,
        exp: nowSec + 540,
        iss: String(appId),
      })
    )
  );
  const signingInput = `${headerB64}.${payloadB64}`;
  const key = await importPrivateKey(privateKeyPem);
  const sigBuf = await crypto.subtle.sign(
    "RSASSA-PKCS1-v1_5",
    key,
    textEncoder.encode(signingInput)
  );
  const sigB64 = bytesToBase64Url(new Uint8Array(sigBuf));
  return `${signingInput}.${sigB64}`;
}

export function getAuthMode(env) {
  if (env?.GITHUB_APP_ID && env?.GITHUB_APP_INSTALLATION_ID && env?.GITHUB_APP_PRIVATE_KEY) {
    return "github-app";
  }
  if (env?.GITHUB_TOKEN) {
    return "pat";
  }
  return "unconfigured";
}

export function getTriageAuthMode(env) {
  if (
    env?.TRIAGE_GITHUB_APP_ID &&
    env?.TRIAGE_GITHUB_APP_INSTALLATION_ID &&
    env?.TRIAGE_GITHUB_APP_PRIVATE_KEY
  ) {
    return "github-app";
  }
  if (env?.TRIAGE_GITHUB_TOKEN) {
    return "pat";
  }
  return "unconfigured";
}

async function resolveAppOrPatToken({ appId, installationId, privateKey, pat }) {
  if (appId && installationId && privateKey) {
    const cleanAppId = String(appId).trim();
    const cleanInstId = String(installationId).trim();
    const cacheKey = `${cleanAppId}|${cleanInstId}`;
    const cached = cachedAppTokens.get(cacheKey);
    if (cached && Date.now() + TOKEN_REFRESH_MARGIN_MS < cached.expiresAt) {
      return cached.token;
    }

    const jwt = await createGitHubAppJwt(cleanAppId, privateKey);
    const res = await ghFetch(
      `https://api.github.com/app/installations/${encodeURIComponent(cleanInstId)}/access_tokens`,
      jwt,
      { method: "POST" }
    );
    if (!res.ok) {
      const errText = (await res.text().catch(() => "")).slice(0, 200);
      console.error(`GitHub App installation token exchange failed (${res.status}): ${errText}`);
      throw new Error(`GitHub App token exchange failed (${res.status})`);
    }
    const data = await res.json();
    const parsedExp = Date.parse(data?.expires_at || "");
    const expiresAt = Number.isFinite(parsedExp) ? parsedExp : Date.now() + DEFAULT_TOKEN_TTL_MS;
    cachedAppTokens.set(cacheKey, { token: data.token, expiresAt });
    console.log(`Minted GitHub App installation token (installation=${cleanInstId})`);
    return data.token;
  }
  if (pat) {
    return pat;
  }
  return null;
}

export async function resolveGitHubToken(env) {
  return resolveAppOrPatToken({
    appId: env?.GITHUB_APP_ID,
    installationId: env?.GITHUB_APP_INSTALLATION_ID,
    privateKey: env?.GITHUB_APP_PRIVATE_KEY,
    pat: env?.GITHUB_TOKEN,
  });
}

export async function resolveTriageGitHubToken(env) {
  return resolveAppOrPatToken({
    appId: env?.TRIAGE_GITHUB_APP_ID,
    installationId: env?.TRIAGE_GITHUB_APP_INSTALLATION_ID,
    privateKey: env?.TRIAGE_GITHUB_APP_PRIVATE_KEY,
    pat: env?.TRIAGE_GITHUB_TOKEN,
  });
}

export function checkRateLimit(ip, now = Date.now()) {
  for (const [k, v] of ipHits) {
    if (now >= v.resetAt) ipHits.delete(k);
  }
  const entry = ipHits.get(ip);
  if (!entry || now >= entry.resetAt) {
    ipHits.set(ip, { count: 1, resetAt: now + RATE_WINDOW_MS });
    return true;
  }
  if (entry.count >= RATE_MAX_REQ) return false;
  entry.count += 1;
  return true;
}

export function sanitizeInlineMarkdown(value, maxLen) {
  const cleaned = String(value || "")
    .replace(/[\r\n\t`\x00-\x1f\x7f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return cleaned.slice(0, maxLen);
}

export function formatMarkdownQuote(note) {
  const trimmed = String(note || "").trim();
  if (!trimmed) return "";
  return trimmed
    .split(/\r?\n/)
    .map((line) => (line ? `> ${line}` : ">"))
    .join("\n");
}

export function resetWorkerStateForTests() {
  ipHits.clear();
  recentFpCache.clear();
  cachedAppTokens.clear();
}

export function detectAllowedAttachmentType(rawBytes) {
  const b = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes || 0);
  // %PDF-
  if (b.length >= 5 && b[0] === 0x25 && b[1] === 0x50 && b[2] === 0x44 && b[3] === 0x46 && b[4] === 0x2d) {
    return { ext: ".pdf", contentType: "application/pdf" };
  }
  // PNG
  if (
    b.length >= 8 &&
    b[0] === 0x89 &&
    b[1] === 0x50 &&
    b[2] === 0x4e &&
    b[3] === 0x47 &&
    b[4] === 0x0d &&
    b[5] === 0x0a &&
    b[6] === 0x1a &&
    b[7] === 0x0a
  ) {
    return { ext: ".png", contentType: "image/png" };
  }
  // JPEG
  if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) {
    return { ext: ".jpg", contentType: "image/jpeg" };
  }
  // WebP (RIFF....WEBP)
  if (
    b.length >= 12 &&
    b[0] === 0x52 &&
    b[1] === 0x49 &&
    b[2] === 0x46 &&
    b[3] === 0x46 &&
    b[8] === 0x57 &&
    b[9] === 0x45 &&
    b[10] === 0x42 &&
    b[11] === 0x50
  ) {
    return { ext: ".webp", contentType: "image/webp" };
  }
  // BMP
  if (b.length >= 2 && b[0] === 0x42 && b[1] === 0x4d) {
    return { ext: ".bmp", contentType: "image/bmp" };
  }
  // TIFF (II*\0 or MM\0*)
  if (
    b.length >= 4 &&
    ((b[0] === 0x49 && b[1] === 0x49 && b[2] === 0x2a && b[3] === 0x00) ||
      (b[0] === 0x4d && b[1] === 0x4d && b[2] === 0x00 && b[3] === 0x2a))
  ) {
    return { ext: ".tif", contentType: "image/tiff" };
  }
  return null;
}

export function formatByteSize(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function formatAttachmentSection(info) {
  return (
    `\n\n### Private Debug Attachment\n` +
    `- **Vault:** \`${info.releaseName}\` (\`${info.assetName}\`, \`${info.sizeLabel}\`)\n` +
    `- **Maintainer link:** ${info.releaseUrl}\n` +
    `- _Private repository (404 to non-maintainers). Auto-deleted after ${info.retentionDays} days._`
  );
}

export async function uploadTriageAttachment(triageRepo, bytes, detected, token, now = new Date()) {
  const dayStr = now.toISOString().slice(0, 10);
  const tagName = `${TRIAGE_TAG_PREFIX}${dayStr}`;
  const listRes = await ghFetch(`https://api.github.com/repos/${triageRepo}/releases?per_page=50`, token);
  if (!listRes.ok) {
    throw new Error(`Could not list triage releases (${listRes.status})`);
  }
  const releases = await listRes.json();
  const releaseList = Array.isArray(releases) ? releases : [];
  let release = releaseList.find(
    (r) => r && r.draft === true && (r.name === tagName || r.tag_name === tagName)
  );
  if (!release?.id) {
    const createRes = await ghFetch(`https://api.github.com/repos/${triageRepo}/releases`, token, {
      method: "POST",
      body: JSON.stringify({
        tag_name: tagName,
        name: tagName,
        draft: true,
        body: "Temporary private debug attachments for pdf2musescore. Auto-deleted after 14 days.",
      }),
    });
    if (!createRes.ok) {
      throw new Error(`Could not create triage draft release (${createRes.status})`);
    }
    release = await createRes.json();
  }

  const assetName = `${crypto.randomUUID()}${detected.ext}`;
  const uploadUrl = `https://uploads.github.com/repos/${triageRepo}/releases/${release.id}/assets?name=${encodeURIComponent(assetName)}`;
  const uploadRes = await fetch(uploadUrl, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "pdf2musescore-bug-worker/1.3",
      "X-GitHub-Api-Version": "2022-11-28",
      "Content-Type": detected.contentType,
    },
    body: bytes,
  });
  if (!uploadRes.ok) {
    throw new Error(`Could not upload triage asset (${uploadRes.status})`);
  }

  const maxAgeMs = ATTACHMENT_RETENTION_DAYS * 86_400_000;
  for (const old of releaseList) {
    if (!old || old.draft !== true || !old.id || old.id === release.id) continue;
    const match = String(old.name || old.tag_name || "").match(/^triage-(\d{4}-\d{2}-\d{2})$/);
    if (!match) continue;
    const createdMs = Date.parse(`${match[1]}T00:00:00Z`);
    if (Number.isFinite(createdMs) && now.getTime() - createdMs > maxAgeMs) {
      try {
        await ghFetch(`https://api.github.com/repos/${triageRepo}/releases/${old.id}`, token, {
          method: "DELETE",
        });
      } catch (err) {
        console.warn(`Failed to delete expired triage release ${old.id}:`, err?.message || err);
      }
    }
  }

  return {
    assetName,
    sizeBytes: bytes.byteLength,
    sizeLabel: formatByteSize(bytes.byteLength),
    releaseName: tagName,
    releaseUrl: release.html_url || `https://github.com/${triageRepo}/releases`,
    retentionDays: ATTACHMENT_RETENTION_DAYS,
  };
}

function getCachedIssue(cacheKey, now = Date.now()) {
  for (const [k, v] of recentFpCache) {
    if (now >= v.expiresAt) recentFpCache.delete(k);
  }
  const hit = recentFpCache.get(cacheKey);
  if (!hit || now >= hit.expiresAt) return null;
  return hit;
}

async function ghFetch(url, token, init = {}) {
  const method = (init.method || "GET").toUpperCase();
  const isGet = method === "GET";
  return fetch(url, {
    ...init,
    ...(isGet ? { cf: { cacheTtl: 0, cacheEverything: false } } : {}),
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "pdf2musescore-bug-worker/1.2",
      "X-GitHub-Api-Version": "2022-11-28",
      ...(isGet ? { "Cache-Control": "no-cache" } : {}),
      ...(init.body ? { "Content-Type": "application/json" } : {}),
    },
  });
}

async function postDuplicateComment(repo, issueNumber, payload, token, attachmentInfo = null) {
  const ver = sanitizeInlineMarkdown(payload.app_version, 32) || "unknown";
  const osInfo = sanitizeInlineMarkdown(payload.os, 80) || "Windows";
  const note = String(payload.user_note || "").trim().slice(0, 500);
  const quoted = formatMarkdownQuote(note);
  const attachNote = attachmentInfo
    ? `\n\nPrivate debug attachment: \`${attachmentInfo.assetName}\` (${attachmentInfo.sizeLabel}) — ${attachmentInfo.releaseUrl} (maintainers only, auto-deleted after ${attachmentInfo.retentionDays} days)`
    : "";
  const comment = `+1 occurrence (v${ver}, ${osInfo})${quoted ? `\n\n${quoted}` : ""}${attachNote}`;
  const res = await ghFetch(
    `https://api.github.com/repos/${repo}/issues/${issueNumber}/comments`,
    token,
    {
      method: "POST",
      body: JSON.stringify({ body: comment }),
    }
  );
  if (!res.ok) {
    console.warn(`Failed to post +1 comment on #${issueNumber}: GitHub API ${res.status}`);
  }
  return res.ok;
}

async function findExistingOpenIssue(repo, fp, token) {
  const searchQ = `repo:${repo} is:issue is:open "fp:${fp}" in:body`;
  const searchRes = await ghFetch(
    `https://api.github.com/search/issues?q=${encodeURIComponent(searchQ)}&per_page=1`,
    token
  );
  if (searchRes.ok) {
    const found = await searchRes.json();
    const count = Array.isArray(found?.items) ? found.items.length : 0;
    console.log(`GitHub search status=${searchRes.status} count=${count} fp=${fp}`);
    const existing = found?.items?.[0];
    if (existing?.number) {
      return { issue: existing, source: "Search API" };
    }
  } else {
    const errText = (await searchRes.text().catch(() => "")).slice(0, 200);
    console.warn(`GitHub issue search failed (${searchRes.status}) for fp=${fp}: ${errText}`);
  }

  // Strongly-consistent fallback: catches brand-new issues not yet indexed by GitHub Search API.
  const listRes = await ghFetch(
    `https://api.github.com/repos/${repo}/issues?state=open&labels=auto-report&per_page=30&sort=created&direction=desc&_t=${Date.now()}`,
    token
  );
  if (listRes.ok) {
    const items = await listRes.json();
    const nums = Array.isArray(items) ? items.map((i) => i?.number) : typeof items;
    console.log(`GitHub list fallback status=${listRes.status} issues=${JSON.stringify(nums)} fp=${fp}`);
    if (Array.isArray(items)) {
      const marker = `fp:${fp}`;
      const match = items.find(
        (item) =>
          item &&
          !item.pull_request &&
          item.number &&
          typeof item.body === "string" &&
          item.body.includes(marker)
      );
      if (match) {
        return { issue: match, source: "Issues List API" };
      }
    }
  } else {
    const errText = (await listRes.text().catch(() => "")).slice(0, 200);
    console.warn(`GitHub issue list fallback failed (${listRes.status}) for fp=${fp}: ${errText}`);
  }
  return null;
}

export default {
  async fetch(request, env) {
    const pathname = new URL(request.url).pathname;
    if (request.method === "GET" && pathname === "/health") {
      return json(
        {
          ok: true,
          service: "pdf2musescore-bug-report",
          auth_mode: getAuthMode(env),
          triage_auth_mode: getTriageAuthMode(env),
        },
        200
      );
    }
    if (request.method !== "POST") {
      return json({ error: "Method not allowed" }, 405);
    }

    const authMode = getAuthMode(env);
    if (authMode === "unconfigured") {
      console.error("Missing GitHub App credentials and GITHUB_TOKEN Worker secret");
      return json({ error: "Server misconfigured" }, 500);
    }

    const ip = request.headers.get("CF-Connecting-IP") || "unknown";
    if (env?.REPORT_RATE_LIMITER && typeof env.REPORT_RATE_LIMITER.limit === "function") {
      const { success } = await env.REPORT_RATE_LIMITER.limit({ key: ip });
      if (!success) {
        console.warn("Cloudflare native rate limit exceeded");
        return json({ error: "Too many reports, try again later" }, 429);
      }
    }
    if (!checkRateLimit(ip)) {
      console.warn("In-isolate rate limit exceeded");
      return json({ error: "Too many reports, try again later" }, 429);
    }

    let payload;
    let attachmentBytes = null;
    const reqContentType = (request.headers.get("content-type") || "").toLowerCase();

    if (reqContentType.includes("multipart/form-data")) {
      const contentLen = Number(request.headers.get("content-length") || "0");
      if (Number.isFinite(contentLen) && contentLen > MAX_MULTIPART_BYTES) {
        return json({ error: "Payload too large" }, 413);
      }
      let form;
      try {
        form = await request.formData();
      } catch {
        return json({ error: "Invalid multipart form data" }, 400);
      }
      const payloadField = form.get("payload");
      if (typeof payloadField !== "string") {
        return json({ error: "Missing payload field" }, 400);
      }
      if (textEncoder.encode(payloadField).length > MAX_BODY_BYTES) {
        return json({ error: "Payload too large" }, 413);
      }
      try {
        payload = JSON.parse(payloadField);
      } catch {
        return json({ error: "Invalid JSON" }, 400);
      }

      const fileField = form.get("file");
      if (fileField !== null && fileField !== "") {
        if (typeof fileField === "string" || typeof fileField.arrayBuffer !== "function") {
          return json({ error: "Invalid file field" }, 400);
        }
        if (typeof fileField.size === "number") {
          if (fileField.size <= 0) {
            return json({ error: "Attachment file is empty" }, 400);
          }
          if (fileField.size > MAX_ATTACHMENT_BYTES) {
            return json({ error: "Attachment too large (max 10 MB)" }, 413);
          }
        }
        const bytes = new Uint8Array(await fileField.arrayBuffer());
        if (bytes.byteLength === 0) {
          return json({ error: "Attachment file is empty" }, 400);
        }
        if (bytes.byteLength > MAX_ATTACHMENT_BYTES) {
          return json({ error: "Attachment too large (max 10 MB)" }, 413);
        }
        attachmentBytes = bytes;
      }
    } else {
      const raw = await request.text();
      if (textEncoder.encode(raw).length > MAX_BODY_BYTES) {
        return json({ error: "Payload too large" }, 413);
      }

      try {
        payload = JSON.parse(raw);
      } catch {
        return json({ error: "Invalid JSON" }, 400);
      }
    }

    const kind = payload?.kind === "feedback" ? "feedback" : "auto-report";
    const title = String(payload?.title || "").trim().slice(0, 180);
    const body = String(payload?.body || "").trim().slice(0, 30_000);
    const repo = String(env.GITHUB_REPO || "tomermayost/pdf2musescore").trim();
    const triageRepo = String(env.TRIAGE_GITHUB_REPO || "tomermayost/pdf2musescore-triage").trim();

    if (kind === "feedback") {
      const note = String(payload?.user_note || "").trim();
      if (!note) {
        return json({ error: "Feedback note is required" }, 400);
      }
      if (note.length < MIN_FEEDBACK_NOTE_CHARS) {
        return json(
          { error: `Feedback note must be at least ${MIN_FEEDBACK_NOTE_CHARS} characters` },
          400
        );
      }
      if (!title || !body) {
        return json({ error: "Missing title or body" }, 400);
      }
    } else {
      const fpCheck = String(payload?.fingerprint || "").trim();
      if (!/^[a-f0-9]{8,64}$/i.test(fpCheck) || !title || !body) {
        return json({ error: "Missing or invalid fingerprint, title, or body" }, 400);
      }
    }

    let attachmentInfo = null;
    if (attachmentBytes) {
      const detected = detectAllowedAttachmentType(attachmentBytes);
      if (!detected) {
        return json(
          { error: "Unsupported attachment file type (allowed: PDF, PNG, JPG, WebP, BMP, TIFF)" },
          400
        );
      }
      if (getTriageAuthMode(env) === "unconfigured") {
        console.error("Missing TRIAGE_GITHUB_APP credentials and TRIAGE_GITHUB_TOKEN Worker secret");
        return json({ error: "Private attachment vault is not configured" }, 503);
      }
      let triageToken;
      try {
        triageToken = await resolveTriageGitHubToken(env);
      } catch (err) {
        console.error(`Triage GitHub auth error:`, err?.message || err);
        return json({ error: "Triage GitHub authentication failed" }, 502);
      }
      try {
        attachmentInfo = await uploadTriageAttachment(triageRepo, attachmentBytes, detected, triageToken);
      } catch (err) {
        console.error(`Triage attachment upload failed:`, err?.message || err);
        return json({ error: "Private attachment upload failed" }, 502);
      }
    }

    let token;
    try {
      token = await resolveGitHubToken(env);
    } catch (err) {
      console.error(`GitHub authentication error (${authMode}):`, err?.message || err);
      return json({ error: "GitHub App authentication failed" }, 502);
    }

    if (kind === "feedback") {
      console.log(`Creating feedback issue in ${repo} (auth=${authMode})`);
      const fbBody = attachmentInfo ? `${body}${formatAttachmentSection(attachmentInfo)}` : body;
      const createRes = await ghFetch(`https://api.github.com/repos/${repo}/issues`, token, {
        method: "POST",
        body: JSON.stringify({ title, body: fbBody, labels: ["user-feedback"] }),
      });
      if (!createRes.ok) {
        console.error(`GitHub issue creation failed for feedback: ${createRes.status}`);
        return json({ error: `GitHub API error (${createRes.status})` }, 502);
      }
      const created = await createRes.json();
      console.log(`Created feedback issue #${created.number}`);
      return json(
        {
          ok: true,
          duplicate: false,
          issue_number: created.number,
          issue_url: created.html_url,
          attachment_uploaded: Boolean(attachmentInfo),
        },
        201
      );
    }

    const fp = String(payload.fingerprint).trim();
    const cacheKey = `${repo}|${fp}`;
    const cached = getCachedIssue(cacheKey);
    if (cached) {
      console.log(`Dedup cache hit for fp=${fp} -> #${cached.number}`);
      const commentAdded = await postDuplicateComment(repo, cached.number, payload, token, attachmentInfo);
      return json(
        {
          ok: true,
          duplicate: true,
          issue_number: cached.number,
          issue_url: cached.html_url,
          comment_added: commentAdded,
          attachment_uploaded: Boolean(attachmentInfo),
        },
        200
      );
    }

    const found = await findExistingOpenIssue(repo, fp, token);
    if (found?.issue?.number) {
      const existing = found.issue;
      console.log(`${found.source} dedup hit for fp=${fp} -> #${existing.number}`);
      recentFpCache.set(cacheKey, {
        number: existing.number,
        html_url: existing.html_url,
        expiresAt: Date.now() + FP_CACHE_TTL_MS,
      });
      const commentAdded = await postDuplicateComment(repo, existing.number, payload, token, attachmentInfo);
      return json(
        {
          ok: true,
          duplicate: true,
          issue_number: existing.number,
          issue_url: existing.html_url,
          comment_added: commentAdded,
          attachment_uploaded: Boolean(attachmentInfo),
        },
        200
      );
    }

    const attachSection = attachmentInfo ? formatAttachmentSection(attachmentInfo) : "";
    const marker = `<!-- fp:${fp} -->`;
    let finalBody;
    if (body.includes(`fp:${fp}`)) {
      finalBody = attachSection
        ? (body.includes(marker) ? body.replace(marker, `${attachSection.trimStart()}\n\n${marker}`) : `${body}${attachSection}`)
        : body;
    } else {
      finalBody = `${body}${attachSection}\n\n${marker}`;
    }
    const createRes = await ghFetch(`https://api.github.com/repos/${repo}/issues`, token, {
      method: "POST",
      body: JSON.stringify({ title, body: finalBody, labels: ["bug", "auto-report"] }),
    });
    if (!createRes.ok) {
      console.error(`GitHub issue creation failed for fp=${fp}: ${createRes.status}`);
      return json({ error: `GitHub API error (${createRes.status})` }, 502);
    }

    const created = await createRes.json();
    recentFpCache.set(cacheKey, {
      number: created.number,
      html_url: created.html_url,
      expiresAt: Date.now() + FP_CACHE_TTL_MS,
    });
    console.log(`Created auto-report issue #${created.number} for fp=${fp}`);
    return json(
      {
        ok: true,
        duplicate: false,
        issue_number: created.number,
        issue_url: created.html_url,
        attachment_uploaded: Boolean(attachmentInfo),
      },
      201
    );
  },
};
