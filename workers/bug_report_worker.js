/**
 * Cloudflare Worker: anonymous bug-report & feedback proxy -> GitHub Issues with deduplication.
 *
 * Preferred Auth (GitHub App Bot — posts as `<app>[bot]`, triggers owner emails, never expires):
 *   GITHUB_APP_ID, GITHUB_APP_INSTALLATION_ID, GITHUB_APP_PRIVATE_KEY
 * Fallback Auth (Fine-grained PAT):
 *   GITHUB_TOKEN
 * Vars:
 *   GITHUB_REPO (optional, defaults to "tomermayost/pdf2musescore")
 *   REPORT_RATE_LIMITER (optional Cloudflare [[ratelimits]] binding)
 */

const RATE_WINDOW_MS = 10 * 60 * 1000;
const RATE_MAX_REQ = 5;
const FP_CACHE_TTL_MS = 2 * 60 * 1000;
const TOKEN_REFRESH_MARGIN_MS = 5 * 60 * 1000;
const DEFAULT_TOKEN_TTL_MS = 50 * 60 * 1000;
const MAX_BODY_BYTES = 65_536;
const MIN_FEEDBACK_NOTE_CHARS = 10;

const ipHits = new Map();
const recentFpCache = new Map();
const textEncoder = new TextEncoder();
let cachedAppToken = null;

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

export async function resolveGitHubToken(env) {
  if (env?.GITHUB_APP_ID && env?.GITHUB_APP_INSTALLATION_ID && env?.GITHUB_APP_PRIVATE_KEY) {
    const appId = String(env.GITHUB_APP_ID).trim();
    const installationId = String(env.GITHUB_APP_INSTALLATION_ID).trim();
    const cacheKey = `${appId}|${installationId}`;
    if (
      cachedAppToken &&
      cachedAppToken.cacheKey === cacheKey &&
      Date.now() + TOKEN_REFRESH_MARGIN_MS < cachedAppToken.expiresAt
    ) {
      return cachedAppToken.token;
    }

    const jwt = await createGitHubAppJwt(appId, env.GITHUB_APP_PRIVATE_KEY);
    const res = await ghFetch(
      `https://api.github.com/app/installations/${encodeURIComponent(installationId)}/access_tokens`,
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
    cachedAppToken = { token: data.token, expiresAt, cacheKey };
    console.log(`Minted GitHub App installation token (installation=${installationId})`);
    return data.token;
  }
  if (env?.GITHUB_TOKEN) {
    return env.GITHUB_TOKEN;
  }
  return null;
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
  cachedAppToken = null;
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

async function postDuplicateComment(repo, issueNumber, payload, token) {
  const ver = String(payload.app_version || "unknown").slice(0, 32);
  const osInfo = String(payload.os || "Windows").slice(0, 80);
  const note = String(payload.user_note || "").trim().slice(0, 500);
  const quoted = formatMarkdownQuote(note);
  const comment = `+1 occurrence (v${ver}, ${osInfo})${quoted ? `\n\n${quoted}` : ""}`;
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

    const raw = await request.text();
    if (textEncoder.encode(raw).length > MAX_BODY_BYTES) {
      return json({ error: "Payload too large" }, 413);
    }

    let payload;
    try {
      payload = JSON.parse(raw);
    } catch {
      return json({ error: "Invalid JSON" }, 400);
    }

    const kind = payload?.kind === "feedback" ? "feedback" : "auto-report";
    const title = String(payload?.title || "").trim().slice(0, 180);
    const body = String(payload?.body || "").trim().slice(0, 30_000);
    const repo = String(env.GITHUB_REPO || "tomermayost/pdf2musescore").trim();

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

    let token;
    try {
      token = await resolveGitHubToken(env);
    } catch (err) {
      console.error(`GitHub authentication error (${authMode}):`, err?.message || err);
      return json({ error: "GitHub App authentication failed" }, 502);
    }

    if (kind === "feedback") {
      console.log(`Creating feedback issue in ${repo} (auth=${authMode})`);
      const createRes = await ghFetch(`https://api.github.com/repos/${repo}/issues`, token, {
        method: "POST",
        body: JSON.stringify({ title, body, labels: ["user-feedback"] }),
      });
      if (!createRes.ok) {
        console.error(`GitHub issue creation failed for feedback: ${createRes.status}`);
        return json({ error: `GitHub API error (${createRes.status})` }, 502);
      }
      const created = await createRes.json();
      console.log(`Created feedback issue #${created.number}`);
      return json({ ok: true, duplicate: false, issue_number: created.number, issue_url: created.html_url }, 201);
    }

    const fp = String(payload.fingerprint).trim();
    const cacheKey = `${repo}|${fp}`;
    const cached = getCachedIssue(cacheKey);
    if (cached) {
      console.log(`Dedup cache hit for fp=${fp} -> #${cached.number}`);
      const commentAdded = await postDuplicateComment(repo, cached.number, payload, token);
      return json(
        {
          ok: true,
          duplicate: true,
          issue_number: cached.number,
          issue_url: cached.html_url,
          comment_added: commentAdded,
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
      const commentAdded = await postDuplicateComment(repo, existing.number, payload, token);
      return json(
        {
          ok: true,
          duplicate: true,
          issue_number: existing.number,
          issue_url: existing.html_url,
          comment_added: commentAdded,
        },
        200
      );
    }

    const finalBody = body.includes(`fp:${fp}`) ? body : `${body}\n\n<!-- fp:${fp} -->`;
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
    return json({ ok: true, duplicate: false, issue_number: created.number, issue_url: created.html_url }, 201);
  },
};
