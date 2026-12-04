/**
 * Cloudflare Worker: anonymous bug-report & feedback proxy -> GitHub Issues with deduplication.
 * Secrets: GITHUB_TOKEN (fine-grained PAT with Issues: Read & Write on target repo).
 * Vars:    GITHUB_REPO (optional, defaults to "tomermayost/pdf2musescore").
 */

const RATE_WINDOW_MS = 10 * 60 * 1000;
const RATE_MAX_REQ = 5;
const FP_CACHE_TTL_MS = 2 * 60 * 1000;
const MAX_BODY_BYTES = 65_536;

const ipHits = new Map();
const recentFpCache = new Map();
const textEncoder = new TextEncoder();

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });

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
      "User-Agent": "pdf2musescore-bug-worker/1.1",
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
      return json({ ok: true, service: "pdf2musescore-bug-report" }, 200);
    }
    if (request.method !== "POST") {
      return json({ error: "Method not allowed" }, 405);
    }
    if (!env?.GITHUB_TOKEN) {
      console.error("Missing GITHUB_TOKEN Worker secret");
      return json({ error: "Server misconfigured" }, 500);
    }

    const ip = request.headers.get("CF-Connecting-IP") || "unknown";
    if (!checkRateLimit(ip)) {
      console.warn("Rate limit exceeded");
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
      if (!title || !body) {
        return json({ error: "Missing title or body" }, 400);
      }
      console.log(`Creating feedback issue in ${repo}`);
      const createRes = await ghFetch(`https://api.github.com/repos/${repo}/issues`, env.GITHUB_TOKEN, {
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

    const fp = String(payload?.fingerprint || "").trim();
    if (!/^[a-f0-9]{8,64}$/i.test(fp) || !title || !body) {
      return json({ error: "Missing or invalid fingerprint, title, or body" }, 400);
    }

    const cacheKey = `${repo}|${fp}`;
    const cached = getCachedIssue(cacheKey);
    if (cached) {
      console.log(`Dedup cache hit for fp=${fp} -> #${cached.number}`);
      const commentAdded = await postDuplicateComment(repo, cached.number, payload, env.GITHUB_TOKEN);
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

    const found = await findExistingOpenIssue(repo, fp, env.GITHUB_TOKEN);
    if (found?.issue?.number) {
      const existing = found.issue;
      console.log(`${found.source} dedup hit for fp=${fp} -> #${existing.number}`);
      recentFpCache.set(cacheKey, {
        number: existing.number,
        html_url: existing.html_url,
        expiresAt: Date.now() + FP_CACHE_TTL_MS,
      });
      const commentAdded = await postDuplicateComment(repo, existing.number, payload, env.GITHUB_TOKEN);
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
    const createRes = await ghFetch(`https://api.github.com/repos/${repo}/issues`, env.GITHUB_TOKEN, {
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
