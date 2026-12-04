import test from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";

import worker, {
  checkRateLimit,
  createGitHubAppJwt,
  formatMarkdownQuote,
  getAuthMode,
  resetWorkerStateForTests,
} from "./bug_report_worker.js";

const ENV = {
  GITHUB_TOKEN: "ghp_test_token_123",
  GITHUB_REPO: "tomermayost/pdf2musescore",
};

function makeReq(method, path = "/", bodyObj = undefined, ip = "198.51.100.10") {
  const init = {
    method,
    headers: { "CF-Connecting-IP": ip },
  };
  if (bodyObj !== undefined) {
    init.body = typeof bodyObj === "string" ? bodyObj : JSON.stringify(bodyObj);
    init.headers["Content-Type"] = "application/json";
  }
  return new Request(`https://worker.example${path}`, init);
}

test("GET /health returns 200 with auth_mode and non-POST elsewhere returns 405", async () => {
  resetWorkerStateForTests();
  const healthRes = await worker.fetch(makeReq("GET", "/health"), ENV);
  assert.equal(healthRes.status, 200);
  assert.deepEqual(await healthRes.json(), {
    ok: true,
    service: "pdf2musescore-bug-report",
    auth_mode: "pat",
  });

  assert.equal(getAuthMode({}), "unconfigured");
  assert.equal(
    getAuthMode({
      GITHUB_APP_ID: "1",
      GITHUB_APP_INSTALLATION_ID: "2",
      GITHUB_APP_PRIVATE_KEY: "pem",
    }),
    "github-app"
  );

  const badMethod = await worker.fetch(makeReq("GET", "/"), ENV);
  assert.equal(badMethod.status, 405);
});

test("rejects missing token, invalid JSON, oversized UTF-8 payload, and invalid fingerprint", async () => {
  resetWorkerStateForTests();

  const noToken = await worker.fetch(makeReq("POST", "/", {}), {});
  assert.equal(noToken.status, 500);

  const badJson = await worker.fetch(makeReq("POST", "/", "{not json", "198.51.100.11"), ENV);
  assert.equal(badJson.status, 400);

  const bigMultibyte = JSON.stringify({
    fingerprint: "abcdef1234567890",
    title: "Big",
    body: "א".repeat(40_000),
  });
  const tooBig = await worker.fetch(makeReq("POST", "/", bigMultibyte, "198.51.100.12"), ENV);
  assert.equal(tooBig.status, 413);

  const badFp = await worker.fetch(
    makeReq("POST", "/", { fingerprint: "not-hex!", title: "T", body: "B" }, "198.51.100.13"),
    ENV
  );
  assert.equal(badFp.status, 400);
});

test("creates auto-report issue, caches fingerprint, and deduplicates with multiline quote", async () => {
  resetWorkerStateForTests();
  const origFetch = globalThis.fetch;
  const ghCalls = [];
  let issueCreated = false;

  globalThis.fetch = async (url, init = {}) => {
    ghCalls.push({ url: String(url), method: init.method || "GET", body: init.body ? JSON.parse(init.body) : null });
    if (String(url).includes("/search/issues")) {
      return new Response(
        JSON.stringify({
          items: issueCreated ? [{ number: 101, html_url: "https://github.com/tomermayost/pdf2musescore/issues/101" }] : [],
        }),
        { status: 200 }
      );
    }
    if (String(url).includes("/issues?state=open") && (init.method || "GET") === "GET") {
      return new Response(JSON.stringify([]), { status: 200 });
    }
    if (String(url).endsWith("/issues") && init.method === "POST") {
      issueCreated = true;
      return new Response(
        JSON.stringify({ number: 101, html_url: "https://github.com/tomermayost/pdf2musescore/issues/101" }),
        { status: 201 }
      );
    }
    if (String(url).endsWith("/comments") && init.method === "POST") {
      return new Response(JSON.stringify({ id: 555 }), { status: 201 });
    }
    throw new Error(`Unexpected fetch: ${url}`);
  };

  try {
    const payload = {
      kind: "auto-report",
      fingerprint: "a1b2c3d4e5f60718",
      title: "[Auto-Report] ExportError at Saving (a1b2c3d4)",
      body: "### Summary\n- App 0.6.0",
      app_version: "0.6.0",
      os: "Windows-11",
      user_note: "Line 1\nLine 2",
    };

    const res1 = await worker.fetch(makeReq("POST", "/", payload, "198.51.100.20"), ENV);
    assert.equal(res1.status, 201);
    const json1 = await res1.json();
    assert.equal(json1.duplicate, false);
    assert.equal(json1.issue_number, 101);

    const createCall = ghCalls.find((c) => c.url.endsWith("/issues"));
    assert.deepEqual(createCall.body.labels, ["bug", "auto-report"]);
    assert.match(createCall.body.body, /<!-- fp:a1b2c3d4e5f60718 -->/);

    // Immediate second request hits recentFpCache without calling Search API again
    const countBefore = ghCalls.length;
    const res2 = await worker.fetch(makeReq("POST", "/", payload, "198.51.100.21"), ENV);
    assert.equal(res2.status, 200);
    const json2 = await res2.json();
    assert.equal(json2.duplicate, true);
    assert.equal(json2.comment_added, true);
    const newCalls = ghCalls.slice(countBefore);
    assert.equal(newCalls.some((c) => c.url.includes("/search/issues")), false);
    const commentCall = newCalls.find((c) => c.url.endsWith("/comments"));
    assert.match(commentCall.body.body, /> Line 1\n> Line 2/);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("deduplicates via Search API when cache is empty", async () => {
  resetWorkerStateForTests();
  const origFetch = globalThis.fetch;
  const ghCalls = [];

  globalThis.fetch = async (url, init = {}) => {
    ghCalls.push({ url: String(url), method: init.method || "GET", body: init.body ? JSON.parse(init.body) : null });
    if (String(url).includes("/search/issues")) {
      return new Response(
        JSON.stringify({
          items: [{ number: 77, html_url: "https://github.com/tomermayost/pdf2musescore/issues/77" }],
        }),
        { status: 200 }
      );
    }
    if (String(url).endsWith("/comments")) {
      return new Response(JSON.stringify({ id: 1 }), { status: 201 });
    }
    throw new Error(`Unexpected fetch: ${url}`);
  };

  try {
    const res = await worker.fetch(
      makeReq(
        "POST",
        "/",
        {
          fingerprint: "deadbeef12345678",
          title: "[Auto-Report] OmrError",
          body: "body <!-- fp:deadbeef12345678 -->",
          app_version: "0.6.0",
          os: "Windows-10",
        },
        "198.51.100.30"
      ),
      ENV
    );
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.duplicate, true);
    assert.equal(body.issue_number, 77);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("handles feedback kind without dedup and validates user_note", async () => {
  resetWorkerStateForTests();
  const origFetch = globalThis.fetch;
  const ghCalls = [];

  globalThis.fetch = async (url, init = {}) => {
    ghCalls.push({ url: String(url), method: init.method || "GET", body: init.body ? JSON.parse(init.body) : null });
    return new Response(
      JSON.stringify({ number: 202, html_url: "https://github.com/tomermayost/pdf2musescore/issues/202" }),
      { status: 201 }
    );
  };

  try {
    const emptyNote = await worker.fetch(
      makeReq("POST", "/", { kind: "feedback", title: "[Feedback]", body: "Summary", user_note: "   " }, "198.51.100.40"),
      ENV
    );
    assert.equal(emptyNote.status, 400);

    const shortNote = await worker.fetch(
      makeReq(
        "POST",
        "/",
        { kind: "feedback", title: "[Feedback]", body: "Summary", user_note: "too short" },
        "198.51.100.42"
      ),
      ENV
    );
    assert.equal(shortNote.status, 400);
    const shortBody = await shortNote.json();
    assert.match(shortBody.error, /at least 10 characters/);

    const okFb = await worker.fetch(
      makeReq(
        "POST",
        "/",
        {
          kind: "feedback",
          fingerprint: "1111222233334444",
          title: "[Feedback] Great app, minor spacing bug",
          body: "### Summary\n...",
          user_note: "Great app, minor spacing bug",
        },
        "198.51.100.41"
      ),
      ENV
    );
    assert.equal(okFb.status, 201);
    assert.equal(ghCalls.length, 1);
    assert.deepEqual(ghCalls[0].body.labels, ["user-feedback"]);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("enforces per-IP rate limit and maps upstream GitHub errors to 502", async () => {
  resetWorkerStateForTests();
  for (let i = 0; i < 5; i += 1) {
    assert.equal(checkRateLimit("203.0.113.5", 1000), true);
  }
  assert.equal(checkRateLimit("203.0.113.5", 1000), false);
  assert.equal(formatMarkdownQuote("a\n\nb"), "> a\n>\n> b");

  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    if (String(url).includes("/search/issues")) {
      return new Response(JSON.stringify({ items: [] }), { status: 200 });
    }
    if (String(url).includes("/issues?state=open") && (init.method || "GET") === "GET") {
      return new Response(JSON.stringify([]), { status: 200 });
    }
    return new Response("Internal Server Error", { status: 500 });
  };
  try {
    const res = await worker.fetch(
      makeReq(
        "POST",
        "/",
        { fingerprint: "0123456789abcdef", title: "T", body: "B" },
        "203.0.113.99"
      ),
      ENV
    );
    assert.equal(res.status, 502);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("falls back to strongly-consistent open issues list when Search API has indexing lag", async () => {
  resetWorkerStateForTests();
  const origFetch = globalThis.fetch;
  const ghCalls = [];

  globalThis.fetch = async (url, init = {}) => {
    ghCalls.push({ url: String(url), method: init.method || "GET", body: init.body ? JSON.parse(init.body) : null });
    if (String(url).includes("/search/issues")) {
      return new Response(JSON.stringify({ items: [] }), { status: 200 });
    }
    if (String(url).includes("/issues?state=open") && (init.method || "GET") === "GET") {
      return new Response(
        JSON.stringify([
          {
            number: 88,
            html_url: "https://github.com/tomermayost/pdf2musescore/issues/88",
            body: "### Summary\n<!-- fp:feedface12345678 -->",
          },
        ]),
        { status: 200 }
      );
    }
    if (String(url).endsWith("/comments") && init.method === "POST") {
      return new Response(JSON.stringify({ id: 2 }), { status: 201 });
    }
    throw new Error(`Unexpected fetch: ${url}`);
  };

  try {
    const res = await worker.fetch(
      makeReq(
        "POST",
        "/",
        {
          fingerprint: "feedface12345678",
          title: "[Auto-Report] OmrError",
          body: "body <!-- fp:feedface12345678 -->",
          app_version: "0.6.0",
          os: "Windows-11",
          user_note: "Hit same crash",
        },
        "203.0.113.100"
      ),
      ENV
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("enforces native Cloudflare REPORT_RATE_LIMITER binding when present", async () => {
  resetWorkerStateForTests();
  const calls = [];
  const limitedEnv = {
    ...ENV,
    REPORT_RATE_LIMITER: {
      limit: async ({ key }) => {
        calls.push(key);
        return { success: false };
      },
    },
  };
  const res = await worker.fetch(
    makeReq("POST", "/", { fingerprint: "0123456789abcdef", title: "T", body: "B" }, "203.0.113.77"),
    limitedEnv
  );
  assert.equal(res.status, 429);
  assert.deepEqual(calls, ["203.0.113.77"]);
});

test("signs verifiable RS256 GitHub App JWTs from both PKCS#1 and PKCS#8 PEM keys", async () => {
  const { publicKey, privateKey } = crypto.generateKeyPairSync("rsa", { modulusLength: 2048 });
  const pkcs1Pem = privateKey.export({ type: "pkcs1", format: "pem" });
  const pkcs8Pem = privateKey.export({ type: "pkcs8", format: "pem" });
  // Simulate escaped \n as commonly pasted into secrets
  const escapedPkcs1 = String(pkcs1Pem).replace(/\r?\n/g, "\\n");

  for (const pem of [escapedPkcs1, String(pkcs8Pem)]) {
    const jwt = await createGitHubAppJwt("987654", pem, 1_700_000_000);
    const parts = jwt.split(".");
    assert.equal(parts.length, 3);
    const header = JSON.parse(Buffer.from(parts[0], "base64url").toString("utf8"));
    const claims = JSON.parse(Buffer.from(parts[1], "base64url").toString("utf8"));
    assert.deepEqual(header, { alg: "RS256", typ: "JWT" });
    assert.equal(claims.iss, "987654");
    assert.equal(claims.iat, 1_700_000_000 - 60);
    assert.equal(claims.exp, 1_700_000_000 + 540);

    const verified = crypto.verify(
      "RSA-SHA256",
      Buffer.from(`${parts[0]}.${parts[1]}`),
      publicKey,
      Buffer.from(parts[2], "base64url")
    );
    assert.equal(verified, true);
  }
});

test("exchanges GitHub App JWT for installation token once, caches it, and creates issue as bot", async () => {
  resetWorkerStateForTests();
  const { privateKey } = crypto.generateKeyPairSync("rsa", { modulusLength: 2048 });
  const pkcs1Pem = String(privateKey.export({ type: "pkcs1", format: "pem" }));
  const appEnv = {
    GITHUB_APP_ID: "555111",
    GITHUB_APP_INSTALLATION_ID: "777222",
    GITHUB_APP_PRIVATE_KEY: pkcs1Pem,
    GITHUB_REPO: "tomermayost/pdf2musescore",
  };

  const origFetch = globalThis.fetch;
  const ghCalls = [];
  let issueNum = 300;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    ghCalls.push({ url: u, method: init.method || "GET", auth: init.headers?.Authorization || "" });
    if (u.endsWith("/app/installations/777222/access_tokens") && init.method === "POST") {
      return new Response(
        JSON.stringify({
          token: "ghs_installation_token_xyz",
          expires_at: new Date(Date.now() + 3600 * 1000).toISOString(),
        }),
        { status: 201 }
      );
    }
    if (u.endsWith("/issues") && init.method === "POST") {
      issueNum += 1;
      return new Response(
        JSON.stringify({ number: issueNum, html_url: `https://github.com/tomermayost/pdf2musescore/issues/${issueNum}` }),
        { status: 201 }
      );
    }
    throw new Error(`Unexpected fetch: ${u}`);
  };

  try {
    const fbPayload = {
      kind: "feedback",
      title: "[Feedback] Bot test",
      body: "### Summary\n...",
      user_note: "Nice app, works great!",
    };
    const r1 = await worker.fetch(makeReq("POST", "/", fbPayload, "198.51.100.81"), appEnv);
    assert.equal(r1.status, 201);
    const r2 = await worker.fetch(makeReq("POST", "/", fbPayload, "198.51.100.82"), appEnv);
    assert.equal(r2.status, 201);

    const tokenCalls = ghCalls.filter((c) => c.url.includes("/access_tokens"));
    assert.equal(tokenCalls.length, 1);
    assert.match(tokenCalls[0].auth, /^Bearer [A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/);

    const issueCalls = ghCalls.filter((c) => c.url.endsWith("/issues"));
    assert.equal(issueCalls.length, 2);
    assert.equal(issueCalls[0].auth, "Bearer ghs_installation_token_xyz");
    assert.equal(issueCalls[1].auth, "Bearer ghs_installation_token_xyz");
  } finally {
    globalThis.fetch = origFetch;
  }
});
