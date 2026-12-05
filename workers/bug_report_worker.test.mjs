import test from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";

import worker, {
  checkRateLimit,
  createGitHubAppJwt,
  detectAllowedAttachmentType,
  formatByteSize,
  formatMarkdownQuote,
  getAuthMode,
  getTriageAuthMode,
  resetWorkerStateForTests,
  sanitizeInlineMarkdown,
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
    triage_auth_mode: "unconfigured",
  });
  assert.equal(getTriageAuthMode({}), "unconfigured");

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
          app_version: "0.6.0\n## Injected\t`heading`",
          os: "Windows-10\r\n`extra`",
        },
        "198.51.100.30"
      ),
      ENV
    );
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.duplicate, true);
    assert.equal(body.issue_number, 77);
    const commentCall = ghCalls.find((c) => c.url.endsWith("/comments"));
    assert.ok(commentCall);
    assert.equal(commentCall.body.body, "+1 occurrence (v0.6.0 ## Injected heading, Windows-10 extra)");
    assert.equal(sanitizeInlineMarkdown("  a\nb\t`c`  ", 10), "a b c");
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

test("detectAllowedAttachmentType validates magic bytes and formatByteSize formats units", () => {
  assert.deepEqual(detectAllowedAttachmentType(new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d, 0x31])), {
    ext: ".pdf",
    contentType: "application/pdf",
  });
  assert.deepEqual(
    detectAllowedAttachmentType(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])),
    { ext: ".png", contentType: "image/png" }
  );
  assert.deepEqual(detectAllowedAttachmentType(new Uint8Array([0xff, 0xd8, 0xff, 0xe0])), {
    ext: ".jpg",
    contentType: "image/jpeg",
  });
  assert.deepEqual(
    detectAllowedAttachmentType(
      new Uint8Array([0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50])
    ),
    { ext: ".webp", contentType: "image/webp" }
  );
  assert.deepEqual(detectAllowedAttachmentType(new Uint8Array([0x42, 0x4d, 0x00])), {
    ext: ".bmp",
    contentType: "image/bmp",
  });
  assert.deepEqual(detectAllowedAttachmentType(new Uint8Array([0x49, 0x49, 0x2a, 0x00])), {
    ext: ".tif",
    contentType: "image/tiff",
  });
  assert.deepEqual(detectAllowedAttachmentType(new Uint8Array([0x4d, 0x4d, 0x00, 0x2a])), {
    ext: ".tif",
    contentType: "image/tiff",
  });
  assert.equal(detectAllowedAttachmentType(new TextEncoder().encode("not a pdf")), null);
  assert.equal(detectAllowedAttachmentType(new Uint8Array([0x4d, 0x5a])), null);

  assert.equal(formatByteSize(512), "512 B");
  assert.equal(formatByteSize(2048), "2.0 KB");
  assert.equal(formatByteSize(1572864), "1.5 MB");
});

test("multipart upload stores private triage asset, cleans >14d draft releases, links issue and +1 comment", async () => {
  resetWorkerStateForTests();
  const { privateKey } = crypto.generateKeyPairSync("rsa", { modulusLength: 2048 });
  const pkcs8Pem = privateKey.export({ type: "pkcs8", format: "pem" }).toString();
  const fullEnv = {
    GITHUB_APP_ID: "111",
    GITHUB_APP_INSTALLATION_ID: "222",
    GITHUB_APP_PRIVATE_KEY: pkcs8Pem,
    GITHUB_REPO: "tomermayost/pdf2musescore",
    TRIAGE_GITHUB_APP_ID: "333",
    TRIAGE_GITHUB_APP_INSTALLATION_ID: "444",
    TRIAGE_GITHUB_APP_PRIVATE_KEY: pkcs8Pem,
    TRIAGE_GITHUB_REPO: "tomermayost/pdf2musescore-triage",
  };
  assert.equal(getTriageAuthMode(fullEnv), "github-app");

  const calls = [];
  const origFetch = globalThis.fetch;
  let createdRelease = false;
  let issueNum = 400;

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const method = (init.method || "GET").toUpperCase();
    calls.push({ url: u, method, body: init.body, headers: init.headers });
    if (u.includes("/installations/222/access_tokens")) {
      return new Response(JSON.stringify({ token: "ghs_public_tok", expires_at: new Date(Date.now() + 3e6).toISOString() }), { status: 201 });
    }
    if (u.includes("/installations/444/access_tokens")) {
      return new Response(JSON.stringify({ token: "ghs_triage_tok", expires_at: new Date(Date.now() + 3e6).toISOString() }), { status: 201 });
    }
    if (u.includes("/pdf2musescore-triage/releases?per_page=50")) {
      const releases = [
        { id: 10, draft: true, name: "triage-2020-01-01", tag_name: "triage-2020-01-01" },
      ];
      if (createdRelease) {
        releases.push({
          id: 77,
          draft: true,
          name: `triage-${new Date().toISOString().slice(0, 10)}`,
          html_url: "https://github.com/tomermayost/pdf2musescore-triage/releases/tag/untagged-77",
        });
      }
      return new Response(JSON.stringify(releases), { status: 200 });
    }
    if (u.endsWith("/pdf2musescore-triage/releases") && method === "POST") {
      createdRelease = true;
      return new Response(
        JSON.stringify({
          id: 77,
          draft: true,
          html_url: "https://github.com/tomermayost/pdf2musescore-triage/releases/tag/untagged-77",
        }),
        { status: 201 }
      );
    }
    if (u.includes("uploads.github.com/repos/tomermayost/pdf2musescore-triage/releases/77/assets")) {
      return new Response(JSON.stringify({ id: 901 }), { status: 201 });
    }
    if (u.endsWith("/pdf2musescore-triage/releases/10") && method === "DELETE") {
      return new Response(null, { status: 204 });
    }
    if (u.includes("/search/issues")) {
      return new Response(JSON.stringify({ items: [] }), { status: 200 });
    }
    if (u.includes("/pdf2musescore/issues?") && method === "GET") {
      return new Response(JSON.stringify([]), { status: 200 });
    }
    if (u.endsWith("/pdf2musescore/issues") && method === "POST") {
      issueNum += 1;
      return new Response(
        JSON.stringify({ number: issueNum, html_url: `https://github.com/tomermayost/pdf2musescore/issues/${issueNum}` }),
        { status: 201 }
      );
    }
    if (u.includes("/pdf2musescore/issues/") && u.endsWith("/comments") && method === "POST") {
      return new Response(JSON.stringify({ id: 55 }), { status: 201 });
    }
    throw new Error(`Unexpected fetch: ${method} ${u}`);
  };

  try {
    // 1. Auto-report with PDF attachment creates release, deletes expired release, uploads UUID asset, creates issue
    const fd1 = new FormData();
    fd1.append(
      "payload",
      JSON.stringify({
        kind: "auto-report",
        fingerprint: "abcdef0123456789",
        title: "[Auto-Report] OmrError",
        body: "### Summary\nBad measure\n\n<!-- fp:abcdef0123456789 -->",
      })
    );
    const pdfBytes = new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d, 0x31, 0x2e, 0x34]);
    fd1.append("file", new File([pdfBytes], "private_student_name.pdf", { type: "application/pdf" }));

    const res1 = await worker.fetch(
      new Request("https://worker.example/", {
        method: "POST",
        headers: { "CF-Connecting-IP": "198.51.100.91" },
        body: fd1,
      }),
      fullEnv
    );
    assert.equal(res1.status, 201);
    const json1 = await res1.json();
    assert.equal(json1.attachment_uploaded, true);
    assert.equal(json1.issue_number, 401);

    const uploadCall1 = calls.find((c) => c.url.includes("uploads.github.com"));
    assert.ok(uploadCall1);
    assert.ok(!uploadCall1.url.includes("private_student_name"));
    assert.match(uploadCall1.url, /name=[0-9a-f-]+\.pdf/i);
    assert.equal(uploadCall1.headers.Authorization, "Bearer ghs_triage_tok");

    const delCall = calls.find((c) => c.method === "DELETE" && c.url.endsWith("/releases/10"));
    assert.ok(delCall);

    const issueCreate = calls.find((c) => c.method === "POST" && c.url.endsWith("/pdf2musescore/issues"));
    const issueBody = JSON.parse(issueCreate.body).body;
    assert.match(issueBody, /### Private Debug Attachment/);
    assert.match(issueBody, /pdf2musescore-triage/);
    assert.ok(!issueBody.includes("private_student_name"));

    // 2. Duplicate auto-report with PNG attachment posts +1 comment mentioning attachment without leaking filename
    const fd2 = new FormData();
    fd2.append(
      "payload",
      JSON.stringify({
        kind: "auto-report",
        fingerprint: "abcdef0123456789",
        title: "[Auto-Report] OmrError",
        body: "### Summary\nBad measure",
      })
    );
    fd2.append(
      "file",
      new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])], "scan.png", { type: "image/png" })
    );
    const res2 = await worker.fetch(
      new Request("https://worker.example/", {
        method: "POST",
        headers: { "CF-Connecting-IP": "198.51.100.92" },
        body: fd2,
      }),
      fullEnv
    );
    assert.equal(res2.status, 200);
    const json2 = await res2.json();
    assert.equal(json2.duplicate, true);
    assert.equal(json2.attachment_uploaded, true);
    const commentCall = calls.find((c) => c.url.endsWith("/issues/401/comments"));
    assert.match(JSON.parse(commentCall.body).body, /Private debug attachment:/);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("multipart rejects short feedback before upload, bad magic bytes, oversized >10MB, empty, and unconfigured triage", async () => {
  resetWorkerStateForTests();
  const envWithTriage = {
    GITHUB_TOKEN: "ghp_pub",
    TRIAGE_GITHUB_TOKEN: "ghp_triage",
  };
  let fetchCalled = false;
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    fetchCalled = true;
    throw new Error("Should not hit network");
  };

  try {
    // 1. Short feedback rejected BEFORE checking/uploading file
    const fdShort = new FormData();
    fdShort.append(
      "payload",
      JSON.stringify({ kind: "feedback", title: "[Feedback]", body: "Body", user_note: "short" })
    );
    fdShort.append("file", new File([new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d])], "a.pdf"));
    const rShort = await worker.fetch(
      new Request("https://worker.example/", { method: "POST", headers: { "CF-Connecting-IP": "198.51.100.93" }, body: fdShort }),
      envWithTriage
    );
    assert.equal(rShort.status, 400);
    assert.equal(fetchCalled, false);

    // 2. Disallowed file magic bytes -> 400
    const fdBadType = new FormData();
    fdBadType.append(
      "payload",
      JSON.stringify({ kind: "feedback", title: "[Feedback] Test issue", body: "Summary", user_note: "This is long enough" })
    );
    fdBadType.append("file", new File([new TextEncoder().encode("MZ_executable")], "bad.pdf"));
    const rBadType = await worker.fetch(
      new Request("https://worker.example/", { method: "POST", headers: { "CF-Connecting-IP": "198.51.100.94" }, body: fdBadType }),
      envWithTriage
    );
    assert.equal(rBadType.status, 400);

    // 3. Empty file -> 400
    const fdEmpty = new FormData();
    fdEmpty.append(
      "payload",
      JSON.stringify({ kind: "feedback", title: "[Feedback] Empty file", body: "Summary", user_note: "This is long enough" })
    );
    fdEmpty.append("file", new File([], "empty.pdf"));
    const rEmpty = await worker.fetch(
      new Request("https://worker.example/", { method: "POST", headers: { "CF-Connecting-IP": "198.51.100.95" }, body: fdEmpty }),
      envWithTriage
    );
    assert.equal(rEmpty.status, 400);

    // 4. Oversized (> 10 MB) -> 413
    const fdBig = new FormData();
    fdBig.append(
      "payload",
      JSON.stringify({ kind: "feedback", title: "[Feedback] Big file", body: "Summary", user_note: "This is long enough" })
    );
    fdBig.append("file", new File([new Uint8Array(10 * 1024 * 1024 + 1)], "huge.pdf"));
    const rBig = await worker.fetch(
      new Request("https://worker.example/", { method: "POST", headers: { "CF-Connecting-IP": "198.51.100.96" }, body: fdBig }),
      envWithTriage
    );
    assert.equal(rBig.status, 413);

    // 5. Unconfigured triage auth returns 503
    const fdNoVault = new FormData();
    fdNoVault.append(
      "payload",
      JSON.stringify({ kind: "feedback", title: "[Feedback] Vault missing", body: "Summary", user_note: "This is long enough" })
    );
    fdNoVault.append("file", new File([new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d])], "ok.pdf"));
    const rNoVault = await worker.fetch(
      new Request("https://worker.example/", { method: "POST", headers: { "CF-Connecting-IP": "198.51.100.97" }, body: fdNoVault }),
      ENV
    );
    assert.equal(rNoVault.status, 503);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("multipart triage upload error returns generic 502 without leaking upstream details", async () => {
  resetWorkerStateForTests();
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => new Response("internal upstream stack trace secret", { status: 500 });
  try {
    const fd = new FormData();
    fd.append(
      "payload",
      JSON.stringify({ kind: "feedback", title: "[Feedback] Upload err", body: "Summary", user_note: "This is long enough" })
    );
    fd.append("file", new File([new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d])], "ok.pdf"));
    const res = await worker.fetch(
      new Request("https://worker.example/", { method: "POST", headers: { "CF-Connecting-IP": "198.51.100.98" }, body: fd }),
      { ...ENV, TRIAGE_GITHUB_TOKEN: "ghp_triage", TRIAGE_GITHUB_REPO: "tomermayost/pdf2musescore-triage" }
    );
    assert.equal(res.status, 502);
    const data = await res.json();
    assert.equal(data.error, "Private attachment upload failed");
  } finally {
    globalThis.fetch = origFetch;
  }
});
