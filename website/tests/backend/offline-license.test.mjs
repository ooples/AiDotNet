// Contract tests for admin-issue-offline-license: admin authorization, input validation, license
// eligibility, the signed aidn2 token (format the SDK's AsymmetricLicenseVerifier accepts), audit
// recording, and that the token never reaches a log.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runInNewContext } from 'node:vm';
import { webcrypto, createHash } from 'node:crypto';
import ts from 'typescript';

const LICENSE_ID = '11111111-2222-4333-8444-555555555555';
const MACHINE = 'ab'.repeat(32);
const DAY = 86400;

function loadHandler(dependencies, entry = '../../supabase/functions/admin-issue-offline-license/index.ts') {
  let handler;
  const cache = new Map();
  function load(path) {
    if (cache.has(path)) return cache.get(path);
    const exports = {};
    cache.set(path, exports);
    const code = ts.transpileModule(readFileSync(path, 'utf8'), {
      compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true },
    }).outputText;
    runInNewContext(code, {
      exports, Request, Response, Headers, URL, crypto: webcrypto, TextEncoder, TextDecoder, Uint8Array, atob, btoa,
      Date, Deno: { env: { get: (key) => dependencies.env[key] } }, console: dependencies.console,
      fetch: () => { throw new Error('Unexpected network access'); },
      require(id) {
        if (id.includes('deno.land')) return { serve: (fn) => { handler = fn; } };
        if (id.includes('supabase-js')) return { createClient: dependencies.createClient };
        if (id.startsWith('.')) return load(resolve(dirname(path), id));
        throw new Error(`Unexpected dependency: ${id}`);
      },
    }, { filename: path });
    return exports;
  }
  load(fileURLToPath(new URL(entry, import.meta.url)));
  return handler;
}

async function testSigningKey() {
  const pair = await webcrypto.subtle.generateKey({ name: 'Ed25519' }, true, ['sign', 'verify']);
  const pkcs8 = Buffer.from(await webcrypto.subtle.exportKey('pkcs8', pair.privateKey)).toString('base64');
  return { pkcs8, publicKey: pair.publicKey };
}

const SNAPSHOT_IAT = 1_800_000_000;

function fixture({
  license, recordError, revokeError, signingKey, user = 'admin', modelKeys = new Map(),
  snapshot = { iat: SNAPSHOT_IAT, rjti: [], rkids: [] }, snapshotError, entry,
} = {}) {
  const logs = [];
  const capture = (...args) => logs.push(args.map((a) => (a instanceof Error ? a.message : typeof a === 'string' ? a : JSON.stringify(a))).join(' '));
  const recorded = [];
  const revoked = [];
  const row = license === null ? null : {
    id: LICENSE_ID, product: 'aidotnet', tier: 'enterprise', status: 'active', expires_at: null, ...license,
  };
  const createClient = (_url, key, options) => {
    if (key === 'anon') {
      const auth = options?.global?.headers?.Authorization ?? '';
      return {
        auth: {
          getUser: async (jwt) => (jwt === 'admin-jwt' || jwt === 'user-jwt'
            ? { data: { user: { id: jwt === 'admin-jwt' ? 'admin-user' : 'plain-user' } }, error: null }
            : { data: { user: null }, error: { message: 'bad jwt' } }),
        },
        rpc: async (name) => {
          assert.equal(name, 'is_admin');
          return { data: auth === 'Bearer admin-jwt', error: null };
        },
      };
    }
    assert.equal(key, 'service');
    return {
      from: (table) => {
        assert.equal(table, 'license_keys');
        let selected = row ? [row] : [];
        const q = {
          select: () => q,
          eq: (k, v) => { selected = selected.filter((r) => r[k] === v); return q; },
          maybeSingle: async () => ({ data: selected[0] ?? null, error: null }),
        };
        return q;
      },
      rpc: async (name, args) => {
        if (name === 'revocation_snapshot') {
          return snapshotError ? { data: null, error: snapshotError } : { data: snapshot, error: null };
        }
        if (name === 'offline_license_model_key') {
          // Mirrors the SQL: keep the first stored secret, else store the candidate.
          if (!modelKeys.has(args.p_license_key_id)) modelKeys.set(args.p_license_key_id, args.p_candidate);
          return { data: modelKeys.get(args.p_license_key_id), error: null };
        }
        if (name === 'revoke_offline_license_issuance') {
          revoked.push(args);
          return { data: null, error: revokeError ?? null };
        }
        assert.equal(name, 'record_offline_license_issuance');
        recorded.push(args);
        return { data: null, error: recordError ?? null };
      },
    };
  };
  const env = {
    SUPABASE_URL: 'https://fixture.invalid', SUPABASE_ANON_KEY: 'anon', SUPABASE_SERVICE_ROLE_KEY: 'service',
    AIDOTNET_LICENSE_KID: 'test-kid-offline',
  };
  if (signingKey) env.AIDOTNET_LICENSE_SIGNING_KEY_PKCS8 = signingKey.pkcs8;
  const handler = loadHandler({
    env, createClient, console: { log: capture, info: capture, warn: capture, error: capture, debug: capture },
  }, entry);
  const send = (body, auth = user === 'admin' ? 'Bearer admin-jwt' : user === 'plain' ? 'Bearer user-jwt' : user) =>
    handler(new Request('https://fixture.invalid/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(auth ? { Authorization: auth } : {}) },
      body: typeof body === 'string' ? body : JSON.stringify(body),
    }));
  return { send, recorded, revoked, logs, handler };
}

function b64urlDecode(s) {
  return Buffer.from(s.replace(/-/g, '+').replace(/_/g, '/'), 'base64');
}

async function verifyToken(token, publicKey) {
  const parts = token.split('.');
  assert.equal(parts.length, 3);
  assert.equal(parts[0], 'aidn2');
  const claimsBytes = b64urlDecode(parts[1]);
  const ok = await webcrypto.subtle.verify({ name: 'Ed25519' }, publicKey, b64urlDecode(parts[2]), claimsBytes);
  assert.equal(ok, true, 'Ed25519 signature must verify over the raw claims bytes');
  return JSON.parse(claimsBytes.toString('utf8'));
}

test('unauthenticated, invalid and non-admin callers are refused before any license work', async () => {
  const key = await testSigningKey();
  for (const [user, status] of [[null, 401], ['Bearer forged', 401], ['plain', 403]]) {
    const f = fixture({ signingKey: key, user });
    const res = await f.send({ license_id: LICENSE_ID, machine_id_hash: MACHINE });
    assert.equal(res.status, status);
    assert.equal(f.recorded.length, 0);
    assert.equal((await res.json()).license_file, undefined);
  }
});

test('a machine-bound one-year file is signed, recorded, and downloadable', async () => {
  const key = await testSigningKey();
  const f = fixture({ signingKey: key });
  const before = Math.floor(Date.now() / 1000);
  const res = await f.send({ license_id: LICENSE_ID, machine_id_hash: MACHINE.toUpperCase() });
  assert.equal(res.status, 200);
  assert.equal(res.headers.get('cache-control'), 'no-store');
  const body = await res.json();
  assert.equal(body.success, true);
  assert.equal(body.machine_bound, true);
  assert.equal(body.file_name, `aidotnet-license-${LICENSE_ID}.lic`);

  const lines = body.license_file.split('\n').filter((l) => l.length > 0);
  const tokenLines = lines.filter((l) => !l.startsWith('#'));
  assert.equal(tokenLines.length, 1, 'exactly one non-comment line: the token');
  const token = tokenLines[0];
  const claims = await verifyToken(token, key.publicKey);

  assert.equal(claims.sub, LICENSE_ID);
  assert.equal(claims.tier, 'enterprise');
  assert.equal(claims.kid, 'test-kid-offline');
  assert.equal(claims.alg, 'EdDSA');
  assert.equal(claims.mach, MACHINE);
  assert.ok(claims.caps.includes('offline'));
  assert.ok(claims.caps.includes('model:load'));
  assert.equal(claims.exp - claims.iat, 365 * DAY);
  assert.ok(claims.iat >= before);
  assert.equal(claims.jti, body.issuance_id);
  assert.match(claims.mk, /^[A-Za-z0-9_-]{43}$/, 'a 32-byte base64url model-key secret');

  assert.equal(f.recorded.length, 1);
  const rec = f.recorded[0];
  assert.equal(rec.p_id, body.issuance_id);
  assert.equal(rec.p_license_key_id, LICENSE_ID);
  assert.equal(rec.p_issued_by, 'admin-user');
  assert.equal(rec.p_machine_id_hash, MACHINE);
  assert.equal(rec.p_kid, 'test-kid-offline');
  assert.equal(rec.p_token_sha256, createHash('sha256').update(token).digest('hex'));
  assert.equal(new Date(rec.p_expires_at).getTime() / 1000, claims.exp);
  assert.ok(!JSON.stringify(rec).includes(token), 'the audit record never holds the token');
  assert.ok(!f.logs.some((l) => l.includes(token) || l.includes(token.split('.')[2])), 'the token is never logged');
  assert.ok(!f.logs.some((l) => l.includes(claims.mk)), 'the model-key secret is never logged');
  assert.ok(!JSON.stringify(rec).includes(claims.mk), 'the audit record never holds the model-key secret');
});

test('every file of a license carries the same model-key secret; another license gets its own', async () => {
  const key = await testSigningKey();
  const modelKeys = new Map();
  const mkOf = async (res) => {
    const body = await res.json();
    const token = body.license_file.split('\n').find((l) => l.startsWith('aidn2.'));
    return (await verifyToken(token, key.publicKey)).mk;
  };
  const first = await mkOf(await fixture({ signingKey: key, modelKeys }).send({ license_id: LICENSE_ID, machine_id_hash: MACHINE }));
  const renewal = await mkOf(await fixture({ signingKey: key, modelKeys }).send({ license_id: LICENSE_ID, machine_id_hash: MACHINE, expires_in_days: 30 }));
  assert.equal(renewal, first);

  // Another license, same shared store: it gets its own secret.
  const OTHER_ID = '7c0a3f52-1e2b-4c3d-9e8f-0a1b2c3d4e5f';
  const otherLicense = { id: OTHER_ID, product: 'aidotnet', tier: 'enterprise', status: 'active', expires_at: null };
  const other = await mkOf(await fixture({ signingKey: key, modelKeys, license: otherLicense })
    .send({ license_id: OTHER_ID, machine_id_hash: MACHINE }));
  assert.notEqual(other, first, 'each license has its own secret');
  assert.equal(modelKeys.size, 2);
});

test('an unbound file needs allow_unbound and carries no machine claim', async () => {
  const key = await testSigningKey();
  const refused = fixture({ signingKey: key });
  const r1 = await refused.send({ license_id: LICENSE_ID });
  assert.equal(r1.status, 400);
  assert.equal((await r1.json()).error, 'machine_binding_required');
  assert.equal(refused.recorded.length, 0);

  const f = fixture({ signingKey: key });
  const res = await f.send({ license_id: LICENSE_ID, allow_unbound: true, expires_in_days: 30 });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.machine_bound, false);
  const token = body.license_file.split('\n').find((l) => l.startsWith('aidn2.'));
  const claims = await verifyToken(token, key.publicKey);
  assert.equal(claims.mach, undefined);
  assert.equal(claims.exp - claims.iat, 30 * DAY);
  assert.equal(f.recorded[0].p_machine_id_hash, null);
});

test('malformed input is rejected without signing', async () => {
  const key = await testSigningKey();
  const cases = [
    ['{not json', 'invalid_json'],
    [[1, 2], 'invalid_body'],
    [{ license_id: 'not-a-uuid', machine_id_hash: MACHINE }, 'invalid_license_id'],
    [{ license_id: LICENSE_ID, machine_id_hash: 'xyz' }, 'invalid_machine_id_hash'],
    [{ license_id: LICENSE_ID, machine_id_hash: 42 }, 'invalid_machine_id_hash'],
    [{ license_id: LICENSE_ID, machine_id_hash: MACHINE, expires_in_days: 366 }, 'invalid_expiry'],
    [{ license_id: LICENSE_ID, machine_id_hash: MACHINE, expires_in_days: 0 }, 'invalid_expiry'],
    [{ license_id: LICENSE_ID, machine_id_hash: MACHINE, expires_in_days: 1.5 }, 'invalid_expiry'],
    [{ license_id: LICENSE_ID, machine_id_hash: MACHINE, expires_in_days: '365' }, 'invalid_expiry'],
    [{ license_id: LICENSE_ID, allow_unbound: 'yes' }, 'invalid_allow_unbound'],
    [{ license_id: LICENSE_ID, machine_id_hash: MACHINE, allow_unbound: true }, 'conflicting_binding'],
  ];
  for (const [body, error] of cases) {
    const f = fixture({ signingKey: key });
    const res = await f.send(body);
    assert.equal(res.status, 400, JSON.stringify(body));
    assert.equal((await res.json()).error, error);
    assert.equal(f.recorded.length, 0);
  }
});

test('only active enterprise AiDotNet licenses are eligible', async () => {
  const key = await testSigningKey();
  for (const [license, status, error] of [
    [null, 404, 'license_not_found'],
    [{ tier: 'professional' }, 409, 'license_not_enterprise'],
    [{ status: 'suspended' }, 409, 'license_not_active'],
    [{ status: 'revoked' }, 409, 'license_not_active'],
    [{ product: 'harmonic_engine' }, 409, 'license_not_aidotnet'],
    [{ expires_at: new Date(Date.now() + 3600 * 1000).toISOString() }, 409, 'license_expiring'],
  ]) {
    const f = fixture({ signingKey: key, license });
    const res = await f.send({ license_id: LICENSE_ID, machine_id_hash: MACHINE });
    assert.equal(res.status, status);
    assert.equal((await res.json()).error, error);
    assert.equal(f.recorded.length, 0);
  }
});

test('a file never outlives its license', async () => {
  const key = await testSigningKey();
  const licenseExpiry = Math.floor(Date.now() / 1000) + 90 * DAY;
  const f = fixture({ signingKey: key, license: { expires_at: new Date(licenseExpiry * 1000).toISOString() } });
  const res = await f.send({ license_id: LICENSE_ID, machine_id_hash: MACHINE });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.clamped_to_license_expiry, true);
  const claims = await verifyToken(body.license_file.split('\n').find((l) => l.startsWith('aidn2.')), key.publicKey);
  assert.equal(claims.exp, licenseExpiry);
});

test('an unrecorded file is discarded, and a license changed mid-issue is a conflict', async () => {
  const key = await testSigningKey();
  const failed = fixture({ signingKey: key, recordError: { message: 'connection reset', code: '08006' } });
  const r1 = await failed.send({ license_id: LICENSE_ID, machine_id_hash: MACHINE });
  assert.equal(r1.status, 500);
  const b1 = await r1.json();
  assert.equal(b1.error, 'issuance_record_failed');
  assert.equal(b1.license_file, undefined);
  assert.ok(!failed.logs.some((l) => l.includes('aidn2.')), 'the discarded token is not logged');

  const raced = fixture({ signingKey: key, recordError: { message: 'license_not_active', code: 'P0001' } });
  const r2 = await raced.send({ license_id: LICENSE_ID, machine_id_hash: MACHINE });
  assert.equal(r2.status, 409);
  assert.equal((await r2.json()).license_file, undefined);
});

test('a missing signing key is reported as unavailable, not as a file', async () => {
  const f = fixture({});
  const res = await f.send({ license_id: LICENSE_ID, machine_id_hash: MACHINE });
  assert.equal(res.status, 503);
  assert.equal((await res.json()).error, 'signing_unavailable');
  assert.equal(f.recorded.length, 0);
});

test('preflight and wrong methods follow the shared CORS contract', async () => {
  const f = fixture({});
  const handler = loadHandler({ env: {}, createClient: () => { throw new Error('no backend'); }, console });
  for (const origin of ['https://www.aidotnet.dev', 'https://test.aidotnet.dev']) {
    for (const method of ['OPTIONS', 'GET']) {
      const res = await handler(new Request('https://fixture.invalid/', { method, headers: { Origin: origin } }));
      assert.equal(res.status, method === 'OPTIONS' ? 204 : 405);
      assert.equal(res.headers.get('access-control-allow-origin'), origin);
    }
  }
  const evil = await handler(new Request('https://fixture.invalid/', { method: 'OPTIONS', headers: { Origin: 'https://attacker.example' } }));
  assert.equal(evil.headers.get('access-control-allow-origin'), null);
  assert.equal(f.recorded.length, 0);
});

test('revoke puts one issuance on the CRL and is admin-only', async () => {
  const issuance = '99999999-8888-4777-8666-555555555555';
  const plain = fixture({ user: 'plain' });
  assert.equal((await plain.send({ action: 'revoke', issuance_id: issuance })).status, 403);
  assert.equal(plain.revoked.length, 0);

  const f = fixture({});
  const res = await f.send({ action: 'revoke', issuance_id: issuance.toUpperCase(), reason: '  host decommissioned ' });
  assert.equal(res.status, 200);
  assert.equal(f.revoked.length, 1);
  assert.equal(f.revoked[0].p_id, issuance);
  assert.equal(f.revoked[0].p_reason, 'host decommissioned');

  assert.equal((await fixture({}).send({ action: 'revoke', issuance_id: 'nope' })).status, 400);
  const missing = fixture({ revokeError: { message: 'offline_license_not_found' } });
  assert.equal((await missing.send({ action: 'revoke', issuance_id: issuance })).status, 404);
  assert.equal((await fixture({}).send({ action: 'nuke' })).status, 400);
});

function crlPayload(crl, publicKey) {
  const env = JSON.parse(crl);
  const payloadBytes = b64urlDecode(env.payload);
  return { env, payloadBytes, payload: JSON.parse(payloadBytes.toString('utf8')) };
}

test('export_crl signs the whole revocation snapshot, versioned by the snapshot, with a bounded lifetime', async () => {
  const key = await testSigningKey();
  const rjti = Array.from({ length: 2500 }, (_, i) => `jti-${i}`);
  const f = fixture({ signingKey: key, snapshot: { iat: SNAPSHOT_IAT, rjti, rkids: ['old-kid'] } });
  const res = await f.send({ action: 'export_crl', expires_in_days: 180 });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.revoked_tokens, 2500);
  assert.equal(body.revoked_keys, 1);

  const { env, payloadBytes, payload } = crlPayload(body.crl_file);
  assert.equal(env.kid, 'test-kid-offline');
  assert.equal(await webcrypto.subtle.verify({ name: 'Ed25519' }, key.publicKey, b64urlDecode(env.sig), payloadBytes), true);
  assert.deepEqual(payload.rjti, rjti);
  assert.deepEqual(payload.rkids, ['old-kid']);
  // The version is the snapshot's, not the time of signing, so lists order by the data they read.
  assert.equal(payload.iat, SNAPSHOT_IAT);
  assert.equal(payload.exp - payload.iat, 180 * DAY);

  const byDefault = crlPayload((await (await fixture({ signingKey: key }).send({ action: 'export_crl' })).json()).crl_file).payload;
  assert.equal(byDefault.exp - byDefault.iat, 90 * DAY);

  for (const days of [0, 366, 2.5, '30']) {
    assert.equal((await fixture({ signingKey: key }).send({ action: 'export_crl', expires_in_days: days })).status, 400);
  }
  assert.equal((await fixture({ user: 'plain', signingKey: key }).send({ action: 'export_crl' })).status, 403);
});

test('export_crl fails rather than sign a list from a failed or malformed snapshot', async () => {
  const key = await testSigningKey();
  assert.equal((await fixture({ signingKey: key, snapshotError: { message: 'boom' } }).send({ action: 'export_crl' })).status, 500);
  for (const snapshot of [null, { iat: 0, rjti: [], rkids: [] }, { iat: SNAPSHOT_IAT, rjti: [null], rkids: [] },
    { iat: SNAPSHOT_IAT, rjti: [], rkids: 'kid' }, { iat: 1.5, rjti: [], rkids: [] }]) {
    const res = await fixture({ signingKey: key, snapshot }).send({ action: 'export_crl' });
    assert.equal(res.status, 500, JSON.stringify(snapshot));
    assert.equal((await res.json()).crl_file, undefined);
  }
});

test('export_crl refuses a list larger than the SDK loads from a file', async () => {
  const key = await testSigningKey();
  // 16 MiB is the SDK's limit for AIDOTNET_LICENSE_CRL_FILE. The payload is base64url JSON: 450,000 UUID jtis
  // make a file of about 23 MB, 300,000 about 15.6 MB.
  const rjti = Array.from({ length: 450_000 }, (_, i) => `00000000-0000-4000-8000-${String(i).padStart(12, '0')}`);
  const res = await fixture({ signingKey: key, snapshot: { iat: SNAPSHOT_IAT, rjti, rkids: [] } }).send({ action: 'export_crl' });
  assert.equal(res.status, 422);
  const body = await res.json();
  assert.equal(body.error, 'crl_too_large');
  assert.equal(body.crl_file, undefined);

  // Just under the limit still exports.
  const ok = await fixture({ signingKey: key, snapshot: { iat: SNAPSHOT_IAT, rjti: rjti.slice(0, 300_000), rkids: [] } })
    .send({ action: 'export_crl' });
  assert.equal(ok.status, 200);
  assert.ok(Buffer.byteLength((await ok.json()).crl_file, 'utf8') <= 16 * 1024 * 1024);
});

test('get-revocations signs the snapshot with its own version and a one-day lifetime', async () => {
  const key = await testSigningKey();
  const f = fixture({
    signingKey: key, entry: '../../supabase/functions/get-revocations/index.ts',
    snapshot: { iat: SNAPSHOT_IAT, rjti: ['a', 'b'], rkids: ['k'] },
  });
  const res = await f.handler(new Request('https://fixture.invalid/', { method: 'GET' }));
  assert.equal(res.status, 200);
  const { env, payloadBytes, payload } = crlPayload(await res.text());
  assert.equal(await webcrypto.subtle.verify({ name: 'Ed25519' }, key.publicKey, b64urlDecode(env.sig), payloadBytes), true);
  assert.deepEqual(payload, { iat: SNAPSHOT_IAT, exp: SNAPSHOT_IAT + DAY, rkids: ['k'], rjti: ['a', 'b'] });

  const failed = fixture({ signingKey: key, entry: '../../supabase/functions/get-revocations/index.ts', snapshotError: { message: 'x' } });
  assert.equal((await failed.handler(new Request('https://fixture.invalid/', { method: 'GET' }))).status, 500);
});

test('the per-license offline seat limit is reported as a conflict', async () => {
  const key = await testSigningKey();
  const f = fixture({ signingKey: key, recordError: { message: 'offline_seat_limit', code: 'P0001' } });
  const res = await f.send({ license_id: LICENSE_ID, machine_id_hash: MACHINE });
  assert.equal(res.status, 409);
  const body = await res.json();
  assert.equal(body.error, 'offline_seat_limit');
  assert.equal(body.license_file, undefined);
});

