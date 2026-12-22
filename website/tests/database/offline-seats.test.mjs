import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import { setTimeout } from 'node:timers/promises';

// Enterprise offline license files and online activations share one seat count (max_activations).
// Runs every migration, in order, on a disposable PostgreSQL with no network, then exercises
// validate_license_key (online path) and record_offline_license_issuance (offline path) against each other.
const container = `aidotnet-offline-seats-${randomUUID()}`;
let created = false;
const owner = '55555555-5555-4555-8555-555555555555';
const SHA = 'a'.repeat(64);
// Machine id hashes are 64 hex characters (the binding check on offline files enforces it).
const M = { m1: '1'.repeat(64), m2: '2'.repeat(64), m3: '3'.repeat(64), file1: 'f'.repeat(64), f1: 'b'.repeat(64), f2: 'c'.repeat(64), f3: 'd'.repeat(64) };

function docker(args, input) {
  const result = spawnSync('docker', args, { input, encoding: 'utf8', timeout: 180_000 });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(result.stderr || result.stdout);
  return result.stdout.trim();
}
const sql = (query) =>
  docker(['exec', '-i', container, 'psql', '-X', '-U', 'postgres', '-v', 'ON_ERROR_STOP=1', '-Atq'], query);
const migrationsDir = new URL('../../supabase/migrations/', import.meta.url);

before(async () => {
  docker(['run', '--rm', '--name', container, '--network', 'none', '-e', 'POSTGRES_HOST_AUTH_METHOD=trust', '-d', 'postgres:17-alpine']);
  created = true;
  let ready = false;
  for (let i = 0; i < 80; i++) {
    const check = spawnSync('docker', ['exec', container, 'pg_isready', '-h', '127.0.0.1', '-U', 'postgres'], { encoding: 'utf8' });
    if (check.status === 0) { ready = true; break; }
    await setTimeout(250);
  }
  if (!ready) throw new Error('Test PostgreSQL did not become ready');
  sql(`create role anon; create role authenticated; create role service_role bypassrls;
    create schema auth; create schema extensions;
    create extension if not exists pgcrypto with schema extensions;
    create table auth.users(id uuid primary key default gen_random_uuid(), email text,
      raw_user_meta_data jsonb default '{}', raw_app_meta_data jsonb default '{}', created_at timestamptz default now());
    create function auth.uid() returns uuid language sql stable as $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
    create function auth.role() returns text language sql stable as $$ select nullif(current_setting('request.jwt.claim.role', true), '') $$;
    create function auth.jwt() returns jsonb language sql stable as $$ select '{}'::jsonb $$;
    create function auth.email() returns text language sql stable as $$ select 'user@example.test'::text $$;`);
  for (const name of readdirSync(migrationsDir).filter((f) => f.endsWith('.sql')).sort()) {
    sql(readFileSync(new URL(name, migrationsDir), 'utf8'));
  }
  sql(`insert into auth.users(id, email) values ('${owner}', 'owner@example.test');`);
});

after(() => { if (created) docker(['stop', container]); });

// Each test runs in a transaction that is rolled back, against a fresh enterprise license with `seats` seats.
function scenario(seats, body) {
  return sql(`begin;
    insert into public.license_keys(id, user_id, license_key, tier, status, product, max_activations)
    values ('66666666-6666-4666-8666-666666666666', '${owner}', 'AIDN-SEATS-TEST', 'enterprise', 'active', 'aidotnet', ${seats});
    ${body}
    rollback;`);
}
const validate = (machine) =>
  `select public.validate_license_key('AIDN-SEATS-TEST', '${M[machine]}', null, null, 'AiDotNet', null)->>'valid';`;
const issue = (machine) => `select public.record_offline_license_issuance(gen_random_uuid(),
    '66666666-6666-4666-8666-666666666666', '${owner}', now() + interval '30 days',
    ${machine ? `'${M[machine]}'` : 'null'}, 'kid', '${SHA}');`;
// Runs an issuance and reports 'ok' or the raised error message.
const tryIssue = (machine) => `do $t$ begin
    ${issue(machine).replace(/^select /, 'perform ')}
    raise notice 'ok';
  exception when others then raise notice '%', sqlerrm;
  end $t$;`;

function issueOutcomes(seats, setup, machines) {
  const out = spawnSync('docker', ['exec', '-i', container, 'psql', '-X', '-U', 'postgres', '-v', 'ON_ERROR_STOP=1', '-Atq'], {
    input: `begin;
      insert into public.license_keys(id, user_id, license_key, tier, status, product, max_activations)
      values ('66666666-6666-4666-8666-666666666666', '${owner}', 'AIDN-SEATS-TEST', 'enterprise', 'active', 'aidotnet', ${seats});
      ${setup}
      ${machines.map(tryIssue).join('\n')}
      rollback;`,
    encoding: 'utf8',
  });
  if (out.status !== 0) throw new Error(out.stderr);
  return [...out.stderr.matchAll(/NOTICE:\s+(\S+)/g)].map((m) => m[1]);
}

test('online path: activations alone are limited exactly as before', () => {
  assert.equal(scenario(2, [validate('m1'), validate('m2'), validate('m3'), validate('m1')].join('\n')),
    ['true', 'true', 'false', 'true'].join('\n'));
});

test('online path: a live offline file on another machine takes a seat', () => {
  assert.equal(scenario(2, [issue('file1'), validate('m1'), validate('m2')].join('\n')),
    ['true', 'false'].join('\n'));
});

test('online path: the machine holding an offline file validates on its own seat, not a second one', () => {
  assert.equal(scenario(2, [issue('m1'), validate('m2'), validate('m1'), validate('m3')].join('\n')),
    ['true', 'true', 'false'].join('\n'));
});

test('online path: an unbound file always takes a seat of its own', () => {
  assert.equal(scenario(2, [issue(null), validate('m1'), validate('m2')].join('\n')),
    ['true', 'false'].join('\n'));
});

test('online path: a revoked or expired file frees its seat', () => {
  assert.equal(scenario(1, [
    issue('file1'),
    validate('m1'),
    `update public.offline_license_issuances set revoked_at = now();`,
    validate('m1'),
  ].join('\n')), ['false', 'true'].join('\n'));
  assert.equal(scenario(1, [
    issue('file1'),
    `update public.offline_license_issuances set issued_at = now() - interval '40 days', expires_at = now() - interval '1 second';`,
    validate('m1'),
  ].join('\n')), ['true'].join('\n'));
});

test('online path: renewal is refused once files push the license over its seats', () => {
  assert.equal(scenario(2, [
    validate('m1'),
    issue('file1'),
    `update public.license_keys set max_activations = 1;`,
    validate('m1'),
  ].join('\n')), ['true', '', 'false'].join('\n')); // '' is the issuance (void) row
});

test('offline path: issuance counts current online activations', () => {
  assert.deepEqual(issueOutcomes(2, [validate('m1'), validate('m2')].join('\n'), ['m3', null, 'm1']),
    ['offline_seat_limit', 'offline_seat_limit', 'ok']);
});

test('offline path: files for distinct machines fill the seats; a second file for a machine is free', () => {
  assert.deepEqual(issueOutcomes(2, '', ['f1', 'f2', 'f1', 'f3', null]),
    ['ok', 'ok', 'ok', 'offline_seat_limit', 'offline_seat_limit']);
});

test('offline path: a lapsed activation lease does not hold a seat', () => {
  assert.deepEqual(issueOutcomes(1, [
    validate('m1'),
    `update public.license_activations set last_seen_at = now() - interval '8 days';`,
  ].join('\n'), ['m2']), ['ok']);
});

test('issuance and a first-time online activation cannot deadlock', async () => {
  // validate_license_key takes the license's advisory lock, then its activation insert takes a KEY SHARE
  // lock on the license row (foreign key). Session A replays that order by hand, pausing between the two;
  // session B issues an offline file in between. B must wait on the advisory lock without holding the row.
  const license = '99999999-9999-4999-8999-999999999999';
  sql(`insert into public.license_keys(id, user_id, license_key, tier, status, product, max_activations)
       values ('${license}', '${owner}', 'AIDN-DEADLOCK-TEST', 'enterprise', 'active', 'aidotnet', 5);`);
  const run = (input) => new Promise((resolve) => {
    const child = spawn('docker', ['exec', '-i', container, 'psql', '-X', '-U', 'postgres', '-v', 'ON_ERROR_STOP=1', '-Atq'],
      { stdio: ['pipe', 'pipe', 'pipe'] });
    let out = '';
    child.stdout.on('data', (d) => { out += d; });
    child.stderr.on('data', (d) => { out += d; });
    child.on('close', (code) => resolve({ code, out }));
    child.stdin.end(input);
  });
  try {
    const a = run(`begin;
      select pg_advisory_xact_lock(hashtextextended('${license}', 0));
      select pg_sleep(1.5);
      insert into public.license_activations(license_key_id, machine_id_hash, last_seen_at)
      values ('${license}', '${M.m1}', now());
      commit;`);
    await setTimeout(500);
    const b = run(`select public.record_offline_license_issuance(gen_random_uuid(), '${license}', '${owner}',
      now() + interval '30 days', '${M.f1}', 'kid', '${SHA}');`);
    const [ra, rb] = await Promise.all([a, b]);
    assert.equal(ra.code, 0, ra.out);
    assert.equal(rb.code, 0, rb.out);
    assert.doesNotMatch(ra.out + rb.out, /deadlock/);
    assert.equal(sql(`select count(*) from public.offline_license_issuances where license_key_id = '${license}';`), '1');
  } finally {
    sql(`delete from public.license_keys where id = '${license}';`);
  }
});

function psql(input) {
  return new Promise((resolve) => {
    const child = spawn('docker', ['exec', '-i', container, 'psql', '-X', '-U', 'postgres', '-v', 'ON_ERROR_STOP=1', '-Atq'],
      { stdio: ['pipe', 'pipe', 'pipe'] });
    let out = '';
    child.stdout.on('data', (d) => { out += d; });
    child.stderr.on('data', (d) => { out += d; });
    child.on('close', (code) => resolve({ code, out }));
    child.stdin.end(input);
  });
}

test('an issuance that expires while it waits for the license lock is refused', async () => {
  // now() is the transaction start, so the expiry check must use the clock read after the locks.
  const license = '77777777-7777-4777-8777-777777777777';
  sql(`insert into public.license_keys(id, user_id, license_key, tier, status, product, max_activations)
       values ('${license}', '${owner}', 'AIDN-LOCKWAIT-TEST', 'enterprise', 'active', 'aidotnet', 5);`);
  try {
    const holder = psql(`begin;
      select pg_advisory_xact_lock(hashtextextended('${license}', 0));
      select pg_sleep(3);
      commit;`);
    await setTimeout(500);
    const issuer = psql(`select public.record_offline_license_issuance(gen_random_uuid(), '${license}', '${owner}',
      clock_timestamp() + interval '1 second', '${M.f1}', 'kid', '${SHA}');`);
    const [h, i] = await Promise.all([holder, issuer]);
    assert.equal(h.code, 0, h.out);
    assert.notEqual(i.code, 0, i.out);
    assert.match(i.out, /offline_expiry_out_of_range/);
    assert.equal(sql(`select count(*) from public.offline_license_issuances where license_key_id = '${license}';`), '0');

    // A file still valid once the lock is granted is issued, stamped with the post-lock clock.
    const holder2 = psql(`begin;
      select pg_advisory_xact_lock(hashtextextended('${license}', 0));
      select pg_sleep(1.5);
      commit;`);
    await setTimeout(300);
    const issuer2 = psql(`select now(); select public.record_offline_license_issuance(gen_random_uuid(), '${license}', '${owner}',
      now() + interval '30 days', '${M.f1}', 'kid', '${SHA}');`);
    const [h2, i2] = await Promise.all([holder2, issuer2]);
    assert.equal(h2.code, 0, h2.out);
    assert.equal(i2.code, 0, i2.out);
    const started = i2.out.trim().split('\n')[0];
    assert.equal(sql(`select issued_at > '${started}'::timestamptz + interval '1 second'
      from public.offline_license_issuances where license_key_id = '${license}';`), 't');
  } finally {
    sql(`delete from public.license_keys where id = '${license}';`);
  }
});

test('revocation_snapshot returns every revocation in one value, versioned after the lock', async () => {
  const before = Math.floor(Date.now() / 1000) - 5;
  sql(`insert into public.revocations(jti, kid)
       select 'snap-jti-' || g, case when g = 7 then 'snap-kid' end from generate_series(1, 2500) g;
       insert into public.revocations(jti) values ('snap-jti-1');`);
  try {
    const snap = JSON.parse(sql('select public.revocation_snapshot();'));
    assert.ok(Number.isSafeInteger(snap.iat) && snap.iat >= before, String(snap.iat));
    const mine = snap.rjti.filter((j) => j.startsWith('snap-jti-'));
    assert.equal(mine.length, 2500); // deduplicated, and not cut at PostgREST's 1000-row page
    assert.ok(snap.rkids.includes('snap-kid'));

    // Serialised: a build that waits on another's lock reads after it and is versioned no earlier.
    const first = psql(`begin;
      select public.revocation_snapshot()->>'iat';
      select pg_sleep(1.5);
      commit;`);
    await setTimeout(300);
    sql(`insert into public.revocations(jti) values ('snap-late');`);
    const second = psql(`select public.revocation_snapshot();`);
    const [a, b] = await Promise.all([first, second]);
    assert.equal(a.code, 0, a.out);
    assert.equal(b.code, 0, b.out);
    const iatA = Number(a.out.trim().split('\n')[0]);
    const later = JSON.parse(b.out.trim());
    assert.ok(later.iat > iatA, `${later.iat} > ${iatA}`);
    assert.ok(later.rjti.includes('snap-late'));

    for (const role of ['anon', 'authenticated']) {
      const denied = spawnSync('docker', ['exec', '-i', container, 'psql', '-X', '-U', 'postgres', '-v', 'ON_ERROR_STOP=1', '-Atq'],
        { input: `set role ${role}; select public.revocation_snapshot();`, encoding: 'utf8' });
      assert.notEqual(denied.status, 0);
      assert.match(denied.stderr, /permission denied/);
    }
  } finally {
    sql(`delete from public.revocations where jti like 'snap-%' or kid = 'snap-kid';`);
  }
});
