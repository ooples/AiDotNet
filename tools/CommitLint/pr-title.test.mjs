import assert from 'node:assert/strict';
import test from 'node:test';
import { checkPullRequestTitle, fixedTitle, maxHeaderLength, squashHeader, titleProblems } from './pr-title.mjs';

const titleOf = length => `fix: ${'x'.repeat(length - 5)}`;

test('the length counts the number GitHub appends', () => {
  const room = maxHeaderLength - ' (#1234)'.length;
  assert.deepEqual(titleProblems(titleOf(room), 1234), []);
  assert.match(titleProblems(titleOf(room + 1), 1234)[0], /101 characters/);
  assert.deepEqual(titleProblems(titleOf(room + 1), 123), []);
});

test('only lowercase conventional titles are valid', () => {
  for (const title of ['feat(audio): rebuild 13 models', 'fix!: drop it', 'deps: bump a from 1.0 to 2.0', 'build: x']) {
    assert.deepEqual(titleProblems(title, 1), [], title);
  }
  for (const title of ['rebuild models', 'fix: Use MAML', 'Fix: use maml', 'fix:no space', 'fix: ', 'fix(): x', 'other: x', 'fix: a.', 'fix: a  b', ' fix: a']) {
    assert.notEqual(titleProblems(title, 1).length, 0, title);
  }
});

test('a fix is always valid, and a long title is only cut for a bot', () => {
  assert.equal(fixedTitle('Fix: Use MAML labels.', 1), 'fix: use maml labels');
  assert.equal(fixedTitle('Add a thing', 1), 'feat: add a thing');
  assert.equal(fixedTitle('Tidy', 1, ['docs/a.md']), 'docs: tidy');
  const long = 'docs: build(deps): bump transformers from 5.18.0 to 5.25.0 in /tools/reference-data in the pip group across 1 directory';
  assert.equal(fixedTitle(long, 3177), null);
  // Adding the type must not push a title over the limit either.
  assert.equal(fixedTitle(`add ${'y'.repeat(86)}`, 1234), null);
  for (const title of [long, `Bump ${'z'.repeat(200)}`, `Bump ${'word '.repeat(60)}`]) {
    const cut = fixedTitle(title, 3177, [], { shorten: true });
    assert.deepEqual(titleProblems(cut, 3177), [], cut);
    assert.ok(squashHeader(cut, 3177).length <= maxHeaderLength);
  }
  assert.equal(fixedTitle('', 1), null);
});

function harness(title, { user = 'User', updateFails = false } = {}) {
  const seen = { updated: null, failed: null, comments: 0 };
  const github = {
    paginate: async () => [{ filename: 'src/A.cs' }],
    rest: {
      pulls: {
        get: async () => ({ data: { title, user: { type: user } } }),
        listFiles: null,
        update: async ({ title: next }) => { if (updateFails) throw new Error('403'); seen.updated = next; },
      },
      issues: { createComment: async () => { seen.comments++; } },
    },
  };
  // The event still carries another title: the live one decides.
  const context = { repo: { owner: 'o', repo: 'r' }, payload: { pull_request: { number: 7, title: 'fix: stale' } } };
  return { seen, args: { github, context, core: { info() {}, setFailed: message => { seen.failed = message; } } } };
}

test('the step passes, repairs or fails by the live title', async () => {
  const valid = harness('fix: a');
  await checkPullRequestTitle(valid.args);
  assert.deepEqual(valid.seen, { updated: null, failed: null, comments: 0 });

  const repaired = harness('Fix a bug');
  await checkPullRequestTitle(repaired.args);
  assert.deepEqual(repaired.seen, { updated: 'fix: fix a bug', failed: null, comments: 1 });

  const long = harness(titleOf(120));
  await checkPullRequestTitle(long.args);
  assert.equal(long.seen.updated, null);
  assert.match(long.seen.failed, /limit is 100/);

  // A fork's token cannot edit the title: the check names the fix and fails.
  const fork = harness('Fix a bug', { updateFails: true });
  await checkPullRequestTitle(fork.args);
  assert.match(fork.seen.failed, /set it to "fix: fix a bug"/);

  // Edited by its author while the files were listed: the new title is kept.
  const edited = harness('Fix a bug');
  const titles = ['Fix a bug', 'perf: cache the plan'];
  edited.args.github.rest.pulls.get = async () => ({ data: { title: titles.shift(), user: { type: 'User' } } });
  await checkPullRequestTitle(edited.args);
  assert.deepEqual(edited.seen, { updated: null, failed: null, comments: 0 });

  const bot = harness(`deps: Bump ${'word '.repeat(40)}`, { user: 'Bot' });
  await checkPullRequestTitle(bot.args);
  assert.deepEqual(titleProblems(bot.seen.updated, 7), []);
  assert.equal(bot.seen.failed, null);
});
