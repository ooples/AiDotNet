// The pull request title check. The repository merges by squash only and GitHub makes the title, plus " (#<number>)",
// the commit header on master, so the title is what has to be a valid header. Used by pr-title-lint.yml.
import config from '../../commitlint.config.mjs';

export const maxHeaderLength = 100;
const types = config.rules['type-enum'][2];
const conventional = new RegExp(`^(${types.join('|')})(\\([^()]+\\))?!?: \\S`);

/** The commit header GitHub writes for this title. */
export function squashHeader(title, number) {
  return `${title} (#${number})`;
}

/** What is wrong with the title; empty when it is valid. */
export function titleProblems(title, number) {
  const problems = [];
  if (!conventional.test(title)) {
    problems.push(`it is not "type(scope): description" with one of the types ${types.join(', ')}`);
  }
  if (title !== title.toLowerCase()) problems.push('it is not all lowercase');
  if (title !== title.trim() || /\s{2}|[\r\n\t]/.test(title)) problems.push('it has extra whitespace');
  if (title.endsWith('.') && !title.endsWith('...')) problems.push('it ends with a full stop');
  const { length } = squashHeader(title, number);
  if (length > maxHeaderLength) {
    problems.push(`the squash commit header would be ${length} characters, counting the " (#${number})" GitHub appends; the limit is ${maxHeaderLength}`);
  }
  return problems;
}

/** The type of a title that names none, from its first words and the changed files. */
export function inferType(title, filenames) {
  const text = title.toLowerCase();
  const isDoc = f => /\.(md|txt)$/.test(f) || f.includes('README') || f.includes('CONTRIBUTING');
  const hasDocs = filenames.some(isDoc);
  const hasTests = filenames.some(f => /test|\.spec\./i.test(f));
  const hasSource = filenames.some(f => /\.(cs|js|ts|py|java|cpp|c|h)$/.test(f));
  if (/^(add|implement|create|introduce)/.test(text)) return 'feat';
  if (/^(fix|correct|resolve|patch)/.test(text)) return 'fix';
  if (/^(update|improve|enhance|optimize)/.test(text)) return hasDocs ? 'docs' : 'refactor';
  if (/^(refactor|restructure|reorganize)/.test(text)) return 'refactor';
  if (/^(deps|dependency|bump)/.test(text)) return 'deps';
  if (filenames.length > 0 && filenames.every(f => /\.(md|txt)$/.test(f))) return 'docs';
  if (hasTests && !hasSource) return 'test';
  if (filenames.some(f => f.startsWith('.github/workflows/') || f.includes('ci/') || f.includes('.yml'))) return 'ci';
  if (text.includes('document') || text.includes('readme')) return 'docs';
  if (text.includes('test')) return 'test';
  if (text.includes('perf') || text.includes('optimi')) return 'perf';
  return 'chore';
}

/**
 * A valid title made from an invalid one, or null when there is none without rewording it. A title that is too long is
 * a person's to shorten; only a bot's (`shorten`) is cut, at a word, because nobody rewords it.
 */
export function fixedTitle(title, number, filenames = [], { shorten = false } = {}) {
  let fixed = title.trim().replace(/\s+/g, ' ').toLowerCase();
  if (!conventional.test(fixed)) fixed = `${inferType(fixed, filenames)}: ${fixed}`;
  if (!fixed.endsWith('...')) fixed = fixed.replace(/[\s.]+$/, '');
  if (shorten && squashHeader(fixed, number).length > maxHeaderLength) {
    const room = maxHeaderLength - squashHeader('', number).length;
    const cut = fixed.slice(0, room + 1);
    // Keep whole words, and never cut into the "type(scope): " prefix's first word.
    const start = conventional.exec(fixed)[0].length;
    const space = cut.lastIndexOf(' ');
    fixed = (space >= start ? cut.slice(0, space) : fixed.slice(0, room)).replace(/[\s.,;:(-]+$/, '');
  }
  return titleProblems(fixed, number).length === 0 ? fixed : null;
}

/** The workflow step: repairs the live title where that needs no rewording, then fails unless it is valid. */
export async function checkPullRequestTitle({ github, context, core }) {
  const target = { owner: context.repo.owner, repo: context.repo.repo };
  const number = context.payload.pull_request.number;
  // The live title: the event's is old when this run was queued behind an edit or is a re-run.
  const readPull = async () => (await github.rest.pulls.get({ ...target, pull_number: number })).data;
  let pull = await readPull();
  let files = [];
  if (titleProblems(pull.title, number).length > 0) {
    files = await github.paginate(github.rest.pulls.listFiles, { ...target, pull_number: number, per_page: 100 });
    // Read again: the author may have edited the title during the listing, and that edit must not be overwritten.
    pull = await readPull();
  }
  const title = pull.title;
  const problems = titleProblems(title, number);
  if (problems.length === 0) {
    core.info(`The PR title is valid: ${title}`);
    return;
  }

  const fixed = fixedTitle(title, number, files.map(f => f.filename), { shorten: pull.user?.type === 'Bot' });
  if (fixed !== null) {
    try {
      // An edit made with this workflow's token starts no new run, so the fixed title is checked here (fixedTitle
      // returns only valid ones).
      await github.rest.pulls.update({ ...target, pull_number: number, title: fixed });
    } catch (error) {
      core.setFailed(`The PR title "${title}" is invalid: ${problems.join('; ')}. It could not be changed from here (${error.message}); please set it to "${fixed}".`);
      return;
    }
    core.info(`Changed the PR title from "${title}" to "${fixed}".`);
    await github.rest.issues.createComment({
      ...target,
      issue_number: number,
      body: `**PR title fixed**\n\nThe title becomes the commit header on master, so it was changed to a valid one.\n\n**Before:** ${title}\n**Now:** ${fixed}\n**Reason:** ${problems.join('; ')}.\n\nEdit it if the type or wording is wrong; the check runs again.`,
    });
    return;
  }

  core.setFailed(`The PR title "${title}" is invalid: ${problems.join('; ')}. Please edit it; the check runs again on the new title.`);
}
