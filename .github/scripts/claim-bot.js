// Issue claim bot.
//
// 1. Someone comments "I can do this", "assign me", "I'm claiming this", ... on an issue.
//    The bot replies asking them to react with a thumbs up to confirm.
// 2. Every few minutes the bot checks its open questions. If the person who was asked
//    reacted with a thumbs up, it assigns them and deletes its question.
//    Questions nobody confirmed are deleted after EXPIRE_HOURS.
//
// GitHub has no workflow event for reactions, which is why step 2 runs on a schedule.

const MARKER = "<!-- claim-bot";
const EXPIRE_HOURS = 48;

// Phrases that count as "I want this issue". Matched case-insensitively.
const CLAIM_PATTERNS = [
  /\bi\s*(?:can|could)\s+(?:do|take|work on|handle|pick)\b/,
  /\bi\s*(?:'?ll|will|would like to|'?d like to|want to)\s+(?:do|take|work on|handle|pick)\b/,
  /\bassign\s+(?:it\s+|this\s+(?:issue\s+)?)?(?:to\s+)?me\b/,
  /\bcan\s+(?:you\s+)?assign\s+me\b/,
  /\bcan\s+i\s+(?:do|take|work on|handle|pick|claim|get)\b/,
  /\bi\s*(?:'?m|am)\s+(?:claiming|taking|working on|picking)\b/,
  /\bi\s+(?:claim|take)\s+(?:this|it)\b/,
  /^\s*\/(?:assign|claim)\b/m,
  // "claim this issue", "comment to claim", "claiming!", "can I claim it"
  /\bclaim(?:ing)?\b/,
  // "please assign this issue to me", "can this be assigned to me"
  /\bassign(?:ed)?\b[^.?!\n]{0,40}\bto\s+me\b/,
  /\b(?:can|could|may)\s+i\s+be\s+assigned\b/,
  /\bi\s*(?:'?d|would)\s+like\s+(?:to\s+(?:do|take|work on|handle|pick|try|attempt)|this\s+(?:one|issue))\b/,
  /\blet\s+me\s+(?:do|take|work on|handle|try|attempt)\b/,
  /\binterested\s+in\s+(?:working on|taking|doing)\s+(?:this|it)\b/,
];

function isClaim(body) {
  const text = (body || "").toLowerCase().replace(/[‘’]/g, "'");
  return CLAIM_PATTERNS.some((re) => re.test(text));
}

function marker(login) {
  return `${MARKER} user=${login} -->`;
}

function markedUser(body) {
  const m = (body || "").match(/<!-- claim-bot user=([A-Za-z0-9-]+) -->/);
  return m ? m[1] : null;
}

function isBot(user) {
  return !user || user.type === "Bot" || /\[bot\]$/.test(user.login);
}

// Step 1: a new comment on an issue.
async function onComment({ github, context, core, commentId }) {
  const { owner, repo } = context.repo;
  let { issue, comment } = context.payload;
  if (commentId) {
    // Manual run on an existing comment (workflow_dispatch with comment_id).
    ({ data: comment } = await github.rest.issues.getComment({ owner, repo, comment_id: Number(commentId) }));
    const number = Number(comment.issue_url.split("/").pop());
    ({ data: issue } = await github.rest.issues.get({ owner, repo, issue_number: number }));
    core.info(`Manual run on comment ${commentId} by ${comment.user.login} on #${number}.`);
  }
  const login = comment.user.login;

  if (issue.pull_request || issue.state !== "open" || isBot(comment.user)) return;
  if (!isClaim(comment.body)) {
    core.info("Not a claim comment.");
    return;
  }

  const say = (body) =>
    github.rest.issues.createComment({ owner, repo, issue_number: issue.number, body });

  const assignees = (issue.assignees || []).map((a) => a.login);
  if (assignees.includes(login)) {
    core.info(`${login} is already assigned.`);
    return;
  }
  if (assignees.length > 0) {
    await say(
      `@${login} this issue is already assigned to ${assignees.join(", ")}. ` +
        `Have a look at the other open issues, or ask here if you'd like to help with it.`
    );
    return;
  }

  // Overview issues that were split into smaller issues: point to those instead.
  const subs = await github.paginate(github.rest.issues.listSubIssues, {
    owner, repo, issue_number: issue.number, per_page: 100,
  }).catch(() => []);
  const openSubs = subs.filter((s) => s.state === "open");
  if (openSubs.length > 0) {
    const list = openSubs.map((s) => `- #${s.number}${s.assignees.length ? " (taken)" : ""}`).join("\n");
    await say(
      `@${login} this is an overview issue that has been split into smaller issues. ` +
        `Please comment on the one you want to work on instead:\n\n${list}`
    );
    return;
  }

  // Don't ask the same person twice on the same issue.
  const comments = await github.paginate(github.rest.issues.listComments, {
    owner, repo, issue_number: issue.number, per_page: 100,
  });
  if (comments.some((c) => isBot(c.user) && markedUser(c.body) === login)) {
    core.info(`Already asked ${login}.`);
    return;
  }

  const { data: question } = await say(
    `@${login} do you want to be assigned this issue? ` +
      `React with 👍 to **this comment** to confirm.\n\n` +
      `<sub>React within an hour to be assigned right away; later reactions are picked up ` +
      `the next time the bot runs. This question is removed after ${EXPIRE_HOURS} hours ` +
      `if nobody confirms.</sub>\n` +
      marker(login)
  );
  return question && question.id;
}

// After asking, keep watching that question so a thumbs-up is handled within
// seconds. (GitHub has no reaction event, and scheduled runs are unreliable.)
async function waitForConfirmation({ github, context, core, questionId, minutes = 60, everySeconds = 30 }) {
  const { owner, repo } = context.repo;
  const deadline = Date.now() + minutes * 60 * 1000;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, everySeconds * 1000));
    try {
      await github.rest.issues.getComment({ owner, repo, comment_id: questionId });
    } catch (e) {
      if (e.status === 404) {
        core.info("Question answered or removed; done watching.");
        return;
      }
      throw e;
    }
    await checkReactions({ github, context, core });
  }
  core.info(`No thumbs-up within ${minutes} minutes; later runs will pick it up.`);
}

// Step 2: scheduled check of the bot's open questions.
async function checkReactions({ github, context, core }) {
  const { owner, repo } = context.repo;
  const since = new Date(Date.now() - (EXPIRE_HOURS + 24) * 3600 * 1000).toISOString();
  const comments = await github.paginate(github.rest.issues.listCommentsForRepo, {
    owner, repo, since, per_page: 100,
  });
  const questions = comments.filter((c) => isBot(c.user) && markedUser(c.body));
  core.info(`${questions.length} open question(s).`);

  for (const q of questions) {
    const login = markedUser(q.body);
    const number = Number(q.issue_url.split("/").pop());
    const remove = () =>
      github.rest.issues.deleteComment({ owner, repo, comment_id: q.id }).catch((e) => {
        if (e.status !== 404) throw e; // already removed by an earlier check
      });

    const reactions = await github.paginate(github.rest.reactions.listForIssueComment, {
      owner, repo, comment_id: q.id, content: "+1", per_page: 100,
    });
    const confirmed = reactions.some((r) => r.user && r.user.login.toLowerCase() === login.toLowerCase());
    const ageHours = (Date.now() - new Date(q.created_at).getTime()) / 3600000;

    if (!confirmed) {
      if (ageHours > EXPIRE_HOURS) {
        core.info(`#${number}: question for ${login} expired.`);
        await remove();
      }
      continue;
    }

    const { data: issue } = await github.rest.issues.get({ owner, repo, issue_number: number });
    const assignees = issue.assignees.map((a) => a.login);

    if (issue.state === "open" && assignees.length === 0) {
      await github.rest.issues.addAssignees({ owner, repo, issue_number: number, assignees: [login] });
      const { data: after } = await github.rest.issues.get({ owner, repo, issue_number: number });
      if (!after.assignees.some((a) => a.login.toLowerCase() === login.toLowerCase())) {
        core.warning(`#${number}: GitHub did not assign ${login}; keeping the question.`);
        continue;
      }
      core.info(`#${number}: assigned ${login}.`);
    } else if (!assignees.some((a) => a.toLowerCase() === login.toLowerCase())) {
      await github.rest.issues.createComment({
        owner, repo, issue_number: number,
        body: `@${login} sorry, this issue was assigned to someone else before you confirmed. Have a look at the other open issues.`,
      });
      core.info(`#${number}: already taken, told ${login}.`);
    }
    await remove();
  }
}

module.exports = { onComment, checkReactions, waitForConfirmation, isClaim, markedUser, marker };
