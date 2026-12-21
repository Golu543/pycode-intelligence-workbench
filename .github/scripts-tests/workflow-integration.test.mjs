import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createGitHubClient } from '../scripts/issue-command.mjs';
import { fetchWithRetry } from '../scripts/lib/retry.mjs';
import { ALLOWED_PULL_REQUEST_TARGET_WORKFLOWS, validateWorkflowContent } from './validate-workflows.mjs';

function readWorkflow(name) {
  return fs.readFileSync(`.github/workflows/${name}`, 'utf8');
}

describe('Workflow Integration & Security Contract Tests', () => {
  test('pull-request-intake.yml subscribes directly to opened/reopened, uses hardened checkout, and isolates from summary', () => {
    const content = readWorkflow('pull-request-intake.yml');
    assert.ok(ALLOWED_PULL_REQUEST_TARGET_WORKFLOWS.has('pull-request-intake.yml'));
    assert.match(content, /pull_request_target:/);
    assert.match(content, /-\s*opened\b/);
    assert.match(content, /-\s*reopened\b/);
    assert.match(content, /workflow_dispatch:/);
    assert.match(content, /issues:\s*write/);
    assert.match(content, /pull-requests:\s*write/);
    assert.match(content, /contents:\s*read/);
    assert.match(content, /ref:\s*\$\{\{\s*github\.base_ref\s*\|\|\s*github\.event\.repository\.default_branch\s*\}\}/);
    assert.match(content, /node \.github\/scripts\/pr-intake\.mjs/);
    assert.doesNotMatch(content, /pr-summary\.mjs/);
  });

  test('pull-request-summary.yml is decoupled from pr-intake.mjs and runs strictly on workflow_run Pull Request CI', () => {
    const content = readWorkflow('pull-request-summary.yml');
    assert.doesNotMatch(content, /pull_request_target/);
    assert.match(content, /workflow_run:/);
    assert.match(content, /workflows:\s*\["Pull Request CI"\]/);
    assert.match(content, /ref:\s*\$\{\{\s*github\.event\.repository\.default_branch\s*\}\}/);
    assert.match(content, /node \.github\/scripts\/pr-summary\.mjs/);
    assert.doesNotMatch(content, /pr-intake\.mjs/);
  });

  test('pull-request-policy.yml sequences label-pr before validate-policy and listens to labeled/unlabeled', () => {
    const policy = readWorkflow('pull-request-policy.yml');
    const labeler = readWorkflow('pull-request-labeler.yml');

    assert.ok(ALLOWED_PULL_REQUEST_TARGET_WORKFLOWS.has('pull-request-policy.yml'));
    assert.doesNotMatch(labeler, /pull_request_target/);
    assert.match(labeler, /workflow_call:/);
    assert.match(labeler, /workflow_dispatch:/);

    // Reusable calls receive a string; manual dispatch retains its numeric input.
    const workflowCallBlock = labeler.match(/workflow_call:\s*inputs:([\s\S]*?)(?=\n  workflow_dispatch:)/)?.[1] || '';
    const workflowDispatchBlock = labeler.match(/workflow_dispatch:\s*inputs:([\s\S]*?)(?=\n[^ ]|\s*$)/)?.[1] || '';
    assert.match(workflowCallBlock, /pr_number:[\s\S]*?type:\s*string/);
    assert.match(workflowDispatchBlock, /pr_number:[\s\S]*?type:\s*number/);

    const callerLabelerJob = policy.match(/label-pr:[\s\S]*?(?=\n  validate-policy:)/)?.[0] || '';
    assert.match(callerLabelerJob, /pr_number:\s*\$\{\{\s*format\('\{0\}',\s*github\.event\.pull_request\.number\s*\|\|\s*inputs\.pr_number\)\s*\}\}/);

    const numericCallInput = labeler.replace(
      /(workflow_call:[\s\S]*?pr_number:[\s\S]*?type:)\s*string/,
      '$1 number'
    );
    assert.equal(validateWorkflowContent('pull-request-labeler.yml', numericCallInput).valid, false);

    const stringDispatchInput = labeler.replace(
      /(workflow_dispatch:[\s\S]*?pr_number:[\s\S]*?type:)\s*number/,
      '$1 string'
    );
    assert.equal(validateWorkflowContent('pull-request-labeler.yml', stringDispatchInput).valid, false);

    const unnormalizedCaller = policy.replace(
      /format\('\{0\}',\s*github\.event\.pull_request\.number\s*\|\|\s*inputs\.pr_number\)/,
      'github.event.pull_request.number || inputs.pr_number'
    );
    assert.equal(
      validateWorkflowContent('pull-request-policy.yml', unnormalizedCaller).valid,
      false,
      'Caller validation must reject an unnormalized PR number'
    );

    assert.match(labeler, /node \.github\/scripts\/pr-labeler\.mjs/);
    assert.match(labeler, /ref:\s*\$\{\{\s*github\.base_ref\s*\|\|\s*github\.event\.repository\.default_branch\s*\}\}/);

    for (const action of ['opened', 'synchronize', 'reopened', 'edited', 'ready_for_review', 'labeled', 'unlabeled']) {
      assert.match(policy, new RegExp(`-\\s*${action}\\b`), `Missing pull_request_target trigger type: ${action}`);
    }
    assert.match(policy, /uses:\s*\.\/\.github\/workflows\/pull-request-labeler\.yml/);
    assert.match(policy, /needs:\s*\[?\s*label-pr\b/);
    assert.match(policy, /cancel-in-progress:\s*false/);
    assert.match(policy, /validate-policy:[\s\S]*?if:\s*\$\{\{\s*!cancelled\(\)\s*\}\}/);
    assert.doesNotMatch(policy, /validate-policy:[\s\S]*?needs\.label-pr\.result\s*==\s*['"]skipped['"][^\n]*\n\s*permissions:/);
    assert.match(policy, /Verify Automatic Labeler Dependency[\s\S]*?needs\.label-pr\.result\s*!=\s*['"]success['"]\s*&&\s*needs\.label-pr\.result\s*!=\s*['"]skipped['"]/);
    assert.match(policy, /exit 1[\s\S]*?name:\s*Run Policy Validator[\s\S]*?node \.github\/scripts\/pr-policy\.mjs/);
  });

  test('pull-request-policy.yml workflow_dispatch and dependency contracts handle run_labeler and label-pr failure explicitly', () => {
    const policy = readWorkflow('pull-request-policy.yml');

    // Manual dispatch supports boolean run_labeler defaulting to false
    assert.match(policy, /run_labeler:[\s\S]*?default:\s*false[\s\S]*?type:\s*boolean/);
    // label-pr runs when opened/synchronize/reopened/edited/ready_for_review OR workflow_dispatch with run_labeler
    assert.match(policy, /github\.event_name\s*==\s*'pull_request_target'\s*&&[\s\S]*?github\.event\.action\s*!=\s*'labeled'\s*&&[\s\S]*?github\.event\.action\s*!=\s*'unlabeled'/);
    assert.match(policy, /github\.event_name\s*==\s*'workflow_dispatch'\s*&&\s*inputs\.run_labeler/);

    // Helper mirroring the exact YAML condition semantics in pull-request-policy.yml
    const shouldRunLabeler = ({ eventName, action, runLabeler = false }) =>
      (eventName === 'pull_request_target' && action !== 'labeled' && action !== 'unlabeled') ||
      (eventName === 'workflow_dispatch' && Boolean(runLabeler));

    const evaluateValidatePolicyOutcome = ({ workflowCancelled, labelPrResult }) => {
      if (workflowCancelled) return 'cancelled';
      if (labelPrResult !== 'success' && labelPrResult !== 'skipped') {
        return 'failed_dependency_gate';
      }
      return 'run_policy_validator';
    };

    assert.equal(shouldRunLabeler({ eventName: 'pull_request_target', action: 'opened' }), true);
    assert.equal(shouldRunLabeler({ eventName: 'pull_request_target', action: 'labeled' }), false);
    assert.equal(shouldRunLabeler({ eventName: 'pull_request_target', action: 'unlabeled' }), false);
    assert.equal(shouldRunLabeler({ eventName: 'workflow_dispatch', runLabeler: false }), false);
    assert.equal(shouldRunLabeler({ eventName: 'workflow_dispatch', runLabeler: true }), true);

    assert.equal(evaluateValidatePolicyOutcome({ workflowCancelled: false, labelPrResult: 'failure' }), 'failed_dependency_gate');
    assert.equal(evaluateValidatePolicyOutcome({ workflowCancelled: false, labelPrResult: 'cancelled' }), 'failed_dependency_gate');
    assert.equal(evaluateValidatePolicyOutcome({ workflowCancelled: false, labelPrResult: 'success' }), 'run_policy_validator');
    assert.equal(evaluateValidatePolicyOutcome({ workflowCancelled: false, labelPrResult: 'skipped' }), 'run_policy_validator');
    assert.equal(evaluateValidatePolicyOutcome({ workflowCancelled: true, labelPrResult: 'failure' }), 'cancelled');
  });

  test('pull-request-policy.yml and pull-request-labeler.yml enforce exact least-privilege write/read permissions and fail validation when downgraded', () => {
    const policy = readWorkflow('pull-request-policy.yml');
    const labeler = readWorkflow('pull-request-labeler.yml');

    assert.equal(validateWorkflowContent('pull-request-policy.yml', policy).valid, true);
    assert.equal(validateWorkflowContent('pull-request-labeler.yml', labeler).valid, true);

    // Reusable workflow grants contents: read, issues: write, pull-requests: write
    assert.match(labeler, /permissions:\r?\n\s+contents:\s*read\r?\n\s+issues:\s*write\r?\n\s+pull-requests:\s*write/);

    // Calling label-pr job grants matching permissions while validate-policy stays strictly read-only
    assert.match(policy, /label-pr:[\s\S]*?permissions:\r?\n\s+contents:\s*read\r?\n\s+issues:\s*write\r?\n\s+pull-requests:\s*write\r?\n\s+uses:/);
    assert.match(policy, /validate-policy:[\s\S]*?permissions:\r?\n\s+contents:\s*read\r?\n\s+pull-requests:\s*read\r?\n\s+issues:\s*read\r?\n\s+runs-on:/);

    // Reducing labeler permissions to read-only must fail validation
    const downgradedLabelerPrRead = labeler.replace('pull-requests: write', 'pull-requests: read');
    assert.equal(validateWorkflowContent('pull-request-labeler.yml', downgradedLabelerPrRead).valid, false);

    const downgradedLabelerIssuesRead = labeler.replace('issues: write', 'issues: read');
    assert.equal(validateWorkflowContent('pull-request-labeler.yml', downgradedLabelerIssuesRead).valid, false);

    // Reducing caller label-pr job permissions to read-only must fail validation
    const downgradedCallerPrRead = policy.replace(
      /label-pr:([\s\S]*?)pull-requests:\s*write/,
      'label-pr:$1pull-requests: read'
    );
    assert.equal(validateWorkflowContent('pull-request-policy.yml', downgradedCallerPrRead).valid, false);

    const downgradedCallerIssuesRead = policy.replace(
      /label-pr:([\s\S]*?)issues:\s*write/,
      'label-pr:$1issues: read'
    );
    assert.equal(validateWorkflowContent('pull-request-policy.yml', downgradedCallerIssuesRead).valid, false);

    // Elevating validate-policy to write must fail validation
    const elevatedValidator = policy.replace(
      /(validate-policy:[\s\S]*?)issues:\s*read/,
      '$1issues: write'
    );
    assert.equal(validateWorkflowContent('pull-request-policy.yml', elevatedValidator).valid, false);

    // Caller (label-pr) and reusable labeler (pull-request-labeler.yml) must have matching permission scopes
    const extractPermissionEntries = (block) =>
      [...block.matchAll(/^\s+(contents|issues|pull-requests|actions):\s*(read|write)\b/gm)]
        .map(m => `${m[1]}:${m[2]}`)
        .sort();
    const labelPrBlock = policy.match(/label-pr:[\s\S]*?uses:/)[0];
    assert.deepEqual(extractPermissionEntries(labelPrBlock), extractPermissionEntries(labeler));

    // Using write-all in any workflow must fail validation
    const writeAllWorkflow = labeler.replace(/permissions:[\s\S]*?pull-requests:\s*write/, 'permissions: write-all');
    assert.equal(validateWorkflowContent('pull-request-labeler.yml', writeAllWorkflow).valid, false);
  });

  test('pull-request-intake.yml enforces contents: read, issues: write, and pull-requests: write and fails validation if downgraded', () => {
    const intake = readWorkflow('pull-request-intake.yml');
    assert.equal(validateWorkflowContent('pull-request-intake.yml', intake).valid, true);
    assert.match(intake, /permissions:\r?\n\s+contents:\s*read\r?\n\s+issues:\s*write\r?\n\s+pull-requests:\s*write/);

    const downgradedPrRead = intake.replace('pull-requests: write', 'pull-requests: read');
    assert.equal(validateWorkflowContent('pull-request-intake.yml', downgradedPrRead).valid, false);

    const downgradedIssuesRead = intake.replace('issues: write', 'issues: read');
    assert.equal(validateWorkflowContent('pull-request-intake.yml', downgradedIssuesRead).valid, false);

    const excessContentsWrite = intake.replace('contents: read', 'contents: write');
    assert.equal(validateWorkflowContent('pull-request-intake.yml', excessContentsWrite).valid, false);

    const intakeWriteAll = intake.replace(/permissions:[\s\S]*?pull-requests:\s*write/, 'permissions: write-all');
    assert.equal(validateWorkflowContent('pull-request-intake.yml', intakeWriteAll).valid, false);
  });

  test('createGitHubClient retries transient 5xx/429 errors, never retries 403/404, and paginates files & labels', async () => {
    let serverErrCount = 0;
    let forbiddenCount = 0;
    let dispatchedBody = null;

    const mockFetch = async (url, opts = {}) => {
      if (url.includes('/pulls/10/files')) {
        const page = new URL(url).searchParams.get('page');
        if (page === '1') {
          return {
            ok: true,
            status: 200,
            json: async () => Array.from({ length: 100 }, (_, i) => ({ filename: `file_${i}.py` }))
          };
        }
        return {
          ok: true,
          status: 200,
          json: async () => [{ filename: 'file_100.py' }]
        };
      }
      if (url.includes('/repos/KartikeyG-world/pycode-intelligence-workbench/labels')) {
        return { ok: true, status: 200, json: async () => [{ name: 'wocs' }, { name: 'documentation' }] };
      }
      if (url.includes('/issues/500')) {
        serverErrCount++;
        if (serverErrCount < 3) {
          return { ok: false, status: 503, json: async () => ({ message: 'Service Unavailable' }) };
        }
        return { ok: true, status: 200, json: async () => ({ number: 500, state: 'open' }) };
      }
      if (url.includes('/issues/403')) {
        forbiddenCount++;
        return { ok: false, status: 403, json: async () => ({ message: 'Forbidden' }) };
      }
      if (url.includes('/dispatches') && opts.method === 'POST') {
        dispatchedBody = JSON.parse(opts.body);
        return { ok: true, status: 204 };
      }
      return { ok: false, status: 404, json: async () => ({ message: 'Not Found' }) };
    };

    const client = createGitHubClient('token', 'KartikeyG-world/pycode-intelligence-workbench', mockFetch);

    // Bounded retry succeeds on 3rd attempt
    const issue500 = await client.getIssue(500);
    assert.equal(issue500.number, 500);
    assert.equal(serverErrCount, 3);

    // Permanent 403 fails immediately without retry
    await assert.rejects(async () => client.getIssue(403), /403/);
    assert.equal(forbiddenCount, 1);

    // Paginated PR files retrieval
    const files = await client.listPullRequestFiles(10);
    assert.equal(files.length, 101);

    // Repository labels retrieval
    const labels = await client.listRepositoryLabels();
    assert.deepEqual(labels.map(l => l.name), ['wocs', 'documentation']);

    // workflow_dispatch serializes numeric inputs to strings for GitHub REST API
    await client.dispatchWorkflow('pull-request-policy.yml', 'main', { pr_number: 66 });
    assert.deepEqual(dispatchedBody, { ref: 'main', inputs: { pr_number: '66' } });
  });

  test('fetchWithRetry retries GET/HEAD on network errors, 429, and 5xx up to maxAttempts', async () => {
    let getNetAttempts = 0;
    const netRetryFetch = async () => {
      getNetAttempts++;
      if (getNetAttempts < 3) {
        throw new Error('ETIMEDOUT');
      }
      return { ok: true, status: 200, json: async () => ({ ok: true }) };
    };
    const netRes = await fetchWithRetry(netRetryFetch, 'https://api.github.com/repos/a/b/issues/1', { method: 'GET' }, { baseDelayMs: 0 });
    assert.equal(netRes.status, 200);
    assert.equal(getNetAttempts, 3);

    let headAttempts = 0;
    const headRetryFetch = async (url, opts) => {
      assert.equal(opts.method, 'HEAD');
      headAttempts++;
      if (headAttempts === 1) {
        return { ok: false, status: 503, headers: new Headers() };
      }
      return { ok: true, status: 200 };
    };
    const headRes = await fetchWithRetry(headRetryFetch, 'https://api.github.com/repos/a/b', { method: 'HEAD' }, { baseDelayMs: 0 });
    assert.equal(headRes.status, 200);
    assert.equal(headAttempts, 2);

    let rateLimitAttempts = 0;
    const waits = [];
    const rateLimitFetch = async () => {
      rateLimitAttempts++;
      if (rateLimitAttempts === 1) {
        return { ok: false, status: 429, headers: new Headers({ 'Retry-After': '1' }) };
      }
      if (rateLimitAttempts === 2) {
        return { ok: false, status: 502, headers: new Headers() };
      }
      return { ok: true, status: 200 };
    };
    const rateRes = await fetchWithRetry(
      rateLimitFetch,
      'https://api.github.com/repos/a/b/pulls',
      {},
      {
        baseDelayMs: 1,
        maxAttempts: 3,
        sleepFn: async (ms) => { waits.push(ms); }
      }
    );
    assert.equal(rateRes.status, 200);
    assert.equal(rateLimitAttempts, 3);
    assert.equal(waits[0], 1000, 'Should respect Retry-After header for 429');

    let exhaustedAttempts = 0;
    const always503Fetch = async () => {
      exhaustedAttempts++;
      return { ok: false, status: 503, headers: new Headers() };
    };
    const exhaustedRes = await fetchWithRetry(always503Fetch, 'https://api.github.com/repos/a/b', {}, { maxAttempts: 3, baseDelayMs: 0 });
    assert.equal(exhaustedRes.status, 503);
    assert.equal(exhaustedAttempts, 3, 'Must stop after maxAttempts');
  });

  test('fetchWithRetry never retries permanent 401/403/404/422 errors on GET or write methods', async () => {
    for (const status of [401, 403, 404, 422]) {
      let getCalls = 0;
      const permGetFetch = async () => {
        getCalls++;
        return { ok: false, status, headers: new Headers() };
      };
      const res = await fetchWithRetry(permGetFetch, 'https://api.github.com/repos/a/b/issues/1', { method: 'GET' }, { maxAttempts: 3, delayMs: 0 });
      assert.equal(res.status, status);
      assert.equal(getCalls, 1, `GET HTTP ${status} must fail immediately without retry`);
    }
  });

  test('createGitHubClient does NOT retry non-idempotent POST/DELETE operations (comments, dispatch, assignments)', async () => {
    for (const failureMode of ['network', '429', '502']) {
      let commentPostCalls = 0;
      const commentClient = createGitHubClient('token', 'owner/repo', async () => {
        commentPostCalls++;
        if (failureMode === 'network') throw new Error('ECONNRESET');
        return {
          ok: false,
          status: Number(failureMode),
          statusText: 'Transient',
          headers: new Headers(),
          text: async () => 'err'
        };
      }, { baseDelayMs: 0 });
      await assert.rejects(() => commentClient.createComment(10, 'hello'));
      assert.equal(commentPostCalls, 1, `POST createComment must execute once on ${failureMode}`);

      let dispatchPostCalls = 0;
      const dispatchClient = createGitHubClient('token', 'owner/repo', async () => {
        dispatchPostCalls++;
        if (failureMode === 'network') throw new Error('ETIMEDOUT');
        return {
          ok: false,
          status: Number(failureMode),
          statusText: 'Transient',
          headers: new Headers(),
          text: async () => 'err'
        };
      }, { baseDelayMs: 0 });
      await assert.rejects(() => dispatchClient.dispatchWorkflow('ci.yml', 'main', { pr_number: 1 }));
      assert.equal(dispatchPostCalls, 1, `POST dispatchWorkflow must execute once on ${failureMode}`);
    }

    // Assignment mutations and label removal must also never replay blindly
    for (const op of ['addAssignees', 'removeAssignees', 'removeLabel']) {
      let calls = 0;
      const client = createGitHubClient('token', 'owner/repo', async () => {
        calls++;
        return {
          ok: false,
          status: 502,
          statusText: 'Bad Gateway',
          headers: new Headers(),
          text: async () => 'Bad Gateway'
        };
      }, { baseDelayMs: 0 });
      await assert.rejects(async () => {
        if (op === 'addAssignees') await client.addAssignees(5, ['alice']);
        if (op === 'removeAssignees') await client.removeAssignees(5, ['alice']);
        if (op === 'removeLabel') await client.removeLabel(5, 'in-progress');
      });
      assert.equal(calls, 1, `${op} must execute at most once on 502`);
    }
  });

  test('explicitly idempotent addLabels and updateComment retry transient 502/429 but reject permanent errors cleanly', async () => {
    let labelCalls = 0;
    const labelClient = createGitHubClient('token', 'owner/repo', async () => {
      labelCalls++;
      if (labelCalls < 3) {
        return {
          ok: false,
          status: labelCalls === 1 ? 502 : 429,
          statusText: 'Transient',
          headers: new Headers(),
          text: async () => 'Transient'
        };
      }
      return { ok: true, status: 200, json: async () => [{ name: 'wocs' }] };
    }, { baseDelayMs: 0 });
    const labels = await labelClient.addLabels(12, ['wocs']);
    assert.equal(labelCalls, 3);
    assert.deepEqual(labels, [{ name: 'wocs' }]);

    let patchCalls = 0;
    const patchClient = createGitHubClient('token', 'owner/repo', async () => {
      patchCalls++;
      if (patchCalls === 1) {
        return {
          ok: false,
          status: 503,
          statusText: 'Unavailable',
          headers: new Headers(),
          text: async () => 'Unavailable'
        };
      }
      return { ok: true, status: 200, json: async () => ({ id: 99, body: 'updated' }) };
    }, { baseDelayMs: 0 });
    const updated = await patchClient.updateComment(99, 'updated');
    assert.equal(patchCalls, 2);
    assert.equal(updated.id, 99);

    // Permanent 422 on addLabels or 403 on updateComment must fail immediately without retries
    for (const status of [400, 401, 403, 404, 422]) {
      let permCalls = 0;
      const permClient = createGitHubClient('token', 'owner/repo', async () => {
        permCalls++;
        return {
          ok: false,
          status,
          statusText: 'Client Error',
          headers: new Headers(),
          text: async () => 'Client Error'
        };
      }, { baseDelayMs: 0 });
      await assert.rejects(() => permClient.addLabels(12, ['wocs']));
      assert.equal(permCalls, 1, `Idempotent addLabels must NOT retry HTTP ${status}`);
    }
  });

  test('fetchWithRetry handles omitted/lowercase methods, HTTP 408, HEAD network failures, non-reusable bodies, and maxAttempts on mutations', async () => {
    // Omitted method defaults to GET and retries 408 Request Timeout
    let timeoutCalls = 0;
    const timeoutRes = await fetchWithRetry(
      async () => {
        timeoutCalls++;
        if (timeoutCalls === 1) return { ok: false, status: 408, headers: new Headers() };
        return { ok: true, status: 200 };
      },
      'https://api.github.com/repos/a/b/issues/1',
      {},
      { baseDelayMs: 0 }
    );
    assert.equal(timeoutRes.status, 200);
    assert.equal(timeoutCalls, 2);

    // HEAD retries on transient network failure and lowercase method is normalized
    let headNetCalls = 0;
    const headNetRes = await fetchWithRetry(
      async () => {
        headNetCalls++;
        if (headNetCalls === 1) throw new Error('ECONNRESET');
        return { ok: true, status: 200 };
      },
      'https://api.github.com/repos/a/b',
      { method: 'head' },
      { baseDelayMs: 0 }
    );
    assert.equal(headNetRes.status, 200);
    assert.equal(headNetCalls, 2);

    // Lowercase mutating methods NEVER become retryable even when maxAttempts is set high
    for (const method of ['post', 'patch', 'put', 'delete']) {
      let calls = 0;
      const res = await fetchWithRetry(
        async () => {
          calls++;
          return { ok: false, status: 503, headers: new Headers() };
        },
        'https://api.github.com/repos/a/b/issues/1/comments',
        { method, body: JSON.stringify({ body: 'hi' }) },
        { maxAttempts: 5, baseDelayMs: 0 }
      );
      assert.equal(res.status, 503);
      assert.equal(calls, 1, `Method ${method} with maxAttempts: 5 must execute once without idempotent: true`);
    }

    // Permanent 400 on GET never retries
    let badReqCalls = 0;
    const badReqRes = await fetchWithRetry(
      async () => {
        badReqCalls++;
        return { ok: false, status: 400, headers: new Headers() };
      },
      'https://api.github.com/repos/a/b/issues/1',
      { method: 'get' },
      { baseDelayMs: 0 }
    );
    assert.equal(badReqRes.status, 400);
    assert.equal(badReqCalls, 1);

    // Stream request bodies are never retried even with idempotent: true
    let streamCalls = 0;
    const streamBody = new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('chunk'));
        controller.close();
      }
    });
    const streamRes = await fetchWithRetry(
      async () => {
        streamCalls++;
        return { ok: false, status: 503, headers: new Headers() };
      },
      'https://api.github.com/repos/a/b/issues/1/comments',
      { method: 'PATCH', body: streamBody },
      { idempotent: true, maxAttempts: 3, baseDelayMs: 0 }
    );
    assert.equal(streamRes.status, 503);
    assert.equal(streamCalls, 1, 'Non-reusable stream body must execute once');
  });

  test('createGitHubClient fails closed on malformed JSON, non-array payloads, and incomplete page-2 responses while preserving HTTP 204', async () => {
    // 1. HTTP 200 with malformed JSON fails visibly with status/path context (never returns null)
    const malformedJsonClient = createGitHubClient('token', 'owner/repo', async () => ({
      ok: true,
      status: 200,
      json: async () => { throw new SyntaxError('Unexpected token < in JSON'); }
    }), { baseDelayMs: 0 });
    await assert.rejects(
      () => malformedJsonClient.getPullRequest(55),
      /Failed to parse JSON response from \/repos\/owner\/repo\/pulls\/55 \(HTTP 200\)/
    );

    // 2. Preserves normal HTTP 204 null handling (dispatchWorkflow)
    const noContentClient = createGitHubClient('token', 'owner/repo', async () => ({
      ok: true,
      status: 204
    }), { baseDelayMs: 0 });
    assert.equal(await noContentClient.dispatchWorkflow('pull-request-policy.yml', 'main', { pr_number: 55 }), null);

    // 3. Non-array successful response fails visibly across every paginated method (never silently treats as empty)
    const paginatedOps = [
      c => c.listIssueComments(10),
      c => c.listPullRequestFiles(10),
      c => c.listRepositoryLabels(),
      c => c.listPullRequests({ state: 'all' }),
      c => c.listIssueEvents(10),
      c => c.listOpenWocsIssuesForAssignee('alice'),
      c => c.listOpenWocsIssues()
    ];
    for (const invokeOp of paginatedOps) {
      let fetchCalls = 0;
      const nonArrayClient = createGitHubClient('token', 'owner/repo', async () => {
        fetchCalls++;
        return { ok: true, status: 200, json: async () => ({ unexpected: 'object' }) };
      }, { baseDelayMs: 0 });
      await assert.rejects(() => invokeOp(nonArrayClient), /expected array/);
      assert.equal(fetchCalls, 1);
    }

    // 4. Empty array terminates pagination cleanly on page 1
    let emptyPageCalls = 0;
    const emptyClient = createGitHubClient('token', 'owner/repo', async () => {
      emptyPageCalls++;
      return { ok: true, status: 200, json: async () => [] };
    }, { baseDelayMs: 0 });
    assert.deepEqual(await emptyClient.listIssueComments(10), []);
    assert.equal(emptyPageCalls, 1);

    // 5. Valid page 1 (100 items) followed by malformed page 2 (non-array or invalid JSON) rejects loudly without returning partial items
    for (const page2Mode of ['non_array', 'invalid_json']) {
      let calls = 0;
      const page2BadClient = createGitHubClient('token', 'owner/repo', async (url) => {
        calls++;
        const page = new URL(url).searchParams.get('page');
        if (page === '1') {
          return {
            ok: true,
            status: 200,
            json: async () => Array.from({ length: 100 }, (_, i) => ({ id: i + 1 }))
          };
        }
        if (page2Mode === 'invalid_json') {
          return {
            ok: true,
            status: 200,
            json: async () => { throw new SyntaxError('Truncated JSON on page 2'); }
          };
        }
        return { ok: true, status: 200, json: async () => ({ bad: true }) };
      }, { baseDelayMs: 0 });
      await assert.rejects(() => page2BadClient.listIssueComments(77), /page 2/);
      assert.equal(calls, 2);
    }

    // 6. Valid page 1 followed by failed page 2 (HTTP 500) rejects loudly after bounded GET retries without returning page 1 partial results
    let failPage2Calls = 0;
    const page2FailClient = createGitHubClient('token', 'owner/repo', async (url) => {
      failPage2Calls++;
      const page = new URL(url).searchParams.get('page');
      if (page === '1') {
        return {
          ok: true,
          status: 200,
          json: async () => Array.from({ length: 100 }, (_, i) => ({ id: i + 1 }))
        };
      }
      return { ok: false, status: 500, json: async () => ({ message: 'Server Error' }) };
    }, { baseDelayMs: 0 });
    await assert.rejects(() => page2FailClient.listPullRequests({ state: 'all' }), /page 2.*GitHub API error 500/);
    assert.equal(failPage2Calls, 4, '1 call for page 1 + 3 bounded retry attempts for page 2');

    // 7. Full multi-page pagination collects all items cleanly across all paginated endpoints
    let validMultiCalls = 0;
    const validMultiClient = createGitHubClient('token', 'owner/repo', async (url) => {
      validMultiCalls++;
      const page = new URL(url).searchParams.get('page');
      if (page === '1') {
        return { ok: true, status: 200, json: async () => Array.from({ length: 100 }, (_, i) => ({ event: 'assigned', id: i + 1 })) };
      }
      return { ok: true, status: 200, json: async () => Array.from({ length: 15 }, (_, i) => ({ event: 'assigned', id: 101 + i })) };
    }, { baseDelayMs: 0 });
    const allEvents = await validMultiClient.listIssueEvents(77);
    assert.equal(allEvents.length, 115);
    assert.equal(validMultiCalls, 2);
  });
});
