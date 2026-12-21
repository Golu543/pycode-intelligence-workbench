import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';

const WORKFLOWS_DIR = '.github/workflows';

/**
 * Explicit allowlist of workflows permitted to use `pull_request_target`.
 * Every allowlisted workflow must strictly run trusted base-branch code only,
 * declare least-privilege permissions, and never check out or execute untrusted PR code.
 */
export const ALLOWED_PULL_REQUEST_TARGET_WORKFLOWS = new Set([
  'pull-request-policy.yml',
  'pull-request-intake.yml'
]);

function extractWorkflowJobBlock(content, jobName) {
  const escapedName = jobName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const lines = content.split(/\r?\n/);
  const headerPattern = new RegExp(`^  ${escapedName}:\\s*$`);
  const nextJobPattern = /^  [a-zA-Z0-9_-]+:\s*$/;

  const startIdx = lines.findIndex(line => headerPattern.test(line));
  if (startIdx === -1) {
    return '';
  }

  let endIdx = lines.length;
  for (let i = startIdx + 1; i < lines.length; i++) {
    if (nextJobPattern.test(lines[i])) {
      endIdx = i;
      break;
    }
  }

  return lines.slice(startIdx, endIdx).join('\n');
}

export function validateWorkflowContent(file, content, filePath = path.join(WORKFLOWS_DIR, file)) {
  const logs = [];
  const errors = [];

  logs.push(`\nChecking ${filePath}:`);

  // 1. Check for pull_request_target using strict allowlist and security invariants
  if (ALLOWED_PULL_REQUEST_TARGET_WORKFLOWS.has(file)) {
    if (content.includes('pull_request_target')) {
      const hasBaseRefCheckout = content.includes('ref: ${{ github.base_ref || github.event.repository.default_branch }}');
      const hasHeadShaCheckout = /ref:\s*.*\bhead\.sha\b/.test(content) || /\bgithub\.event\.pull_request\.head\b/.test(content);
      const executesUntrustedBuild = /\b(npm\s+ci|npm\s+install|uv\s+sync|pytest|next\s+build)\b/.test(content);

      if (hasBaseRefCheckout && !hasHeadShaCheckout && !executesUntrustedBuild) {
        logs.push(`  ✔ Hardened pull_request_target used (allowlisted; executes only trusted base ref, no PR code checkout or build)`);
      } else {
        errors.push(`  ❌ Insecure pull_request_target in ${file}: must checkout base_ref only, never untrusted head SHA or execute PR code!`);
      }
    } else {
      errors.push(`  ❌ ${file} expected to use hardened pull_request_target!`);
    }
  } else if (content.includes('pull_request_target')) {
    errors.push(`  ❌ Forbidden trigger: pull_request_target detected in non-allowlisted workflow ${file}!`);
  } else {
    logs.push(`  ✔ No pull_request_target used`);
  }

  // 1b. Check repository-wide concurrency queue for issue-commands.yml
  if (file === 'issue-commands.yml') {
    const hasRepoConcurrency = content.includes('group: issue-commands-${{ github.repository }}');
    const hasQueueMax = content.includes('queue: max');
    const hasCancelFalse = content.includes('cancel-in-progress: false');
    if (hasRepoConcurrency && hasQueueMax && hasCancelFalse) {
      logs.push(`  ✔ Repository-wide concurrency queue (group: issue-commands-\${{ github.repository }}, queue: max, cancel-in-progress: false) verified`);
    } else {
      errors.push(`  ❌ issue-commands.yml must specify repository-wide concurrency group (issue-commands-\${{ github.repository }}), queue: max, and cancel-in-progress: false!`);
    }
  }

  // 1c. Check CI workflow defines Maintainer Automation Tests job
  if (file === 'pull-request-ci.yml') {
    if (content.includes('name: Maintainer Automation Tests')) {
      logs.push(`  ✔ Dedicated Maintainer Automation Tests job verified`);
    } else {
      errors.push(`  ❌ pull-request-ci.yml must define Maintainer Automation Tests job!`);
    }
  }

  // 1d. Check shared repository-wide concurrency queue and triggers for issue-assignment-expiry.yml
  if (file === 'issue-assignment-expiry.yml') {
    const hasRepoConcurrency = content.includes('group: issue-commands-${{ github.repository }}');
    const hasQueueMax = content.includes('queue: max');
    const hasCancelFalse = content.includes('cancel-in-progress: false');
    const hasSchedule = content.includes('schedule:') && content.includes('cron:');
    const hasDispatch = content.includes('workflow_dispatch:');

    if (hasRepoConcurrency && hasQueueMax && hasCancelFalse && hasSchedule && hasDispatch) {
      logs.push(`  ✔ Shared repository-wide concurrency queue and schedule/dispatch triggers verified`);
    } else {
      errors.push(`  ❌ issue-assignment-expiry.yml must specify shared concurrency (issue-commands-\${{ github.repository }}), queue: max, cancel-in-progress: false, schedule, and workflow_dispatch!`);
    }
  }

  // 1e. Check PR summary workflow is isolated from PR intake and retains required permissions
  if (file === 'pull-request-summary.yml') {
    const hasPullRequestsWrite = /pull-requests:\s*write/.test(content);
    const hasIssuesWrite = /issues:\s*write/.test(content);
    const hasActionsRead = /actions:\s*read/.test(content);
    const hasContentsRead = /contents:\s*read/.test(content);
    const runsSummaryScript = content.includes('node .github/scripts/pr-summary.mjs');
    const coupledToIntake = content.includes('pr-intake.mjs');

    if (hasPullRequestsWrite && !hasIssuesWrite && hasActionsRead && hasContentsRead && runsSummaryScript && !coupledToIntake) {
      logs.push(`  ✔ Isolated CI summary contract verified (decoupled from pr-intake.mjs, least-privilege permissions)`);
    } else {
      errors.push(`  ❌ pull-request-summary.yml must run pr-summary.mjs independently of pr-intake.mjs with contents: read, actions: read, and pull-requests: write, without issues: write!`);
    }
  }

  // 1f. Check PR intake workflow triggers, trusted permissions (issues/pull-requests: write), and isolation
  if (file === 'pull-request-intake.yml') {
    const hasOpened = /\-\s*opened\b/.test(content);
    const hasReopened = /\-\s*reopened\b/.test(content);
    const hasDispatch = content.includes('workflow_dispatch:');
    const hasContentsRead = /\bcontents:\s*read\b/.test(content);
    const hasIssuesWrite = /\bissues:\s*write\b/.test(content);
    const hasPullRequestsWrite = /\bpull-requests:\s*write\b/.test(content);
    const hasPermissionDowngradeOrExcess =
      /\bpull-requests:\s*read\b/.test(content) ||
      /\bissues:\s*read\b/.test(content) ||
      /\bcontents:\s*write\b/.test(content);
    const runsIntakeScript = content.includes('node .github/scripts/pr-intake.mjs');

    if (
      hasOpened &&
      hasReopened &&
      hasDispatch &&
      hasContentsRead &&
      hasIssuesWrite &&
      hasPullRequestsWrite &&
      !hasPermissionDowngradeOrExcess &&
      runsIntakeScript
    ) {
      logs.push(`  ✔ Independent PR intake workflow (opened/reopened/dispatch, contents: read, issues: write, pull-requests: write, pr-intake.mjs) verified`);
    } else {
      errors.push(`  ❌ pull-request-intake.yml must trigger on opened/reopened/workflow_dispatch, declare contents: read, issues: write & pull-requests: write (never read-only), and execute pr-intake.mjs!`);
    }
  }

  // 1g. Check PR labeler workflow triggers, trusted checkout, and write permissions for issues & pull-requests
  if (file === 'pull-request-labeler.yml') {
    const workflowCallBlock = content.match(/workflow_call:\s*inputs:([\s\S]*?)(?=\n  workflow_dispatch:|\n[^ ]|$)/)?.[1] || '';
    const workflowDispatchBlock = content.match(/workflow_dispatch:\s*inputs:([\s\S]*?)(?=\n  [a-zA-Z_-]+:|\n[^ ]|$)/)?.[1] || '';
    const callPrNumberIsString = /pr_number:[\s\S]*?required:\s*true[\s\S]*?type:\s*string/.test(workflowCallBlock);
    const dispatchPrNumberIsNumber = /pr_number:[\s\S]*?required:\s*true[\s\S]*?type:\s*number/.test(workflowDispatchBlock);
    const hasWorkflowCall = content.includes('workflow_call:');
    const hasDispatch = content.includes('workflow_dispatch:');
    const hasBaseCheckout = content.includes('ref: ${{ github.base_ref || github.event.repository.default_branch }}');
    const hasContentsRead = /\bcontents:\s*read\b/.test(content);
    const hasIssuesWrite = /\bissues:\s*write\b/.test(content);
    const hasPullRequestsWrite = /\bpull-requests:\s*write\b/.test(content);
    const hasReadDowngrade = /\bissues:\s*read\b/.test(content) || /\bpull-requests:\s*read\b/.test(content);
    const runsLabelerScript = content.includes('node .github/scripts/pr-labeler.mjs');

    if (hasWorkflowCall && hasDispatch && callPrNumberIsString && dispatchPrNumberIsNumber && hasBaseCheckout && hasContentsRead && hasIssuesWrite && hasPullRequestsWrite && !hasReadDowngrade && runsLabelerScript) {
      logs.push(`  ✔ Reusable PR labeler workflow (workflow_call/dispatch, base checkout, contents: read, issues: write, pull-requests: write, pr-labeler.mjs) verified`);
    } else {
      errors.push(`  ❌ pull-request-labeler.yml must support workflow_call & workflow_dispatch, check out trusted base ref, declare contents: read, issues: write & pull-requests: write (never read-only), and run pr-labeler.mjs!`);
    }
  }

  // 1h. Check PR policy workflow deterministic sequencing, label triggers, job permissions, and fail-closed dependency handling
  if (file === 'pull-request-policy.yml') {
    const hasLabeled = /\-\s*labeled\b/.test(content);
    const hasUnlabeled = /\-\s*unlabeled\b/.test(content);
    const usesLabeler = content.includes('uses: ./.github/workflows/pull-request-labeler.yml');
    const hasPolicyNeeds = /needs:\s*\[?\s*label-pr\b/.test(content);
    const runsPolicyScript = content.includes('node .github/scripts/pr-policy.mjs');
    const hasCancelFalse = content.includes('cancel-in-progress: false');
    const jobSkipsOnDependencyFailure = /needs\.label-pr\.result\s*==\s*['"]skipped['"]\s*\)\s*\}\}/.test(
      content.split('\n').find(l => /^\s*if:/.test(l) && l.includes('needs.label-pr.result')) || ''
    );
    const hasNotCancelledJobIf = /validate-policy:[\s\S]*?\bif:\s*\$\{\{\s*!cancelled\(\)\s*\}\}/.test(content);
    const hasDependencyGateStep = /needs\.label-pr\.result\s*!=\s*['"]success['"]\s*&&\s*needs\.label-pr\.result\s*!=\s*['"]skipped['"]/.test(content);

    const labelPrJob = extractWorkflowJobBlock(content, 'label-pr');
    const hasNormalizedPrNumber =
      /pr_number:\s*\$\{\{\s*format\('\{0\}',\s*github\.event\.pull_request\.number\s*\|\|\s*inputs\.pr_number\)\s*\}\}/.test(labelPrJob);
    const labelPrPermissionsOk =
      /\bcontents:\s*read\b/.test(labelPrJob) &&
      /\bissues:\s*write\b/.test(labelPrJob) &&
      /\bpull-requests:\s*write\b/.test(labelPrJob) &&
      !/\bcontents:\s*write\b/.test(labelPrJob) &&
      !/\bissues:\s*read\b/.test(labelPrJob) &&
      !/\bpull-requests:\s*read\b/.test(labelPrJob);

    const validatePolicyJob = extractWorkflowJobBlock(content, 'validate-policy');
    const validatePolicyReadOnly =
      /\bcontents:\s*read\b/.test(validatePolicyJob) &&
      /\bpull-requests:\s*read\b/.test(validatePolicyJob) &&
      /\bissues:\s*read\b/.test(validatePolicyJob) &&
      !/:\s*write\b/.test(validatePolicyJob);

    if (
      hasLabeled &&
      hasUnlabeled &&
      usesLabeler &&
      hasPolicyNeeds &&
      runsPolicyScript &&
      hasCancelFalse &&
      !jobSkipsOnDependencyFailure &&
      hasNotCancelledJobIf &&
      hasDependencyGateStep &&
      labelPrPermissionsOk &&
      hasNormalizedPrNumber &&
      validatePolicyReadOnly
    ) {
      logs.push(`  ✔ Sequenced labeler (issues/pull-requests: write) -> fail-closed read-only policy validation architecture verified`);
    } else {
      errors.push(`  ❌ pull-request-policy.yml must grant label-pr contents: read + issues: write + pull-requests: write, keep validate-policy strictly read-only, preserve cancel-in-progress: false, use if: \${{ !cancelled() }} with dependency gate, and subscribe to labeled/unlabeled!`);
    }
  }

  // 2. Check permissions block and disallow broad write-all
  if (!content.includes('permissions:')) {
    errors.push(`  ❌ Missing top-level permissions block!`);
  } else if (/\bwrite-all\b/i.test(content)) {
    errors.push(`  ❌ Overly broad 'write-all' permission detected in ${file}!`);
  } else {
    logs.push(`  ✔ Explicit permissions defined`);
  }

  // 3. Check action pinning (must be 40-character commit SHA; local './' workflow calls permitted)
  const usesMatches = content.matchAll(/uses:\s*([^\s#]+)(?:\s*#\s*([^\s\r\n]+))?/g);
  for (const match of usesMatches) {
    const actionRef = match[1];
    const commentTag = match[2];

    if (actionRef.startsWith('./')) {
      logs.push(`  ✔ Local reusable workflow call: ${actionRef}`);
      continue;
    }

    const parts = actionRef.split('@');
    if (parts.length === 2) {
      const [actionName, ref] = parts;
      const isSha = /^[0-9a-f]{40}$/i.test(ref);
      if (!isSha) {
        errors.push(`  ❌ Unpinned action: ${actionRef}. Must use 40-character full commit SHA.`);
      } else {
        logs.push(`  ✔ Pinned action: ${actionName}@${ref.substring(0, 7)} (${commentTag || 'no tag comment'})`);
      }
    }
  }

  // 4. Check for dangerous shell interpolation
  const lines = content.split(/\r?\n/);
  let inRun = false;
  let fileShellErrors = false;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (/^\s*run:\s*/.test(line)) {
      inRun = true;
    } else if (/^\s*[a-zA-Z0-9_-]+:/.test(line)) {
      inRun = false;
    }

    if (inRun && /\${{\s*github\.event\.(comment|issue|pull_request)\./i.test(line)) {
      errors.push(`  ❌ Dangerous inline expression in shell run block at line ${i + 1}: ${line}`);
      fileShellErrors = true;
    }
  }
  if (!fileShellErrors) {
    logs.push(`  ✔ Safe shell execution (zero untrusted event interpolations)`);
  }

  return {
    valid: errors.length === 0,
    logs,
    errors
  };
}

function validateWorkflows() {
  const files = fs.readdirSync(WORKFLOWS_DIR).filter(f => f.endsWith('.yml') || f.endsWith('.yaml'));
  console.log(`Validating ${files.length} workflow files in ${WORKFLOWS_DIR}...`);

  let hasErrors = false;

  for (const file of files) {
    const filePath = path.join(WORKFLOWS_DIR, file);
    const content = fs.readFileSync(filePath, 'utf8');
    const result = validateWorkflowContent(file, content, filePath);

    for (const msg of result.logs) {
      console.log(msg);
    }
    for (const err of result.errors) {
      console.error(err);
      hasErrors = true;
    }
  }

  // 5. Run external workflow syntax linter (actionlint) if available on PATH
  console.log('\nChecking workflow syntax with actionlint (if available)...');
  try {
    execSync('actionlint', { stdio: ['ignore', 'pipe', 'pipe'], encoding: 'utf8' });
    console.log('  ✔ actionlint validation PASSED with 0 syntax or schema errors.');
  } catch (err) {
    const errorText = `${err.stderr || ''} ${err.stdout || ''} ${err.message || ''}`;
    if (err.code === 'ENOENT' || errorText.includes('is not recognized') || errorText.includes('not found')) {
      console.log('  ℹ actionlint is not installed in this environment; structural validation handled via Node.js rules.');
    } else {
      console.error('  ❌ actionlint detected workflow syntax errors:');
      console.error(err.stdout || err.stderr || err.message);
      hasErrors = true;
    }
  }

  if (hasErrors) {
    console.error('\nWorkflow validation FAILED.');
    process.exit(1);
  } else {
    console.log('\nAll workflow files PASSED security and pinning validation.');
  }
}

if (process.argv[1]?.endsWith('validate-workflows.mjs')) {
  validateWorkflows();
}
