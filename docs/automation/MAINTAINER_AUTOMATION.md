# GitHub Maintainer Automation & Repository Governance

This document describes the design, architecture, security model, and operational procedures for the GitHub Actions maintainer automation system implemented in `KartikeyG-world/pycode-intelligence-workbench`.

The automation system supports **Winter of Code Social (WOCS) 2026** participation, eliminates manual administration of contributor onboarding and issue assignment, enforces pull-request contribution policies, runs comprehensive multi-version CI, and isolates privileged reporting operations.

---

## 1. System Architecture

The automation system is constructed exclusively from native GitHub Actions, the GitHub REST API (v2022-11-28), and zero-dependency Node.js ES modules. It introduces no external bot servers, databases, webhooks, or personal access tokens (PATs).

```text
                                      GitHub Events
                                            |
   +--------------------+-------------------+-------------------+--------------------+
   |                    |                   |                   |                    |
   v                    v                   v                   v                    v
issues.opened  issue_comment.created  pull_request.*   pull_request_target    workflow_run.completed
   |                    |                   |                   |                    |
   v                    v                   v                   +-----------+        v
[issue-intake]  [issue-commands]    [pull-request-ci]           |           |  [pull-request-summary]
   |                    |                   |                   v           v        |
   |                    +--- /claim         |          [pr-intake]  [pr-policy]      |
   |                    +--- /assign        |               |           |            |
   |                    +--- /unclaim       |               |           +-> [pr-labeler (workflow_call)]
   |                    +--- /status        |               |           |            |
   |                    +--- /help          |               |           v            |
   |                    +--- /level 1/2/3   |               |   Validate Policy      |
   |                                        |               |   (Needs Labeler)      |
   v                                        v               v                        v
Welcome Comment                     Run Matrix CI    Welcome + WhatsApp       Update CI Summary
(Trusted Marker)                    (Read-Only)      (Decoupled from CI)      (Fork-Safe SHA Match)
```

### Automation Workflows Overview

| Workflow | File | Trigger Event | Primary Purpose | Permissions |
|---|---|---|---|---|
| **Issue Intake** | `.github/workflows/issue-intake.yml` | `issues: [opened]` | Post welcoming comment with assignment & WOCS policies | `issues: write`, `contents: read` |
| **Issue Commands** | `.github/workflows/issue-commands.yml` | `issue_comment: [created]` | Process `/claim`, `/assign`, `/unclaim`, `/status`, `/help`, and maintainer `/level` | `issues: write`, `pull-requests: read`, `contents: read`, `actions: write` |
| **Issue Assignment Expiry** | `.github/workflows/issue-assignment-expiry.yml` | `schedule: [0 * * * *]`, `workflow_dispatch` | Scan and release expired automated assignments exceeding 6-day (144h) deadline without qualifying PR | `issues: write`, `pull-requests: read`, `contents: read` |
| **Pull Request CI** | `.github/workflows/pull-request-ci.yml` | `pull_request: [opened, synchronize, reopened, ready_for_review]` | Run backend test matrices (Python 3.11, 3.13), PostgreSQL migration verification, frontend checks (lint, tsc, build), and maintainer automation tests | `contents: read` |
| **Pull Request Intake** | `.github/workflows/pull-request-intake.yml` | `pull_request_target: [opened, reopened]`, `workflow_dispatch: [pr_number]` | Independently post PR contributor welcome comment with guidelines, next steps, and official WhatsApp invitation | `contents: read`, `issues: write`, `pull-requests: read` |
| **Pull Request Labeler** | `.github/workflows/pull-request-labeler.yml` | `workflow_call: [pr_number]`, `workflow_dispatch: [pr_number]` | Declaratively label changed file categories (`.github/labeler.yml`) and propagate allowlisted linked-issue labels (`wocs`, `bug`, `enhancement`, `documentation`, `accessibility`) | `contents: read`, `issues: write`, `pull-requests: read` |
| **Pull Request Policy** | `.github/workflows/pull-request-policy.yml` | `pull_request_target: [opened, synchronize, reopened, edited, ready_for_review, labeled, unlabeled]`, `workflow_dispatch: [pr_number, run_labeler]` | Deterministically run `label-pr` (`pull-request-labeler.yml`) before `validate-policy`, then enforce branch target, issue linkage, assignment, AI disclosure, and WOCS labels | Top-level: `contents: read`, `pull-requests: read`, `issues: write`; `validate-policy` job narrows to `issues: read` |
| **Pull Request Summary** | `.github/workflows/pull-request-summary.yml` | `workflow_run: [completed]` on `Pull Request CI` | Post/update consolidated CI summary comment using SHA-verified PR resolution (supports both same-repo and fork PRs; decoupled from PR onboarding) | `contents: read`, `actions: read`, `pull-requests: write` |

---

## 1A. Pull Request Onboarding, Automatic Labeling & CI Summary

### Independent PR Contributor Onboarding (`pull-request-intake.yml` + `pr-intake.mjs`)
- **Decoupled from CI Completion:** PR onboarding runs directly on `pull_request_target` (`opened`, `reopened`) and `workflow_dispatch` (`pr_number`), completely independent of `Pull Request CI` and `Pull Request Summary`. Failures in CI jobs or summary generation cannot suppress contributor onboarding, and first-time fork PRs awaiting CI approval still receive onboarding immediately.
- **Bot Filtering & Idempotency:** Ignores bot accounts (`type === 'Bot'` or `*[bot]`). Scans all comment pages (`per_page=100`) for `<!-- pycode-pr-intake:v1 -->` authored strictly by `github-actions[bot]` (`isTrustedBotComment()`). User-supplied copies of the marker cannot suppress the official welcome message.
- **Content:** Links `CONTRIBUTING.md`, explains that CI and policy validation run independently (without falsely claiming CI has already finished), outlines template/review next steps, and includes the official Code Social WhatsApp group invitation (`WHATSAPP_GROUP_URL`).

### Declarative Automatic PR Labeling (`pull-request-labeler.yml` + `pr-labeler.mjs` + `.github/labeler.yml`)
- **Changed-File Classification:** `.github/labeler.yml` defines the single declarative path-matching ruleset covering `frontend`, `backend`, `analyzer`, `tests`, `documentation` (reusing the repository's existing `documentation` label instead of duplicating `docs`), `automation`, `dependencies`, and `security` (scoped specifically to security-boundary `pull_request_target` workflows, policy/auth/provenance scripts, `backend/app/core/**`, and `ast_parser.py`, leaving routine workflow edits under `automation` alone).
- **Idempotent Label Bootstrap & Verification:** Before calling `addLabels`, `pr-labeler.mjs` queries `GET /repos/{owner}/{repo}/labels`. Any missing configured category label from `CATEGORY_LABEL_DEFINITIONS` is created idempotently (`POST /repos/{owner}/{repo}/labels`) without overwriting existing label colors or descriptions, cleanly reconciling concurrent `422 already_exists` races via a follow-up label query. API failures or still-missing labels are reported explicitly (`partial: true` and non-zero exit in CLI) rather than silently reporting clean success.
- **Linked-Issue Propagation (Allowlisted Only):**
  - Parses closing references (`Closes #N`, `Fixes #N`, `Resolves #N`). Malformed references and ambiguous multiple linked issues are logged as explicit warnings and skipped without fabricating `wocs`.
  - Verifies via `GET /issues/{number}` that the linked target exists and is an issue (`!linkedIssue.pull_request`).
  - Propagates **only** allowlisted labels: `wocs`, `bug`, `enhancement`, `documentation`, `accessibility`. Administrative labels (`good first issue`, `help wanted`, `duplicate`, `invalid`, `wontfix`, `question`, `good-pr`) never propagate.
- **Maintainer-Controlled Difficulty Levels:** `pr-labeler.mjs` **never** infers, copies, adds, or overwrites `level 1`, `level 2`, or `level 3`. Difficulty classification remains strictly controlled by authorized maintainers via `/level <1|2|3>` in `issue-commands.yml`.
- **Additive Idempotency:** Only missing labels are added; manually applied labels and difficulty labels are never removed or overwritten.

### Deterministic Labeler -> Policy Synchronization
- Inside `pull-request-policy.yml`, the `label-pr` job invokes `.github/workflows/pull-request-labeler.yml` (`workflow_call`) on `opened`, `synchronize`, `reopened`, `edited`, and `ready_for_review`.
- `validate-policy` declares `needs: [label-pr]` with `if: ${{ !cancelled() }}` and a preliminary dependency gate (`Verify Automatic Labeler Dependency`). When `label-pr` succeeds or is intentionally skipped (`labeled`/`unlabeled` or `workflow_dispatch` with `run_labeler: false`), `Validate Contribution & WOCS Policy` proceeds normally; if `label-pr` fails, `Validate Contribution & WOCS Policy` explicitly fails rather than being silently skipped.
- Subscribing `pull-request-policy.yml` to `labeled` and `unlabeled` (where `label-pr` is skipped) ensures manual label edits in the GitHub UI immediately re-evaluate policy without re-triggering category labeling.
- Maintainer `/level 1|2|3` commands continue to dispatch `pull-request-policy.yml` directly via `workflow_dispatch` (where `run_labeler` defaults to `false`).

### Fork-Safe PR CI Summary (`pull-request-summary.yml` + `pr-summary.mjs`)
- **SHA-Verified PR Discovery (`.github/scripts/lib/workflow-run-pr.mjs`):** GitHub omits `workflow_run.pull_requests` for fork pull requests. When `workflow_run.pull_requests` is empty (or lacks a verified commit SHA), `resolvePullRequestFromWorkflowRun()` queries GitHub REST API (`?state=open&head=<owner>:<branch>` and paginated fallback), requiring an exact, unambiguous match against `workflow_run.head_sha`. Unverified or ambiguous associations skip cleanly with a diagnostic log without guessing.
- **Spoof-Resistant Marker Updates:** Searches all comment pages for `<!-- pycode-pr-ci-summary -->` authored strictly by `github-actions[bot]` (`isTrustedBotComment()`).
- **Method-Aware Bounded API Retries & Reconciliation:** Safe read requests (`GET`, `HEAD`) use bounded exponential backoff (`fetchWithRetry`, max 3 attempts, honoring `Retry-After`) on transient network errors, `408`, `429`, and `5xx`, while permanent client/auth errors (`400`/`401`/`403`/`404`/`422`) fail immediately. Mutating requests (`POST`, `PATCH`, `PUT`, `DELETE`) never retry automatically unless explicitly marked `{ idempotent: true }` (strictly limited to additive label application and deterministic full-body comment replacement). Comment creation (`createCommentWithMarkerReconciliation` and `pr-summary.mjs`) reconciles complete paginated comment history on ambiguous/transient errors before permitting at most one recovery `POST`, and never issues a third `POST` if recovery also fails ambiguously.

---

## 2. Supported Commands & Usage

Commands are parsed with strict token-level matching. Commands embedded in ordinary discussion text, blockquotes, or markdown code blocks are ignored.

### Contributor Commands (Issue Comments Only)

#### `/claim` or `/assign`
- **Action:** Requests formal assignment for the issue.
- **Pre-conditions Verified Before Assignment:**
  1. The issue is currently open and unlocked.
  2. The issue has the exact `wocs` label.
  3. The issue has exactly one approved difficulty label (`level 1`, `level 2`, or `level 3`).
  4. The issue has no current assignee.
  5. The requesting contributor does not already hold **three active assigned WOCS issues** in this repository (maximum limit: 3).
  6. The user is assignable via GitHub API.
- **Six-Day PR Submission Deadline & Assignment Marker:**
  - Upon successful assignment confirmation, the bot records a versioned machine-readable metadata marker (`<!-- wocs-auto-assignment:v1 assignee=... assigned_at=... expires_at=... -->`) in the confirmation comment.
  - The contributor receives **six days (exactly 144 hours)** from assignment to submit a qualifying pull request linked to the issue.
  - The automated expiry scanner runs on an hourly cron schedule (`0 * * * *`). Assignments exceeding 144 hours without a qualifying PR are released on the next successful scan following the deadline, subject to GitHub Actions availability.
  - The confirmation includes a direct link to the official Code Social WhatsApp coordination group with instructions to join immediately.
- **Cross-Issue & Single-Contributor Concurrency Guarantee:** Uses a single repository-wide GitHub Actions concurrency group (`group: issue-commands-${{ github.repository }}`) configured with `queue: max` and `cancel-in-progress: false`.
  - **Cross-Issue Protection:** Because the queue is serialized at the repository level rather than per-issue, simultaneous claims submitted by the same contributor on different issues cannot race or bypass the 3-active-WOCS-issue limit. The subsequent request is serialized until the earlier completes its assignment and updates GitHub state, ensuring the second request re-evaluates the fresh quota and is rejected once 3 active issues are reached.
  - **Shared Expiry Serialization:** The scheduled assignment expiry scanner (`issue-assignment-expiry.yml`) shares the exact same concurrency group, ensuring that expiry scanning and unassignment cannot race with `/claim`, `/assign`, or `/unclaim`.
  - **Safe Expiry Verification & Failure Boundary:**
    - Prior to unassigning, the scanner confirms the presence of trusted bot metadata, checks issue-event actors, checks for qualifying timely PRs, persists an assignment-specific expiry operation record, re-verifies issue state, and re-evaluates both issue events and fresh PR snapshots immediately before destructive removal. These final checks significantly reduce race risks, though separate GitHub API calls cannot eliminate changes occurring after the final read.
    - Manual maintainer assignments and voluntary contributor `/unclaim` actions are strictly exempted from automatic expiry.
    - If event history, actors, or PR protection cannot be definitively established, the scanner fails safely without modifying assignees.
  - **Verification Flow:** The bot re-fetches the issue state, verifies that no assignee exists, queries the contributor's paginated active WOCS issue list across all pages (100 items per page, excluding PRs), executes the assignment API call, and verifies the final updated assignee list.
  - **Queue Ordering & Operational Characteristics:**
    - Bot-triggered issue commands sharing the concurrency group are serialized.
    - GitHub Actions queue ordering is based on when a workflow run transitions into a waiting state, not necessarily the exact event dispatch timestamp. Ordering by dispatch timestamp is not guaranteed by GitHub.
    - The concurrency queue permits up to 100 pending runs. Additional runs initiated when the queue is at capacity are cancelled.
    - Manual assignments made through the GitHub web UI operate outside this workflow concurrency group.
    - Post-assignment verification detects certain out-of-band assignment conflicts, but this is not an atomic database transaction. If an out-of-band manual assignment occurs concurrently, the bot catches the conflict during post-assignment verification and fails safely with an informative rejection message rather than claiming success.
- **Paginated Active Issue Limit Check:** Queries the GitHub REST API across all pages (`per_page=100`) to count active open WOCS issues assigned to the requester, strictly excluding pull requests and non-WOCS tasks.

#### `/unclaim`
- **Action:** Releases the assignment of the currently assigned contributor.
- **Rules:**
  - Only the currently assigned contributor can unclaim themselves.
  - Unclaim attempts by non-assignees are rejected.
  - Serialized via the same repository-wide concurrency queue so simultaneous claims and unclaims cannot invalidate quota checks.
  - Re-fetches state before and after unassignment to confirm completion.

#### `/status`
- **Action:** Reports issue state, lock status, current assignee, WOCS label presence, difficulty level, and whether the issue is open for claiming (with reasons if blocked).
- **Requester Eligibility Reporting:** Separately reports the requester's personal claim eligibility under the 3-active-WOCS-issue limit, clearly distinguishing issue availability from personal quota status.

#### `/help`
- **Action:** Displays command usage instructions and policy reminders.

### Maintainer-Only Commands (Pull Request Comments Only)

#### `/level 1`, `/level 2`, `/level 3`
- **Action:** Sets the WOCS difficulty label on an eligible pull request.
- **Permission Verification:** The command author's actual repository permission is verified via the GitHub Collaborators API.
  - Default authorized roles: `admin`, `maintain`, and `write`.
  - Collaborators with `triage` permissions are **not** authorized by default to assign WOCS levels, preventing unauthorized scoring. Triage authorization requires explicit repository configuration (`allowTriageRole: true` or environment variable `ALLOW_TRIAGE_WOCS_LEVEL=true`).
- **Label Synchronization:**
  1. Identifies the linked issue from the PR body (e.g. `Closes #123`).
  2. Verifies the linked issue has `wocs` and is assigned to the PR author.
  3. Adds the exact `wocs` label and `level <X>` to the PR.
  4. Removes conflicting difficulty labels (`level 1`, `level 2`, or `level 3` if different).
  5. **Automated Policy Re-Evaluation:** Triggers a `workflow_dispatch` of `pull-request-policy.yml` targeting the PR number so the policy check is automatically re-evaluated without requiring an empty commit or manual workflow re-run.
  6. Publishes a confirmation comment indicating label update and policy dispatch status.

---

## 3. Pull Request Policy Rules

The `Pull Request Policy` workflow (`.github/workflows/pull-request-policy.yml`) enforces repository invariants and WOCS compliance:

1. **Target Branch:** Pull requests must target `main`.
2. **Draft PR Handling:** Draft pull requests skip strict body and label validation until marked "Ready for review".
3. **Linked Issue:** Must contain a standard GitHub closing keyword linking an open issue (`Closes #123`, `Fixes #123`, `Resolves #123`).
4. **Assignment Verification:** The linked issue must currently be assigned to the pull request author.
5. **Issue Assignment Confirmation:** The PR template checkbox `- [x] I confirm that this issue was formally assigned to me...` must be checked.
6. **AI Assistance Disclosure:**
   - Exactly one of `- [x] No` or `- [x] Yes` must be selected.
   - Both ownership sub-confirmations must be checked.
7. **Technical Description:** Non-empty `Problem Addressed` and `Summary of Changes` sections (placeholder comments stripped).
8. **Verification Evidence:** Non-empty `Verification Commands & Environment` code block.
9. **WOCS Labels:** For PRs linked to WOCS issues, the PR must have `wocs` and exactly one of `level 1`, `level 2`, or `level 3`. If missing, an actionable check failure directs maintainers to comment `/level <1|2|3>`.
10. **Owner-Authored Maintenance Exemption:** A narrow, deliberate exception exists exclusively for the repository owner (`author_association === 'OWNER'`) when submitting non-WOCS administrative or infrastructure maintenance PRs. Under this exemption:
    - Target branch (`main`), AI disclosure, technical description, and verification sections remain strictly enforced.
    - Linked issue reference and contributor assignment confirmation checkboxes are waived with informative workflow annotations.
    - Full policy enforcement remains strictly non-negotiable for all external contributors, collaborators, and any WOCS-labeled pull request.

---

## 4. Security Model & Invariants

1. **Token Principle:** All workflows use the short-lived, repository-scoped `GITHUB_TOKEN` secret. No personal access tokens (PATs) or long-lived credentials are used.
2. **Read-Only Fork PRs:** Pull request CI runs under the safe `pull_request` event. Fork PRs receive a read-only token with zero repository secrets exposed.
3. **Hardened Privileged Workflows (`pull_request_target` Allowlist):** Only `.github/workflows/pull-request-policy.yml` and `.github/workflows/pull-request-intake.yml` (plus `pull-request-labeler.yml` called exclusively from `pull-request-policy.yml` via `workflow_call`) execute in privileged PR context. Every workflow executes exclusively from the trusted base branch (`ref: ${{ github.base_ref || github.event.repository.default_branch }}`). Security invariants:
   - Untrusted PR head code is **never** checked out (`head.sha` and `pull_request.head` checkouts are forbidden by `.github/scripts-tests/validate-workflows.mjs`).
   - Contributor-controlled scripts, packages, or binaries are never executed.
   - PR metadata is ingested strictly via trusted GitHub API endpoints or `GITHUB_EVENT_PATH`.
   - `validate-policy` narrows its job-level permissions to strictly read-only (`contents: read`, `pull-requests: read`, `issues: read`), while `label-pr` and `pull-request-intake.yml` restrict writes solely to `issues: write`.
4. **Privileged Summary Isolation:** The automated summary comment workflow (`pull-request-summary.yml`) uses `workflow_run` (which runs in the default branch context) and is strictly separated from PR onboarding. It:
   - Does not check out PR code.
   - Does not run PR scripts or commands.
   - Does not download or execute untrusted workflow artifacts.
   - Relies strictly on trusted GitHub API metadata (including SHA-verified fork PR resolution) and hardened job conclusion verification across all 5 expected jobs.
   - Implements paginated comment searching across all pages, verifies `isTrustedBotComment()` authorship, and fails closed if comment retrieval fails (preventing duplicate comment spam).
5. **Action Pinning & Node 24 Runtime:** All external GitHub Actions are pinned to full-length 40-character commit SHAs with semantic tag comments. Actions are upgraded to Node 24-compatible releases (`actions/checkout@v7.0.1`, `actions/setup-node@v7.1.0`, `actions/setup-python@v7.1.0`, `astral-sh/setup-uv@v10.4.0`) ahead of GitHub's scheduled Node 20 runner deprecation.
6. **No Shell Code Interpolation:** Untrusted comment text and issue bodies are never interpolated into shell scripts (`run: ... ${{ github.event... }}`). All dynamic payloads are accessed via Node.js parsing `process.env.GITHUB_EVENT_PATH`.

### Token Permissions Audit Across Workflows

Every workflow enforces explicit least-privilege permissions without repository administration privileges or personal access tokens (PATs):

| Workflow | Explicit Permissions Declared | Privilege Justification |
|---|---|---|
| `issue-intake.yml` | `contents: read`, `issues: write` | Post welcoming comment on new issues. |
| `issue-commands.yml` | `contents: read`, `issues: write`, `pull-requests: read`, `actions: write` | Assign issues, read PR details, update PR labels via issues API, and dispatch `pull-request-policy.yml` upon `/level` command. `actions: write` is strictly required by the GitHub Actions API for `workflow_dispatch`. |
| `issue-assignment-expiry.yml` | `contents: read`, `issues: write`, `pull-requests: read` | Release expired assignments via issues API, query repository pull requests to verify PR protection, and post expiry notifications. |
| `pull-request-ci.yml` | `contents: read` | Read-only matrix CI execution across Python 3.11/3.13, PostgreSQL migration, frontend, and maintainer automation tests. |
| `pull-request-intake.yml` | `contents: read`, `issues: write`, `pull-requests: read` | Post idempotent onboarding welcome comment on opened/reopened PRs from trusted base branch. |
| `pull-request-labeler.yml` | `contents: read`, `issues: write`, `pull-requests: read` | Inspect PR files and linked issue via REST API and apply verified category/allowlisted labels additively. |
| `pull-request-policy.yml` | Top-level: `contents: read`, `pull-requests: read`, `issues: write`; `validate-policy` job: `contents: read`, `pull-requests: read`, `issues: read` | Sequences `label-pr` before read-only `validate-policy`; re-evaluates on manual label changes and `/level` dispatches. |
| `pull-request-summary.yml` | `contents: read`, `actions: read`, `pull-requests: write` | Read CI run job conclusions from Actions API, resolve same-repo or fork PR via SHA verification, and post/update the pinned CI summary comment. |

---

## 5. Recommended GitHub Repository Configuration & Operational Invariants

After deploying these workflows, configure the following settings in GitHub:

### A. Mandatory External Deployment Prerequisite: GitHub Actions Event Policy for `pull_request_target`

> [!IMPORTANT]
> **Platform Policy Enforcement (December 2, 2026):**
> Because this repository is public, GitHub's default platform policy for public repositories will block workflows triggered by `pull_request_target` beginning December 2, 2026 unless an applicable GitHub Actions event policy explicitly permits it.
>
> This is an **external GitHub repository/organization setting** that cannot be configured merely via workflow YAML.
>
> **Required Maintainer Actions:**
> 1. Navigate to **Repository Settings > Actions > General > Event policies** (or Organization Settings if managed at org level).
> 2. Explicitly configure an event policy allowing `pull_request_target` workflows.
> 3. Where workflow-file targeting is supported by GitHub, scope the allow rule specifically to `.github/workflows/pull-request-policy.yml` and `.github/workflows/pull-request-intake.yml`.
> 4. Verify the configuration in GitHub Actions policy settings and policy insights before the December 2, 2026 enforcement cutoff.
> 5. **Status:** Outstanding external GitHub administrative action (cannot be verified or configured via repository Git files; `GET /actions/permissions` does not expose public event-policy allowlists).

### A1. Repository Category Label Bootstrap
`.github/labeler.yml` references category labels (`frontend`, `backend`, `analyzer`, `tests`, `documentation`, `automation`, `dependencies`, `security`). `pr-labeler.mjs` checks existing repository labels via `GET /repos/{owner}/{repo}/labels` and idempotently bootstraps missing category labels with canonical colors and descriptions defined in `CATEGORY_LABEL_DEFINITIONS` (without modifying or overwriting existing repository labels such as `documentation`, `wocs`, `bug`, `enhancement`, `accessibility`, `good-pr`, or `level 1`/`level 2`/`level 3`). Concurrent `422 already_exists` responses are reconciled safely via re-listing repository labels.

### B. Workflow Permissions
Navigate to **Settings > Actions > General > Workflow permissions**:
- Select **Read and write permissions** (required for `GITHUB_TOKEN` to assign issues, manage labels, and post comments).
- Ensure **Allow GitHub Actions to create and approve pull requests** remains unchecked (maintains manual maintainer approval boundary).

### C. Branch Protection Rules for `main`
Navigate to **Settings > Branches** (or **Rulesets > New ruleset**) for `main`:
1. **Require a pull request before merging:**
   - Require 1 approving review.
   - Dismiss stale pull request approvals when new commits are pushed.
   - Require review from Code Owners (if applicable).
2. **Require status checks to pass before merging:**
   - Require branches to be up to date before merging.
   - Required status checks:
     - `Backend Validation (Python 3.11)`
     - `Backend Validation (Python 3.13)`
     - `PostgreSQL Fresh Database Migration`
     - `Frontend Validation (Lint, Typecheck, Build)`
     - `Maintainer Automation Tests`
     - `Validate Contribution & WOCS Policy`
3. **Block force pushes:** Enabled.
4. **Prevent branch deletion:** Enabled.
5. **Require conversation resolution before merging:** Enabled.

### D. Local Testing & Post-Merge Verification Procedure

**Local Automation Test Commands:**
```powershell
node --test .github/scripts-tests/*.test.mjs
node .github/scripts-tests/validate-workflows.mjs
actionlint
git diff --check
```

**Post-Merge GitHub Actions Verification Runbook** (`pull_request_target` and `workflow_run` execute from the default branch `main`):

1. **Test Policy & Labeler Workflow Dispatch:**
   Trigger automatic labeling followed by policy evaluation on an existing pull request:
   ```bash
   gh workflow run pull-request-policy.yml -f pr_number=<PR_NUMBER> -f run_labeler=true
   ```
   Or trigger automatic labeling standalone:
   ```bash
   gh workflow run pull-request-labeler.yml -f pr_number=<PR_NUMBER>
   ```
   Verify that `label-pr` finishes before `validate-policy` and that `Validate Contribution & WOCS Policy` evaluates the updated labels cleanly.
2. **Test PR Onboarding Intake:**
   Open a test PR (or run `gh workflow run pull-request-intake.yml -f pr_number=<PR_NUMBER>`). Verify `<!-- pycode-pr-intake:v1 -->` is posted once, includes `CONTRIBUTING.md` and the WhatsApp link, does not claim CI has completed, and does not duplicate on PR reopen or dispatch replay.
3. **Test Issue Intake & Serialized Claim:**
   Open a new test issue (`issue-intake.yml`), then comment `/claim` (`issue-commands.yml`) and verify FIFO assignment and metadata markers.
4. **Test PR Level Assignment & Policy Dispatch:**
   Comment `/level 1` on an eligible pull request. Verify that labels `wocs` and `level 1` are applied, conflicting level labels are removed, and automated policy re-evaluation is dispatched.
5. **Test Fork PR CI Summary:**
   After `Pull Request CI` completes on a fork PR, verify `pull-request-summary.yml` resolves the PR via `head_sha`, posts/updates `<!-- pycode-pr-ci-summary -->` across all 5 CI jobs, and omits any duplicate PR onboarding comment.

---

## 6. Maintainer Review & WOCS Scoring Procedure

1. **Review Issue Assignment:** Verify that the PR contributor claimed and was assigned to the linked issue before submitting code.
2. **Review Static Boundaries:** Confirm that submitted code preserves the zero-execution static analysis boundary (no `eval`, `exec`, runtime profiling, or process spawning).
3. **Verify CI Status:** Confirm that all 5 CI jobs passed (`Backend Validation (Python 3.11)`, `Backend Validation (Python 3.13)`, `PostgreSQL Fresh Database Migration`, `Frontend Validation (Lint, Typecheck, Build)`, and `Maintainer Automation Tests`).
4. **Evaluate Difficulty:** Inspect the actual complexity and scope of the contribution.
5. **Apply Level:** Comment `/level 1`, `/level 2`, or `/level 3` on the PR. The bot will apply labels and resolve the policy gate.
6. **Merge:** Merge the pull request using GitHub's merge interface (Squash and Merge recommended for atomic feature history).

---

## 7. Frontend Dependency Security Audit & Maintenance Pathway

A comprehensive security audit of `frontend/package.json` and `frontend/package-lock.json` (`npm audit --json`) identified **13 vulnerable package records** (0 info, 2 low, 7 moderate, 3 high, 1 critical):

> [!WARNING]
> The frontend application is **not vulnerability-free**. Production dependency remediation is intentionally isolated from this maintainer automation PR to preserve frontend build stability and avoid regressions in AST visualization components.

### Package Records vs. Security Advisories vs. Installed Instances

`npm audit` reports vulnerabilities at three distinct analytical levels:
1. **Vulnerable Package Records (13 Total):** The audit metadata categorizes 13 distinct package records present in the dependency tree according to the highest severity assigned to each package record:
   - **1 Critical:** `next`
   - **3 High:** `sharp`, `source-map-js`, `zod`
   - **7 Moderate:** `@typescript-eslint/eslint-plugin`, `@typescript-eslint/parser`, `@typescript-eslint/type-utils`, `@typescript-eslint/typescript-estree`, `@typescript-eslint/utils`, `minimatch`, `typescript-eslint`
   - **2 Low:** `dompurify`, `monaco-editor`
   - *Total:* 13 package records.
2. **Distinct Security Advisories (25 Total):** Across the dependency tree, there are **25 distinct security advisories** (GHSA identifiers) documented in the official GitHub Advisory Database:
   - 16 advisories on `next`
   - 5 advisories on `dompurify`
   - 1 advisory on `minimatch`
   - 1 advisory on `sharp`
   - 1 advisory on `source-map-js`
   - 1 advisory on `zod`
   - *Total:* 25 distinct advisory identifiers.
3. **Installed Package Instances:** A package may appear at multiple locations in `frontend/package-lock.json`. For example, `minimatch` exists in two separate locations:
   - Root instance: `node_modules/minimatch` (version `3.1.5`).
   - Nested instance: `node_modules/@typescript-eslint/typescript-estree/node_modules/minimatch` (version `10.2.6`).
   Only instances whose installed version matches an advisory's affected range are vulnerable.

### Dependency Classification Invariant

In `frontend/package.json`, only **`next` (`16.3.6`)** is declared as a direct dependency. All other vulnerable packages (`sharp`, `zod`, `source-map-js`, `minimatch`, `dompurify`, `monaco-editor`, `@typescript-eslint/*`, and `typescript-eslint`) are **transitive dependencies** pulled in through Next.js, ESLint configurations, or UI component libraries. Neither `sharp` nor `zod` is declared in `frontend/package.json`.

### Verified Vulnerability Inventory (All 13 Package Records)

| Package Name | Installed Version | Severity | Dependency Status | Actual Dependency Path | Advisory Identifiers | Affected Range | Available Fix Information |
|---|---|---|---|---|---|---|---|
| `next` | `16.3.6` | **Critical** | **Direct** (`frontend/package.json`) | `dependencies.next` | 16 distinct GHSA advisories (detailed below), including Critical RCE [GHSA-2464-fhr4-w9xw](https://github.com/advisories/GHSA-2464-fhr4-w9xw) & [GHSA-673q-mjm6-r5xr](https://github.com/advisories/GHSA-673q-mjm6-r5xr), High SSRF [GHSA-cjq9-62q9-8jv4](https://github.com/advisories/GHSA-cjq9-62q9-8jv4), and High DoS [GHSA-p3m5-59mp-jv5r](https://github.com/advisories/GHSA-p3m5-59mp-jv5r) | `>=16.0.0 <=16.4.0` (critical range) | Upgrade to `next@16.4.6` (semver non-breaking) |
| `sharp` | `0.35.4` | **High** | **Transitive** | `next` &rarr; `sharp` | [GHSA-wq5f-xc86-pv6w](https://github.com/advisories/GHSA-wq5f-xc86-pv6w) (librsvg CVE-2026-96889) | `<0.35.5` | Upgrade `next` to `>=16.4.6` or update lockfile |
| `zod` | `4.6.5` | **High** | **Transitive** | `devDependencies.eslint-config-next` &rarr; `eslint-plugin-react-hooks` &rarr; `zod` | [GHSA-mrhx-c7xc-m3w5](https://github.com/advisories/GHSA-mrhx-c7xc-m3w5) (Memory exhaustion) | `<4.6.6` | Update `eslint-config-next` / `eslint-plugin-react-hooks` |
| `source-map-js` | `1.2.1` | **High** | **Transitive** | `devDependencies.@tailwindcss/postcss` &rarr; `@tailwindcss/node` &rarr; `source-map-js` (and `postcss`) | [GHSA-68fv-2mgg-jv7q](https://github.com/advisories/GHSA-68fv-2mgg-jv7q) (Event-loop DoS) | `>=1.0.0 <1.2.2` | Update `@tailwindcss/postcss` / `postcss` |
| `minimatch` | `10.2.6` | **Moderate** | **Transitive** | `devDependencies.eslint-config-next` &rarr; `typescript-eslint` &rarr; `@typescript-eslint/typescript-estree` &rarr; `node_modules/@typescript-eslint/typescript-estree/node_modules/minimatch` | [GHSA-g3hv-75wg-m249](https://github.com/advisories/GHSA-g3hv-75wg-m249) (DoS via globparts amplification). *Note: Root `minimatch@3.1.5` is outside the affected range and not affected.* | `>=7.0.0 <11.0.1` | Update `eslint-config-next` / `@typescript-eslint/*` |
| `@typescript-eslint/typescript-estree` | `8.70.1` | **Moderate** | **Transitive** | `devDependencies.eslint-config-next` &rarr; `typescript-eslint` &rarr; `@typescript-eslint/typescript-estree` | Affected transitively via `minimatch@10.2.6` | N/A | Update `eslint-config-next` |
| `@typescript-eslint/parser` | `8.70.1` | **Moderate** | **Transitive** | `devDependencies.eslint-config-next` &rarr; `typescript-eslint` &rarr; `@typescript-eslint/parser` | Affected transitively via `@typescript-eslint/typescript-estree` | N/A | Update `eslint-config-next` |
| `@typescript-eslint/type-utils` | `8.70.1` | **Moderate** | **Transitive** | `devDependencies.eslint-config-next` &rarr; `typescript-eslint` &rarr; `@typescript-eslint/type-utils` | Affected transitively via `@typescript-eslint/typescript-estree` | N/A | Update `eslint-config-next` |
| `@typescript-eslint/utils` | `8.70.1` | **Moderate** | **Transitive** | `devDependencies.eslint-config-next` &rarr; `typescript-eslint` &rarr; `@typescript-eslint/utils` | Affected transitively via `@typescript-eslint/typescript-estree` | N/A | Update `eslint-config-next` |
| `@typescript-eslint/eslint-plugin` | `8.70.1` | **Moderate** | **Transitive** | `devDependencies.eslint-config-next` &rarr; `typescript-eslint` &rarr; `@typescript-eslint/eslint-plugin` | Affected transitively via `@typescript-eslint/type-utils`, `@typescript-eslint/utils` | N/A | Update `eslint-config-next` |
| `typescript-eslint` | `8.70.1` | **Moderate** | **Transitive** | `devDependencies.eslint-config-next` &rarr; `typescript-eslint` | Affected transitively via `@typescript-eslint/*` | N/A | Update `eslint-config-next` |
| `dompurify` | `3.4.15` | **Low** | **Transitive** | `dependencies.@monaco-editor/react` &rarr; `monaco-editor` &rarr; `dompurify` | 5 distinct GHSA advisories (detailed below) | `<=3.4.16` | Update `monaco-editor` |
| `monaco-editor` | `0.57.0` | **Low** | **Transitive** | `dependencies.@monaco-editor/react` &rarr; `monaco-editor` | Affected transitively via `dompurify@3.4.15` | N/A | Update `@monaco-editor/react` / `monaco-editor` |

### Complete Next.js Security Advisory Breakdown (All 16 Advisories)

All 16 advisories affecting the installed `next@16.3.6` release extracted from `npm audit --json`:

| Advisory Identifier | Severity | Affected Version Range | Advisory Title & Vulnerability Description |
|---|---|---|---|
| [GHSA-2464-fhr4-w9xw](https://github.com/advisories/GHSA-2464-fhr4-w9xw) | **Critical** | `>=16.0.0 <=16.4.0` | Unauthenticated Remote Code Execution in Image Optimization API when SVG files are used |
| [GHSA-673q-mjm6-r5xr](https://github.com/advisories/GHSA-673q-mjm6-r5xr) | **Critical** | `>=16.0.0 <=16.4.0` | Unauthenticated Remote Code Execution in `use cache` functions returning typed arrays |
| [GHSA-cjq9-62q9-8jv4](https://github.com/advisories/GHSA-cjq9-62q9-8jv4) | **High** | `>=16.0.0 <16.3.8` | Server-Side Request Forgery in Image Optimization |
| [GHSA-p3m5-59mp-jv5r](https://github.com/advisories/GHSA-p3m5-59mp-jv5r) | **High** | `>=16.0.0 <=16.4.0` | Denial of Service in App Router using Server Actions |
| [GHSA-3w37-wq28-93x7](https://github.com/advisories/GHSA-3w37-wq28-93x7) | **Moderate** | `>=16.3.0 <16.3.8` | Pending `use cache` fill can leak Draft Mode content into regular responses and persisted pages |
| [GHSA-4jqv-mc3x-m676](https://github.com/advisories/GHSA-4jqv-mc3x-m676) | **Moderate** | `>=16.0.0 <16.3.8` | Cache poisoning of SSG and ISR pages in self-hosted applications |
| [GHSA-f87g-xv8r-7p7x](https://github.com/advisories/GHSA-f87g-xv8r-7p7x) | **Moderate** | `>=16.0.0 <16.3.8` | Information disclosure in App Router metadata image routes via dynamicParams bypass |
| [GHSA-mcj8-r9mp-w47p](https://github.com/advisories/GHSA-mcj8-r9mp-w47p) | **Moderate** | `>=16.0.0 <16.3.8` | Cache poisoning in SSG/ISR rendering leading to cross-user content substitution and DoS |
| [GHSA-h694-7cp9-m8p3](https://github.com/advisories/GHSA-h694-7cp9-m8p3) | **Moderate** | `>=16.3.0 <16.3.8` | Cache leak across root param values in nested `use cache` functions |
| [GHSA-mfr8-8qww-v76h](https://github.com/advisories/GHSA-mfr8-8qww-v76h) | **Moderate** | `>=16.3.0 <=16.4.4` | Information disclosure across root params when `use cache` function is called through `unstable_cache()` |
| [GHSA-vc7v-qv4w-wrv8](https://github.com/advisories/GHSA-vc7v-qv4w-wrv8) | **Moderate** | `>=16.2.0 <=16.4.4` | Cache leak across root param values in nested `use cache` functions via delayed inner stream metadata |
| [GHSA-7qx7-33qx-rqx2](https://github.com/advisories/GHSA-7qx7-33qx-rqx2) | **Moderate** | `>=16.0.0 <=16.4.4` | SVG rejection bypass in image optimization |
| [GHSA-f3mh-rxg3-f5g2](https://github.com/advisories/GHSA-f3mh-rxg3-f5g2) | **Moderate** | `>=16.0.0 <=16.4.4` | HttpOnly cookie exposure through internal response header on Next.js Edge runtime routes |
| [GHSA-pc58-hwjq-p385](https://github.com/advisories/GHSA-pc58-hwjq-p385) | **Moderate** | `>=16.0.0 <=16.4.4` | Cross-client response injection and disclosure in self-hosted Next.js applications |
| [GHSA-rhh4-g77r-r9qj](https://github.com/advisories/GHSA-rhh4-g77r-r9qj) | **Moderate** | `>=16.0.0 <=16.4.4` | Cross-user cache disclosure and poisoning in Next.js `use cache` with binary arguments |
| [GHSA-39w2-rjm5-chcv](https://github.com/advisories/GHSA-39w2-rjm5-chcv) | **Low** | `>=16.0.0 <16.3.8` | Information disclosure in development server's Model Context Protocol endpoint |

### Complete DOMPurify Security Advisory Breakdown (All 5 Advisories)

All 5 advisories affecting `dompurify@3.4.15` (transitive via `monaco-editor`):

| Advisory Identifier | Severity | Affected Version Range | Advisory Title & Vulnerability Description |
|---|---|---|---|
| [GHSA-p98j-92pf-mc4p](https://github.com/advisories/GHSA-p98j-92pf-mc4p) | **Low** | `>=3.4.13 <=3.4.15` | IN_PLACE: node-removing afterSanitize hook leaves detached subtree event handlers armed (DOM XSS) |
| [GHSA-6688-9rhm-gjv2](https://github.com/advisories/GHSA-6688-9rhm-gjv2) | **Low** | `<=3.4.15` | IN_PLACE returns a force-removed rawtext root whose text carries attacker markup (HTML reparse executes) |
| [GHSA-c6gr-qvv4-5v3f](https://github.com/advisories/GHSA-c6gr-qvv4-5v3f) | **Low** | `<=3.4.16` | SMIL `attributeName=href` guard is skipped when PARSER_MEDIA_TYPE is `application/xhtml+xml` |
| [GHSA-cg2g-xh64-v4q7](https://github.com/advisories/GHSA-cg2g-xh64-v4q7) | **Low** | `>=3.4.4 <=3.4.16` | SAFE_FOR_TEMPLATES bypass: split template expressions survive in attached shadow root content |
| [GHSA-mrv2-3pqr-j5jr](https://github.com/advisories/GHSA-mrv2-3pqr-j5jr) | **Low** | `<=3.4.16` | IN_PLACE: hook removing parent/sibling leaves detached subtree handlers armed (incomplete fix) |

### Remediation Guidance & Dedicated Maintenance PR
- **Recommended Action:** Upgrade Next.js to `>= 16.4.6` in `frontend/package.json` (resolving all direct Next.js advisories and updating transitive `sharp`) and update lockfile dependencies in an isolated pull request following the merge of PR #29.
- **Verification Criteria:** The follow-up PR must execute `npm run lint`, `npx tsc --noEmit`, and `npm run build`, and confirm layout rendering across desktop and mobile viewports.
