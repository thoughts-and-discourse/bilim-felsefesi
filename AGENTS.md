# AGENTS.md — AI editorial workflow

These instructions apply throughout this repository. The repository is a bilingual Quarto book on philosophy of science and mathematical reasoning. Treat the author's existing content and the published site as the authoritative baseline.

## 1. Mandatory Git safety and approval


- NEVER commit, push, or merge directly into `main`. NEVER merge a pull request into `main`, enable auto-merge, or otherwise integrate changes into the production branch on behalf of an AI agent.
- Only the human repository owner may review, approve, and perform the final merge into `main`. An approved editorial task authorizes work on a separate branch, not integration or publication.
- For every new editorial task, start from the latest `main` and create a descriptive task branch, e.g. `editorial/clarify-causal-explanations`. When continuing an existing task, work only on its designated branch.
- Read these instructions before editing. If the file is not yet on `main`, consult the setup branch containing it.
- Keep each branch focused on one task. Before committing, inspect the diff and ensure it contains only the requested changes. Never force-push, rewrite history, delete branches, or overwrite unrelated work.
- Propose changes in a pull request targeting `main` when requested or when submitting an authorized editorial task for review. The agent must stop at the pull request; the human owner handles the merge.
- Do not publish, deploy, create a release, or change CI/CD, branch protections, repository settings, or permissions unless the owner separately requests setup work on a non-production branch. No such setup work authorizes AI merging or publication.

## 2. Editorial standards

- Read the relevant chapters, neighboring sections, and existing terminology before proposing changes.
- Make the smallest coherent edit that achieves the requested goal. Do not rewrite unrelated sections or reorganize chapters without explicit authorization.
- Preserve the author's voice, mathematical definitions, logical arguments, distinctions, uncertainty, and intended meaning. Do not replace a claim with a stronger or weaker claim without flagging the proposed change.
- Distinguish empirical findings, formal deductions, hypotheses, interpretations, and philosophical arguments. Treat substantive disagreements as review comments or explicitly identified proposals rather than silent corrections.
- Do not invent citations, sources, quotations, data, or bibliographic entries. Verify new references before adding them; identify any claims needing further verification.
- Maintain an academically rigorous but accessible tone. Preserve the existing language of each document. Where English and Turkish counterparts exist, identify any corresponding update needed and make it only within the authorized scope. Do not assume all chapters are exact translations.

## 3. Quarto source and structure

- Edit source files (`.qmd`, source `.md`, or `references.bib` as appropriate), not generated HTML.
- Preserve YAML front matter, existing heading hierarchy, anchors and identifiers, equations, citations, cross-references, fenced code blocks, Mermaid diagrams, profile-specific conditional content, and internal links unless a specific change is requested.
- Preserve the existing Quarto profile architecture: default `def` renders to `docs/`, `en` to `docs/en/`, and `tr` to `docs/tr/`. The book uses `_quarto.yml`, `_quarto-en.yml`, and `_quarto-tr.yml`, with chapter sources in `course-contents/` and shared content including `index.qmd`.
- Do not alter chapter ordering, navigation, profile configuration, themes, layouts, bibliography conventions, or output locations without specific authorization.
- Treat `docs/` as generated output. Never hand-edit it. Regenerate output only when explicitly requested as part of a validated task; otherwise leave it unchanged. Do not commit temporary build files, caches, or logs.

## 4. Validation and review

- For content changes, validate the relevant document and affected Quarto profiles where the execution environment permits. For full HTML builds, use the existing project configuration and render the applicable profiles with `quarto render --profile def --to html`, `quarto render --profile en --to html`, and `quarto render --profile tr --to html`. Use an isolated workspace and take care not to remove sibling profile outputs.
- Inspect the rendered appearance, citations, cross-references, links, and language-specific navigation when applicable. Check the final source diff for unintended structural changes.
- If Quarto or required dependencies are unavailable, report that validation could not be performed; do not claim a build passed. Do not install or change dependencies or publishing configuration merely to conceal a failure.
- Summarize the proposed changes, affected files and languages, sources added or changed, validation results, and any outstanding issues in the pull request or final report.
- Stop after preparing the branch and pull request for human review. Never merge into `main`.

## 5. Conflict resolution

If a request conflicts with these instructions or is ambiguous about substantive editorial changes, ask the human owner for clarification before proceeding. The prohibition on AI merging into `main` is unconditional.
