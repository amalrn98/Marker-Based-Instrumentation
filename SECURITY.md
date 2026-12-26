# Security Policy

This document describes how to report security problems and how this repository protects its `main` branch.

## Supported versions

Only the latest commit on the `main` branch receives security updates.

| Branch or release | Supported |
| :--- | :--- |
| `main` (latest commit) | Yes |
| Older commits or forks | No |

## How to report a vulnerability

Do not open a public GitHub issue for a security vulnerability.

Send a private report through one of these channels:

1. Use GitHub Private Vulnerability Reporting on the repository Security tab once enabled.
2. Email the maintainer at `amalrnair1998@gmail.com` with the subject prefix `[SECURITY]`.

Include these details in your report:

- The affected file path or command.
- Steps to reproduce the issue.
- The impact you observed.
- Any proposed fix, if available.

The maintainer aims to acknowledge each report within 5 business days and publish a fix plan within 14 business days.

## Scope and safety expectations

- This repository contains offline research code, synthetic corpora, and static artefacts.
- It does not deploy a production web service or store user credentials.
- Report any accidental committed secret, token, unsafe deserialisation, or dependency vulnerability immediately.
- Never run untrusted `torch.load` checkpoints from unknown sources. Scripts in this repository load only locally generated weights or official Hugging Face model repositories.

## Repository protection after public release

Outside contributors can fork this repository and open pull requests, but they must not push directly to `main`.

After you change the repository visibility to public, apply the prepared ruleset:

```bash
gh api --method POST repos/amalrn98/Marker-Based-Instrumentation-/rulesets \
  --input .github/rulesets/protect-main.json
```

That ruleset enforces four safeguards on `main`:

1. It blocks direct pushes without a pull request.
2. It requires one approving review from a code owner (`@amalrn98`).
3. It requires the `check` CI job to pass before merge.
4. It blocks force-pushes and branch deletion.
