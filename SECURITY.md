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

1. Use GitHub Private Vulnerability Reporting on the repository Security tab.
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

## Active security and branch protection

This public repository enables the following GitHub security controls:

- **Branch ruleset (`protect-main`):** Blocks direct pushes, force-pushes, and branch deletion on `main` for non-administrators. Requires pull requests with one code owner review (`@amalrn98`), resolved threads, and a passing `check` CI job. Repository administrators hold a bypass role to avoid self-approval deadlocks. See [.github/rulesets/protect-main.json](.github/rulesets/protect-main.json).
- **Private Vulnerability Reporting:** Enabled on the repository Security tab.
- **Secret scanning and push protection:** Enabled to detect and block leaked provider tokens.
- **Dependabot alerts and security updates:** Enabled with minimal monthly grouped `uv` and `github-actions` checks (limit 1 PR per ecosystem) in [.github/dependabot.yml](.github/dependabot.yml) using a 7-day release cooldown.
- **CodeQL code scanning:** Default setup configured for `python` and `actions`.
- **GitHub Actions hardening:** Read-only default `GITHUB_TOKEN`, `persist-credentials: false`, and manual approval for all external fork pull requests.
