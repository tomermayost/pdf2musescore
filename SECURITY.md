# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.6.x   | Yes       |
| < 0.6   | No        |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub Issues or Discussions.

Instead, report them privately via [GitHub Security Advisories](https://github.com/tomermayost/pdf2musescore/security/advisories/new).

When reporting, include:
- A clear description of the vulnerability and potential impact
- Steps to reproduce or a minimal proof of concept
- Affected component (Windows desktop app, installer/auto-updater, or Cloudflare Worker bug-report proxy) and version

## Scope & Privacy Model

- **Local Processing:** PDF rendering, `homr` AI optical music recognition, RapidOCR, and MuseScore 4 export run 100% locally on the user's machine. No sheet music or PDFs are uploaded automatically.
- **Auto-Updater:** Checks GitHub Releases over HTTPS, restricts installer downloads to trusted GitHub hosts (`github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`), and verifies the installer SHA-256 digest against the release `SHA256SUMS.txt`.
- **Opt-In Bug Reports & Feedback:** Diagnostic reports redact user directories and personal filenames locally before preview or submission. Optional user-attached files are routed to a private triage vault and auto-deleted after 14 days.
