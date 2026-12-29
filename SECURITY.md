# Security Policy

## Local-First & Containment Defaults

- **Loopback-by-Default Endpoints**: Model and embedding HTTP clients restrict traffic to loopback interfaces (`localhost`, `127.0.0.1`, `::1`) unless `--allow-remote` is explicitly opted into.
- **Archive & Path Containment**: Unpacking `.kshard.tar.zst` bundles enforces strict path containment (`ensure_within_base`) and rejects absolute paths, parent traversal (`..`), symlinks, and hardlinks.
- **Integrity Verification**: `.kshard` bundles verify SHA-256 payload digests against `manifest.json` before pickup or training compilation.

## Reporting a Vulnerability

Please report suspected security issues privately via GitHub Security Advisories on `https://github.com/nelslindahlx/kshard/security/advisories` rather than opening a public issue.
