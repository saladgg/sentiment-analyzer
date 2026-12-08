# Security policy

## Supported versions

Only the latest release (the newest `v*` tag and the `latest` container
images on GHCR) receives security fixes.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/saladgg/sentiment-analyzer/security/advisories/new)
rather than in a public issue. Include the affected version, steps to
reproduce, and the impact you expect.

## Deployment notes

Settings that matter for a secure deployment, all described in
[docs/configuration.md](docs/configuration.md):

- Set `ASA_ENVIRONMENT=staging` or `prod`. Outside `dev` the API refuses to
  start without `ASA_API_KEYS`, and `prod` disables `/docs`, `/redoc` and
  `/openapi.json`.
- Give read-only consumers `ASA_API_READ_KEYS` instead of full keys.
- Keep `ASA_RATE_LIMIT_PER_MINUTE` and the input limits (`ASA_MAX_*`) on;
  the `llm` engine spends money per record.
- Restrict `ASA_CORS_ORIGINS` to the origins that serve your UI.
- RAG namespaces are not an access boundary: any key can read every
  namespace, and any full-access key can change or delete its documents
  (see [docs/rag.md](docs/rag.md)).

Known, accepted dependency advisories are listed with their justification in
`AUDIT_IGNORES` in the [Makefile](Makefile) and checked by `make audit` in CI.
