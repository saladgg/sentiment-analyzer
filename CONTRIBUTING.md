# Contributing

Thanks for helping improve SentimentAnalyzer. This page covers the workflow;
[docs/development.md](docs/development.md) has the details (tooling, tests,
Docker, CI and releases).

## Setup

Prerequisites: [uv](https://docs.astral.sh/uv/) (it installs the pinned
Python from `.python-version`) and, for the container targets, Docker.

```bash
make install-dev   # all extras + dev and test groups
make hooks         # pre-commit: ruff format, ruff check --fix, mypy
cp .env.example .env
```

Run `make help` for every target.

## Making a change

1. Branch from `main`. Releases are cut from every push to `main`, so work
   happens on branches and lands through pull requests.
2. Keep changes covered by tests. The suite runs offline (models and LLM
   calls are stubbed in `tests/conftest.py`) and fails below 100% line and
   branch coverage. Cover new code with tests; don't exclude it.
3. Before pushing, run what CI runs:

   ```bash
   make check   # format-check, lint (ruff + mypy), test
   make audit   # only needed when dependencies change
   ```

4. If you changed the HTTP API on purpose, regenerate the contract snapshot
   with `make snapshot` and commit `tests/snapshots/openapi.json`.
5. If you added a setting, update `core/config.py`, `.env.example` and
   [docs/configuration.md](docs/configuration.md) together.
6. Update the docs under [docs/](docs/README.md) that describe what you
   changed.

## Dependencies

Edit `pyproject.toml`, then run `uv lock` and commit `uv.lock` with it. All
installs, CI and the Docker build use `uv sync --locked`, so a stale lockfile
fails them. `make update` upgrades everything in the lockfile.

## Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org/).
They decide the next version when the change reaches `main`:

| Type                                                | Release           |
| --------------------------------------------------- | ----------------- |
| `feat`                                              | minor             |
| `fix`, `perf`, `refactor`                           | patch             |
| `docs`, `chore`, `build`, `ci`, `test`, `style`     | none              |

Example: `fix(rag): reject chunk overlap larger than chunk size`.

The changelog and GitHub release are generated from these messages, so write
the subject for a reader of the release notes.

## Reporting bugs and security issues

Open a GitHub issue for bugs, with the request ID (`X-Request-ID`) from the
error response if you have one. Report vulnerabilities privately as described
in [SECURITY.md](SECURITY.md), not in a public issue.
