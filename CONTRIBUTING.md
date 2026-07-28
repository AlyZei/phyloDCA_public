# Contributing / release procedure

## 1. Before every push: run the checks

```bash
./scripts/run_checks.sh
```

This builds phyloDCA in a throwaway virtualenv (never touches your normal environment) and:

1. picks a supported Python (3.10-3.12 — `ete3` breaks on 3.13+, see [docs/installation.md](docs/installation.md)),
2. installs the package with dev extras (`pip install -e ".[dev]"`),
3. runs the test suite (`tests/`),
4. builds the sdist + wheel (`python -m build`),
5. validates the distribution metadata (`twine check`),
6. reinstalls from the built wheel (catches packaging-only bugs that an editable install hides),
7. smoke-tests `import utils` and every `phylodca` CLI subcommand.

If it exits non-zero, don't push — fix what it flagged first. The test suite in `tests/` is a structural/smoke suite (imports, CLI, pure-function unit tests) — it catches breakage from packaging and refactors, not scientific-correctness regressions. For changes to the actual ASR/DCA pipeline logic, also re-run the relevant example notebook against real data before pushing.

## 2. Pushing edits to GitHub

```bash
git add <files>
git commit -m "..."
git push origin <branch>
```

Every push and PR against `main` re-runs the same build/test/CLI checks automatically via `.github/workflows/ci.yml`. Open a PR if you want that CI signal before merging; push straight to `main` only for changes you've already verified locally.

## 3. Releasing a new version to PyPI

1. Bump `version` in `pyproject.toml`.
2. Run `./scripts/run_checks.sh` one more time against the bumped version.
3. Commit and push the version bump.
4. On GitHub, create a **new release** (tag it, e.g. `v0.1.1`) and publish it.
5. `.github/workflows/publish.yml` fires on that release event, builds the sdist/wheel, and uploads to PyPI automatically via trusted publishing — no local `twine upload` needed.

One-time setup this depends on: register this GitHub repo + the `publish.yml` workflow as a **trusted publisher** on the `phylodca` PyPI project page (PyPI → project → Publishing → Add a new publisher). Without that, step 5 will fail with an authentication error.

## 4. Docs

Anything under `docs/`, `mkdocs.yml`, or `DOCUMENTATION.md` pushed to `main` auto-deploys to GitHub Pages via `.github/workflows/docs.yml`. No manual step needed. (One-time repo setting: Settings → Pages → Source → `gh-pages` branch, after the workflow has run once.)
