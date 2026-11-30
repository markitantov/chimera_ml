# Releasing `chimera-ml`

The project is published to PyPI as `chimera-ml`. Publishing uses GitHub
Actions OIDC trusted publishing; no long-lived PyPI token is required.

## One-time setup

1. Create the `chimera-ml` project on PyPI.
2. Configure its trusted publisher for this repository, the `Publish` workflow,
   and the `pypi` environment in `.github/workflows/publish.yml`.
3. Optionally configure TestPyPI in the same way for a rehearsal.

## Pre-release checks

From the repository root, install the same extras used by the primary CI job:

```bash
poetry install --with dev,docs --extras studio
poetry run pre-commit run --all-files
poetry run pytest -q
poetry run ruff check .
poetry run ruff format --check src tests
poetry run pip check
poetry check
poetry run mkdocs build --strict --config-file mkdocs.en.yml
poetry run mkdocs build --strict --config-file mkdocs.ru.yml
poetry build
```

For Studio changes, also run `poetry run chimera-ml studio --help` and the
Playwright browser acceptance suite with Chromium and `ffmpeg` installed. CI
also checks minimum, locked, and latest direct dependency resolutions on Python
3.12–3.14, a core-only installation, and MLflow 3 compatibility on Python 3.12
and 3.13.

Update `CHANGELOG.md` and the English and Russian documentation for
user-visible changes. Do not publish a commit that has not passed CI.

## Release flow

1. Bump the version in `pyproject.toml`.
2. Commit and push the release commit, then publish a GitHub Release for it.
   Pushing or creating a tag alone does not start publication.
3. The published GitHub Release triggers `Publish`, which builds the wheel and
   source distribution and verifies a successful `CI` run for the same commit
   SHA before OIDC publication.
4. Verify the published package in a clean virtual environment:

```bash
python -m venv /tmp/chimera_ml_release_check
source /tmp/chimera_ml_release_check/bin/activate
python -m pip install -U pip
python -m pip install chimera-ml
chimera-ml --help
python -m pip check
deactivate
```

Expected artifacts are `chimera_ml-<version>-py3-none-any.whl` and
`chimera_ml-<version>.tar.gz`. A manual `workflow_dispatch` run with
`publish=false` only validates the distributions; `publish=true` still requires
successful CI for that exact SHA.
