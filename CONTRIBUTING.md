# Contributing

Thanks for contributing to Chimera ML.

## Local setup

Install the development, documentation, and Studio dependencies, then install
the hooks:

```bash
poetry install --with dev,docs --extras studio
poetry run pre-commit install
```

Run the checks that match the change before opening a pull request:

```bash
poetry run pre-commit run --all-files
poetry run pytest -q
poetry run ruff check .
poetry run ruff format --check src tests
poetry run pip check
poetry check
poetry build
```

Build both documentation sites strictly when documentation changes:

```bash
poetry run mkdocs build --strict --config-file mkdocs.en.yml
poetry run mkdocs build --strict --config-file mkdocs.ru.yml
```

Changes to Studio also need its optional extra, `chimera-ml studio --help`, and
the browser acceptance suite. The CI job installs Playwright Chromium and
`ffmpeg`; use the same prerequisites locally before running:

```bash
poetry run pip install playwright
poetry run playwright install chromium
STUDIO_BROWSER_TESTS=1 poetry run pytest tests/studio/test_browser.py -q
```

## Pull requests

- Keep PRs focused and small when possible.
- Add or update tests for behavior changes.
- Update relevant English and Russian documentation when behavior or public usage changes.
- Update `README.md` and/or `CHANGELOG.md` when relevant.
- Preserve public component, registry-key, and configuration contracts; document changes to public interfaces and registry keys.
- Ensure CI is green before requesting review.
- If behavior changes for users, add a short note in `CHANGELOG.md` under `Unreleased`.

## Commit style

- Use clear, imperative commit messages.
- Prefer one logical change per commit.

## CLI changes

If you change `src/chimera_ml/cli.py`, also update:

- `tests/cli/test_cli.py`
- the relevant MkDocs CLI reference page

## Reporting issues

When opening an issue, include:

- minimal reproduction steps,
- expected behavior,
- actual behavior,
- Python and dependency versions.
