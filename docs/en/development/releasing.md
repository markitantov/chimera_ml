# Releasing

See `RELEASING.md` for the full release process.

1. Confirm the target version and finalize its changelog section.
2. Run the pre-release checks and push the approved release commit.
3. Verify that CI passed on the exact commit being released.
4. Push the version tag for that commit, then publish the GitHub Release.
5. Check the Publish workflow and install the exact version in a clean environment.

Publishing the GitHub Release triggers the PyPI workflow. A tag push alone
leaves publication pending.

~~~bash
poetry install --with dev,docs
poetry check
poetry run pre-commit run --all-files
poetry run pytest -q
poetry run mkdocs build --strict -f mkdocs.en.yml
poetry run mkdocs build --strict -f mkdocs.ru.yml
poetry build
~~~

The workflow also supports workflow_dispatch. A manual run with publish=false
builds and validates artifacts; publishing requires publish=true and the CI
success gate. Do not put PyPI tokens or other secrets in repository files.
