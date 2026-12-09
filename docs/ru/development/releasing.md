# Выпуск релиза

Полный процесс описан в `RELEASING.md`.

1. Проверьте целевую версию и завершите её раздел в журнале изменений.
2. Выполните проверки и отправьте согласованный релизный коммит.
3. Убедитесь, что CI прошёл для точного SHA релизного коммита.
4. Отправьте тег версии для этого коммита, затем опубликуйте GitHub Release.
5. Проверьте workflow Publish и установите точную версию в чистом окружении.

Публикация GitHub Release запускает workflow публикации в PyPI. Отправка
только тега оставляет публикацию в ожидании.

~~~bash
poetry install --with dev,docs
poetry check
poetry run pre-commit run --all-files
poetry run pytest -q
poetry run mkdocs build --strict -f mkdocs.en.yml
poetry run mkdocs build --strict -f mkdocs.ru.yml
poetry build
~~~

`workflow_dispatch` с `publish=false` только собирает артефакты; публикация
требует `publish=true` и прохождения CI. Секреты не добавляйте в файлы репозитория.
