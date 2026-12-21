# Kontener API — Sprint 4

Obraz zawiera zatwierdzony model `bank-marketing-model:v0`, Python 3.11 i zależności runtime instalowane przez pip. Model jest wczytywany przy starcie, a sekret i ustawienia bazy są przekazywane w runtime.

## Przygotowanie i build

W katalogu repozytorium, w środowisku `asi-ml` przygotowanym według [README](../README.md), ustaw `WANDB_MODE=online` (`export WANDB_MODE=online` w Bash lub `$env:WANDB_MODE = "online"` w PowerShell) i pobierz pakiet, jeśli nie został już pobrany:

```text
python -m pip install --no-deps -e .
python scripts/manage_model_package.py download --artifact wnukdominika-polish-japanese-academy-of-information-tec/ASI-s29379-s30253/bank-marketing-model:v0 --output data/06_models/production
python scripts/setup_api_env.py
docker build -f docker/api.Dockerfile -t asi-api:s4 .
```

Pobieranie wymaga `WANDB_MODE=online` oraz dostępu W&B na hoście. Potwierdzenie `data/06_models/production.wandb.json` musi znajdować się obok pakietu. Build sprawdza jego sumę i konkretną wersję. `.env` powinien zawierać tylko konfigurację API z `.env.example`. Poświadczenia W&B pozostają w środowisku hosta. Skrypt zapisuje klucz bez cudzysłowów, komentarzy i spacji; dla kontenera podawaj klucz z pliku `.env` (zmienna w powłoce nie zastępuje wartości `--env-file`, chyba że przekażesz ją jawnie przez `-e API_KEY`). Na Fedorze można zastąpić `docker` przez `podman`.

## Uruchomienie

Przykład SQL na porcie kontenera 8091, wystawionym lokalnie na 8080. Komendy działają również w PowerShell.

```text
docker volume create asi-s4-db
docker run -d --name asi-s4-api --memory 512m -p 127.0.0.1:8080:8091 --env-file .env -e MODEL_PACKAGE_PATH=/opt/asi/models/production -e PORT=8091 -e PERSISTENCE_MODE=sql -e DATABASE_URL=sqlite:////var/lib/asi/predictions.sqlite -v asi-s4-db:/var/lib/asi asi-api:s4
```

Wariant bez bazy:

```text
docker run -d --name asi-s4-disabled --memory 512m -p 127.0.0.1:8081:8000 --env-file .env -e MODEL_PACKAGE_PATH=/opt/asi/models/production -e PORT=8000 -e PERSISTENCE_MODE=disabled asi-api:s4
```

`MODEL_PACKAGE_PATH` wskazuje katalog w kontenerze. Przy zmianie modelu należy dostarczyć właściwy pakiet i potwierdzenie. W obrazie domyślnie działa jeden proces API, jako UID 10001. Baza SQL znajduje się na nazwanym wolumenie, a `disabled` nie tworzy bazy.

`EXPOSE 8000` opisuje domyślny port obrazu. Przy innym `PORT` dopasuj port kontenera w `-p`; klient na hoście używa portu hosta, a klient na wspólnej sieci kontenerowej używa nazwy usługi (np. `api`) i portu wewnętrznego. Sprawdzenie z wnętrza kontenera działa bez instalowania curl:

```text
docker exec asi-s4-api python -c "import os, urllib.request; print(urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/healthz').status)"
```

## Odbiór

Otwórz `http://localhost:8080/docs`, sprawdź `/healthz`, użyj **Authorize** z kluczem z lokalnego `.env`, a następnie wyślij `POST /predict` z przykładowym fikcyjnym payloadem:

```json
{"age":43,"balance":4321,"day":12,"campaign":2,"pdays":-1,"previous":0,"job":"technician","marital":"married","education":"tertiary","default":"no","housing":"yes","loan":"no","contact":"cellular","month":"may","poutcome":"unknown"}
```

Oczekiwane: `prediction=yes`, `probability_positive` około `0.09612177100`, pełny ref `v0`. Brak lub błędny klucz daje 401, a zła wartość wejściowa z poprawnym kluczem daje 422. Niepoprawnie zakodowane body może zwrócić 400. OpenAPI opisuje również 500 (błąd predykcji/serwera) i 503 (błąd zapisu).

```text
docker logs asi-s4-api
docker exec asi-s4-api python -c "import sqlite3; c=sqlite3.connect('/var/lib/asi/predictions.sqlite'); print(c.execute('SELECT id, created_at, input_payload, prediction, probability_positive, model_version FROM predictions').fetchall())"
docker stats --no-stream asi-s4-api
```

Porównaj `id` w SQLite z `request_id` w logu. Usuń kontener poleceniem `docker rm -f asi-s4-api`, uruchom ponownie tę samą komendę SQL i sprawdź poprzedni rekord oraz zapisz kolejny. Przy zmianie schematu tabeli potrzebna będzie migracja. Po odbiorze można usunąć dedykowane kontenery i wolumen (`docker rm -f asi-s4-api asi-s4-disabled`, następnie `docker volume rm asi-s4-db`), jeśli dane testowe nie są już potrzebne.

Wyniki pomiarów lokalnych zapisano w [notatce S4-3](../docs/notes/results/sprint-4-container.md). W S5 rozszerzymy listę dozwolonych plików w `.dockerignore` dla obrazu UI. Obraz API zostanie użyty z UI i Postgres przez Compose, a docelowym środowiskiem jest `linux/amd64`.
