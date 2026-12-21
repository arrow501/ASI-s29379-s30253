# Kontener API — Sprint 4

Obraz zawiera zatwierdzony model `bank-marketing-model:v0`, Python 3.11 i zależności runtime instalowane przez pip. Model jest wczytywany przy starcie, a sekret i ustawienia bazy są przekazywane w runtime.

## Przygotowanie i build

W katalogu repozytorium, w środowisku `asi-ml` przygotowanym według [README](../README.md), ustaw
`WANDB_MODE=online` (`export WANDB_MODE=online` w Bash lub `$env:WANDB_MODE = "online"` w PowerShell)
i pobierz pakiet, jeśli katalog `data/06_models/production` jeszcze nie istnieje.

```text
python -m pip install --no-deps -e .
python scripts/manage_model_package.py download --artifact wnukdominika-polish-japanese-academy-of-information-tec/ASI-s29379-s30253/bank-marketing-model:v0 --output data/06_models/production
```

Po pobraniu ustaw `WANDB_MODE=disabled` i przygotuj konfigurację API oraz obraz.

```text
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

### Automatyczny smoke test HTTP i persistence

Uruchom test na dedykowanych kontenerach i wolumenie, bez równoległych predykcji
innych klientów. Skrypt porównuje zawartość tabeli przed i po żądaniach.
W PowerShell odczytaj zatwierdzoną wersję z raportu S3.

```powershell
$release = Get-Content docs/notes/results/sprint-3-production.json -Raw | ConvertFrom-Json
Invoke-RestMethod http://127.0.0.1:8080/healthz
python scripts/smoke_api.py --base-url http://127.0.0.1:8080 --persistence sql --expected-ref $release.artifact_ref --container asi-s4-api --sqlite-path /var/lib/asi/predictions.sqlite
```

W Bash odpowiednikiem komendy smoke jest:

```bash
expected_ref="$(python -c 'import json; from pathlib import Path; print(json.loads(Path("docs/notes/results/sprint-3-production.json").read_text(encoding="utf-8"))["artifact_ref"])')"
python scripts/smoke_api.py --base-url http://127.0.0.1:8080 --persistence sql --expected-ref "$expected_ref" --container asi-s4-api --sqlite-path /var/lib/asi/predictions.sqlite
```

Klucz jest odczytywany z `API_KEY` w środowisku procesu, a w razie jego braku
z lokalnego `.env`. Upewnij się, że klient ma tę samą wartość co kontener.
Jeżeli `.env` jest źródłem klucza dla `--env-file`, usuń ewentualne nadpisanie
klucza z powłoki testowej (`Remove-Item Env:API_KEY -ErrorAction SilentlyContinue`
w PowerShell albo `unset API_KEY` w Bash).
Skrypt korzysta z `docker exec` w celu odczytu SQLite w trybie tylko do odczytu.
W przypadku lokalnego API i bazy poza kontenerem wystarczy podać `--sqlite-path`
ze ścieżką hosta, pomijając `--container`.

Oczekiwane pola raportu to `http_checks=passed`, `database_check=passed`,
`records_after = records_before + 1` oraz identyfikator `prediction_id`.
Sprawdzana jest zawartość nowego rekordu i niezmienność bazy po błędnych żądaniach
401/401/422. Niezgodność kończy skrypt kodem 1.

Po uruchomieniu wariantu `disabled` wykonaj analogiczną kontrolę bez parametrów bazy.

```powershell
Invoke-RestMethod http://127.0.0.1:8081/healthz
python scripts/smoke_api.py --base-url http://127.0.0.1:8081 --persistence disabled --expected-ref $release.artifact_ref
```

Oczekiwany wynik to `http_checks=passed` i `database_check=not_required`.
Ten wariant nie wymaga dostępu do SQLite.

### Kontrola ręczna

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

Porównaj `prediction_id` w raporcie smoke z `id` w SQLite i `request_id` w logu.
Zapisz wynik `docker stats --no-stream asi-s4-api` oraz liczbę rekordów.
Usuń kontener poleceniem `docker rm -f asi-s4-api`, uruchom ponownie tę samą komendę
SQL z zachowanym wolumenem i powtórz smoke. `records_before` powinno odpowiadać
poprzedniemu `records_after`, a poprzednie rekordy powinny pozostać w bazie.
Przy zmianie schematu tabeli potrzebna będzie migracja. Po odbiorze można usunąć
dedykowane kontenery i wolumen (`docker rm -f asi-s4-api asi-s4-disabled`,
następnie `docker volume rm asi-s4-db`), jeśli dane testowe nie są już potrzebne.

Wyniki pomiarów lokalnych zapisano w [notatce S4-3](../docs/notes/results/sprint-4-container.md)
oraz [raporcie S4-4](../docs/notes/results/sprint-4-smoke.md).
W S5 rozszerzymy listę dozwolonych plików w `.dockerignore` dla obrazu UI.
Obraz API zostanie użyty z UI i Postgres przez Compose, a docelowym środowiskiem jest `linux/amd64`.
