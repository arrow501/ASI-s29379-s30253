# S4-4 — odbiór integracyjny API

Integrator: Anton (`sanderJa`, s30253). Review: Arrow (`arrow501`, s29379).

## Stan weryfikacji

- Data dotychczasowych prób: 2026-12-21.
- Środowisko: Windows, Docker Desktop (Docker Engine 29.10.1, Linux containers),
  Python 3.11.17 w `asi-ml`.
- Baza kodu S4-4: `b89be7640c2c72854a2e496c5e5134983f3a59ff` na
  `feat/s4-4-integration`, z lokalnymi zmianami skryptu smoke i testów.
- Model: `wnukdominika-polish-japanese-academy-of-information-tec/ASI-s29379-s30253/bank-marketing-model:v0`.
- SHA-256 pakietu z [raportu S3](sprint-3-production.json):
  `089a28947016594322108d190ee52ae11d94482a500b8628a7aa663db948f1d5`.
- Limit pamięci w próbach kontenerowych: 512 MiB.

Poniższe wyniki dotyczą odbioru S4-3 oraz prac nad S4-4 w istniejącym środowisku.
Końcowy niezależny przebieg na świeżym checkoutcie S4-4 wymaga osobnego
potwierdzenia po przygotowaniu wszystkich zmian.

## Dotychczasowe wyniki

### Weryfikacja wspólnego smoke testu

Skrypt uruchomiono na lokalnym API z prawdziwym modelem i tymczasową SQLite
w trybach `sql` i `disabled`. Następnie dwukrotnie uruchomiono jego wariant SQL
przez rzeczywiste HTTP na tymczasowym kontenerze opartym na lokalnym obrazie
`asi-api:s4`, z osobną bazą i limitem 512 MiB.

| Kontrola | Rezultat |
|---|---|
| `/healthz` | HTTP 200, zgodny ref `v0` i oczekiwany tryb |
| `/predict` | HTTP 200, `yes`, prawdopodobieństwo 0.09612177100315365 w kontenerze |
| Brak lub błąd klucza | 401 i 401 |
| Niepoprawne wejście | 422 |
| Smoke SQL — pierwsza próba | `database_check=passed`, 0 → 1 rekord |
| Smoke SQL — druga próba | `database_check=passed`, 1 → 2 rekordy |
| Zgodność rekordów SQL | zgodne wejście, klasa, prawdopodobieństwo i ref |
| Brak zapisu po błędnych żądaniach | potwierdzony przez porównanie zawartości bazy |
| Smoke disabled (lokalny TestClient) | `database_check=not_required`, bez pliku bazy |

Odczyt SQLite w kontenerze odbywał się przez `docker exec` w trybie tylko do
odczytu. Tymczasowy kontener i jego baza zostały usunięte po próbach.

### Niezależne review komponentu S4-3 na Docker Desktop

Podczas review kodu `125808b54f180f666a6bdf13b05357223df75429` wykonano build
z wykorzystaniem cache oraz próby rzeczywistego HTTP, obu trybów, błędnych
żądań, odtworzenia kontenera z tym samym wolumenem i korelacji zapisów z logami.
Po poprawnej predykcji, odtworzeniu kontenera i kolejnych 12 równoległych
żądaniach baza zawierała 13 rekordów. Wszystkie identyfikatory rekordów
odpowiadały zdarzeniom w logach. Nie było OOM ani restartów.

| Tryb | Pamięć po starcie | Pamięć po predykcjach |
|---|---:|---:|
| disabled | 115,5 MiB | 119,5 MiB |
| sql | 132,2 MiB | 134,8 MiB |
| sql po odtworzeniu | 131,5 MiB | 133,2 MiB |

Kontener działał z UID 10001, `pip check` przeszedł, a kontrola obrazu
potwierdziła brak `.env`, bazy SQLite oraz zbędnych zależności treningowych.
Osobny [raport S4-3](sprint-4-container.md) zawiera pomiary Arrow na Podmanie.

### Odbiór lokalny S4-4 na Docker Desktop (21.12.2026)

Anton uruchomił wspólny smoke test na kontenerach `asi-s4-api` i
`asi-s4-disabled` z obrazu `asi-api:s4`.
Zweryfikowano działające kontenery, logi żądań, zdarzenia Docker Engine,
zawartość bazy przez odczyt SQLite i sumę pakietu.

- Gałąź: `feat/s4-4-integration`, HEAD
  `b89be7640c2c72854a2e496c5e5134983f3a59ff` z lokalnymi zmianami S4-4.
- Obraz: `sha256:f1d4b9c041a69a3b4ff5e62d04349122a5ffe6d2425b03e410f9e03d13c1df65`,
  rozmiar 732457752 B.
- Pakiet `v0`: 6406 B, 2 pliki, SHA-256 zgodny z raportem S3.
- Porty hosta: SQL 8080, disabled 8081.
- Wolumen SQL: `asi-s4-db`, montowany w `/var/lib/asi`.

| Kontrola | SQL po odtworzeniu | Disabled |
|---|---|---|
| `/healthz` | 200, `ok`, `sql`, ref `v0` | 200, `ok`, `disabled`, ref `v0` |
| Poprawna predykcja | 200, `yes`, 0.09612177100315365 | 200, `yes`, 0.09612177100315365 |
| Brak lub zły klucz | 401, 401 | 401, 401 |
| Błędne wejście | 422 | 422 |
| SQLite | 2 poprawne rekordy | plik bazy nie istnieje, brak wolumenu |
| Pamięć po smoke (limit 512 MiB) | 132,2 MiB (25,82%) | 115,6 MiB (22,57%) |
| Użytkownik procesu | UID:GID 10001:10001 | UID:GID 10001:10001 |
| OOM / restarty | false / 0 | false / 0 |

#### Trwałość danych po odtworzeniu kontenera SQL

Zdarzenia Docker Engine potwierdziły usunięcie pierwszej instancji SQL
`5a84ca9b5676` oraz utworzenie drugiej `bd25cba6439c` z tym samym wolumenem
`asi-s4-db` (montowanie przed i po odtworzeniu). Druga instancja została
utworzona o 15:50:57 UTC, a w SQLite znaleziono następujące rekordy.

| Rekord | ID | Czas zapisu (UTC) | Wynik |
|---|---|---|---|
| Przed odtworzeniem | `3e0ef1d2-8c70-40a4-be11-b3cca79678c5` | 15:49:36.349733 | `yes`, 0.09612177100315365, `v0` |
| Po odtworzeniu | `b397cf4d-e337-44a0-9bd9-1bc50d98af31` | 15:51:10.092693 | `yes`, 0.09612177100315365, `v0` |

Wejście JSON obu rekordów jest zgodne z fikcyjnym payloadem smoke.
Identyfikator drugiego rekordu odpowiada `request_id` w logu nowego kontenera.
Wpis logu predykcji `disabled` ma ID `0c95e1f8-812e-4637-ae64-d454f98456dc`.
Po odtworzeniu SQL nastąpiła jedna poprawna predykcja i trzy odrzucone żądania,
a baza zawiera dokładnie dwa rekordy. Potwierdza to zachowanie wcześniejszego
zapisu i brak dodatkowych rekordów po żądaniach 401/422.

Odczyt wyników wykonano bez wysyłania dodatkowych predykcji i bez zmiany bazy.
Ten przebieg odbył się na bieżącym lokalnym checkoutcie. Odtworzenie całej
procedury od świeżego klonu opisano w następnej sekcji.

### Niezależny odbiór ze świeżego klonu (21.12.2026)

Wykonano pełną procedurę na świeżym klonie lokalnej gałęzi
(`git clone --no-local --branch feat/s4-4-integration`) w nowym środowisku Conda,
z ponownym pobraniem modelu z W&B, obrazem zbudowanym z `--no-cache` i nowym
wolumenem. Skrypt przerywał działanie przy każdym błędzie. Kontrolował też liczbę
rekordów oraz zachowanie ID pierwszego rekordu po odtworzeniu kontenera.

- Commit: `fa96127692450c5ece0159453aaeff3de15903b6`.
- Obraz: `sha256:551aba88f344beedf8ed8607f4f15c696a6aea20150de84d86863d0c5fa072b9`,
  rozmiar 732457712 B.
- Model: `wnukdominika-polish-japanese-academy-of-information-tec/ASI-s29379-s30253/bank-marketing-model:v0`.
- Limit pamięci kontenerów: 512 MiB (536870912 B).
- Wyniki zapisano lokalnie w katalogu `asi-s4-results-20261221-170220` (w `%TEMP%`).

| Przebieg | Wynik |
|---|---|
| SQL, pierwsze uruchomienie | `database_check=passed`, 0 → 1 rekord (`c72e81ff-7223-4328-a0d7-7dca1e6629a4`) |
| SQL po odtworzeniu kontenera | `database_check=passed`, 1 → 2 rekordy (`78e6886a-bb77-4830-b656-66a34cfabe94`) |
| Zachowanie poprzedniego rekordu | tak, oba ID w SQLite |
| Disabled | `database_check=not_required`, brak pliku SQLite |
| `/healthz` i `/predict` | 200, `yes`, 0.09612177100315365, ref `v0`, tryb zgodny z oczekiwanym |
| Brak lub zły klucz | 401, 401 |
| Błędne wejście | 422 |
| OOM / restarty | false / 0 w obu kontenerach |

Skrypt zakończył się komunikatem `CLEAN SMOKE TEST PASSED`.
Przebieg ten nie obejmował `pytest`, pre-commit ani kontroli Kedro.

### Testy i kontrole kodu

| Kontrola | Wynik |
|---|---|
| Testy API po poprawkach UTF-8 i korelacji logów | 351 passed |
| `pytest -q tests/test_smoke_api.py` | 40 passed |
| Regresja API, smoke API/modelu, artefaktów i provenance | 421 passed |
| Smoke API i higiena repozytorium po korekcie importu Pydantic | 46 passed |
| Pre-commit dla skryptu, nowych testów smoke i dokumentacji | wszystkie właściwe hooki przeszły |
| CI PR #47 na Windows, Ubuntu i macOS | zielone podczas review S4-3 |
| Pełny `pytest -q`, `pre-commit run --all-files`, `kedro run --env ci` (także `experiments_test` z `autogluon_enabled=false`), `check_dod.py --sprint 1 --strict`, `docker compose version` (21.12.2026) | wszystkie przeszły |
| CI po scaleniu S4-4 do main | oczekuje na scalenie |

## Instrukcja końcowego niezależnego odbioru

Komendy uruchamia się z PowerShell. Po publikacji gałęzi S4-4 pobierz świeży
checkout do osobnego katalogu (po scaleniu wybierz `main` zamiast gałęzi).

```powershell
git clone --branch feat/s4-4-integration https://github.com/arrow501/ASI-s29379-s30253.git asi-s4-smoke
Set-Location asi-s4-smoke
git rev-parse HEAD
conda env create -n asi-s4-smoke -f environment.yml
conda activate asi-s4-smoke
python -m pip install --no-deps -e .
python -m pip install -r requirements/preflight-s2.txt -r requirements/preflight-s3.txt -r requirements/preflight-s4.txt -r requirements/benchmark-s3.txt -c constraints.txt
python -m pip check
python scripts/check_env.py
```

Pobierz zatwierdzoną wersję modelu na hoście (wymaga dostępu W&B) i przygotuj obraz.

```powershell
$release = Get-Content docs/notes/results/sprint-3-production.json -Raw | ConvertFrom-Json
$env:WANDB_MODE = "online"
wandb login
python scripts/manage_model_package.py download --artifact $release.artifact_ref --output data/06_models/production
$env:WANDB_MODE = "disabled"
$env:KEDRO_DISABLE_TELEMETRY = "1"
Remove-Item Env:API_KEY -ErrorAction SilentlyContinue
python scripts/setup_api_env.py
docker build --no-cache -f docker/api.Dockerfile -t asi-api:s4 .
```

Wykonaj [uruchomienie i odbiór kontenera](../../../docker/README.md#odbiór):

1. Uruchom SQL na dedykowanym wolumenie z limitem 512 MiB.
2. Wykonaj smoke, zapisz JSON-owy wynik i porównaj `prediction_id` z logiem.
3. Zmierz pamięć za pomocą `docker stats --no-stream`.
4. Odtwórz kontener z tym samym wolumenem i ponów smoke. Sprawdź zachowanie
   wcześniejszych rekordów.
5. Uruchom `disabled` i przeprowadź smoke bez dostępu do bazy.

Po odbiorze uruchom:

```powershell
pytest -q
pre-commit run --all-files
kedro run --env ci
kedro run --env ci --pipelines experiments_test --params experiments.autogluon_enabled=false
python scripts/check_dod.py --sprint 1 --strict
docker compose version
```

Zapisz datę, SHA checkoutu, wersję środowiska, wersję artefaktu, identyfikator
obrazu, wyniki smoke, stan SQLite, limit i pomiar pamięci oraz rezultaty kontroli.
Wpisz wyniki dopiero po wykonaniu komend. Po scaleniu zapisz wynik CI na `main`.

## Checklista odbioru S4

Kryteria są oparte na [Definition of Done S4](../../sprints/SPRINT_4.md#definition-of-done).

- [x] Kontrakt predykcji, `/healthz`, walidacja i jednorazowe ładowanie modelu.
- [x] Wspólna normalizacja i preprocessing wewnątrz modelu, konfiguracja pydantic-settings.
- [x] Autoryzacja, oba tryby persistence i logi JSON.
- [x] Kontener, konfigurowalny port, trwałość SQLite i limit pamięci w review S4-3.
- [x] Smoke HTTP w obu trybach na Docker Desktop, zgodny zapis w SQLite i trwałość po odtworzeniu kontenera.
- [x] Testy regresji smoke oraz poprawki testów z review S4-3.
- [x] Szkic ADR-3 scalony z S4-3.
- [x] Niezależny końcowy odbiór ze świeżego checkoutu S4-4 (`fa96127`), w tym smoke obu kontenerów.
- [x] Pełne testy, pre-commit i kontrole pipeline'ów po zakończeniu prac.
- [x] Kontrola diffu pod kątem sekretów i niepożądanych plików (bez uwag).
- [ ] Zielone CI na wspieranych systemach po scaleniu S4-4 do `main`.
- [ ] Wyniki pre-flight GCP i Docker Compose dla obu osób.

## Przekazanie do Sprintu 5

| Element | Stan po S4 |
|---|---|
| API i model | Obraz z `v0`, endpointy `/healthz` i `/predict`, autoryzacja `X-API-Key` |
| Konfiguracja | `MODEL_PACKAGE_PATH`, `PORT`, `PERSISTENCE_MODE`, `DATABASE_URL`, `API_KEY` |
| Persistence | `PredictionRepository`, SQLite na wolumenie lub `disabled` |
| Smoke | `scripts/smoke_api.py`; konfigurowalne HTTP, odczyt SQLite, do rozszerzenia o PostgreSQL |
| Pomiary | Zarejestrowane próby z limitem 512 MiB |
| Decyzja architektoniczna | [ADR-3](../../adr/0003-model-delivery.md), przyjęty w zakresie S4, rozwijany w S5–S6 |

Każda osoba oddzielnie sprawdza Docker Compose i własne dostępy GCP zgodnie z
[instrukcją pre-flightu](../../GCP_CREDENTIALS_PREFLIGHT.md).
Wyniki dostępu dla obu osób pozostają do uzupełnienia. W raporcie nie zapisujemy
kluczy, tokenów ani danych uwierzytelniających.
