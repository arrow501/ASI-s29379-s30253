# ASI — projekt zespołowy

W tym repozytorium pracujecie jako zespół nad kompletnym systemem ML. W ciągu sześciu sprintów
rozwijacie jeden wspólny projekt: od danych i poprawnego eksperymentu, przez reprodukowalny
pipeline i wybór modelu, aż po API, persistence, interfejs użytkownika, konteneryzację
i wdrożenie w Google Cloud.

Zaimplementowane są przygotowanie danych, pipeline Kedro, eksperymenty i pakowanie
modelu (S1–S3) oraz API z autoryzacją, SQLite i kontenerem (S4).
Komponent kontenerowy sprawdzono na Podmanie i Docker Desktop. W S4-4 dodano wspólny
smoke test API z kontrolą rzeczywistego zapisu do SQLite. Wyniki i stan odbioru
integracyjnego zapisujemy w [raporcie S4-4](docs/notes/results/sprint-4-smoke.md).
UI, Compose i wdrożenie pozostają w S5–S6.
[Uruchomienie API w kontenerze](docker/README.md) · [Raport odbioru S4-3](docs/notes/results/sprint-4-container.md).

<!-- KARTA-PROJEKTU:START -->
## Karta projektu (wypełnia zespół w Sprincie 1)

| Pole | Wartość |
|---|---|
| Zespół i integrator Sprintu 1 | Arrow (s29379) i Anton (s30253); integrator: Arrow (s29379) |
| Dataset (id z `docs/datasets.md`) | `bank_marketing` — Bank Marketing (`bank-full`) |
| Źródło, licencja i cytowanie (DOI) | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing), CC BY 4.0, DOI: [10.24432/C5K306](https://doi.org/10.24432/C5K306) |
| Data pobrania danych | 2026-10-18 (UTC) |
| SHA-256 pliku danych (`fingerprint.json`) | `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d` |
| Dane osobowe w zbiorze i sposób postępowania | Zbiór nie zawiera imion, nazwisk ani identyfikatorów bezpośrednich, ale zawiera atrybuty finansowe i kampanijne klientów. Pełne dane pozostają poza Gitem; w demonstracji API/UI używamy wyłącznie fikcyjnych rekordów. |
| Target i klasa pozytywna | `y`; klasa pozytywna `yes` — klient założy lokatę terminową |
| Metryka główna i uzasadnienie | F1 dla klasy `yes`. Klasa pozytywna stanowi 11,70% danych, a F1 równoważy precision i recall przy priorytetyzacji klientów; sama accuracy byłaby myląca. |
| Użytkownik systemu i decyzja, którą wspiera model | Zespół marketingu banku; model wspiera priorytetyzację klientów do kontaktu telefonicznego przed poznaniem wyniku bieżącej rozmowy. |
<!-- KARTA-PROJEKTU:END -->

## Mapa projektu

| Sprint | Daty | Warstwa systemu | Główny rezultat |
|---|---|---|---|
| S1 | 15.10 – 29.10.2026 | dane i poprawny eksperyment | kontrakt danych, input normalization, baseline, CI |
| S2 | 29.10 – 12.11.2026 | reprodukowalny pipeline | `kedro run` od surowych danych do modelu i metryk |
| S3 | 12.11 – 26.11.2026 | eksperymenty i artefakt | model produkcyjny jako pakiet ładowalny poza treningiem |
| S4 | 26.11 – 17.12.2026 | usługa, stan, kontener | API z tokenem dostępu i persistence, w kontenerze |
| S5 | 17.12.2026 – 07.01.2027 | system lokalny | API + UI + Postgres uruchamiane jedną komendą |
| S6 | 07.01 – 21.01.2027 | platforma i obserwowalność | system w Cloud Run, sekret, logi, release v1.0 |

Szczegóły każdego sprintu: `docs/sprints/SPRINT_N.md`. Release candidate Sprintu 6 jest
14.01.2027, finał i demo 21.01.2027.

## Zespoły

- Rekomendowane zespoły liczą 3–4 osoby.
- Praca w parach jest dopuszczalna. Para realizuje ten sam zakres CORE i musi liczyć się
  z większym obciążeniem na osobę.
- Elementy OPTIONAL pozostają opcjonalne dla wszystkich zespołów, niezależnie od ich wielkości.
- W każdym sprincie każda osoba ma co najmniej jeden owned item, robi merytoryczne review
  cudzej pracy, a rola integratora sprintu rotuje.

## Datasety

Wszystkie projekty dotyczą binary classification. Dataset wybieracie z listy w
[`docs/datasets.md`](docs/datasets.md) — tam są też ALLOWED i EXCLUDED FEATURES, moment
predykcji i strategia splitu. Kilka zespołów może wybrać ten sam dataset.

## Przygotowanie środowiska

Wymagania: Miniforge (conda), Git i Python 3.11 w środowisku `asi-ml`.
VS Code jest wspieranym edytorem. Na macOS przed instalacją LightGBM wykonaj
`brew install libomp`. W&B wymaga macOS 13 lub nowszego.

```bash
git clone <adres repozytorium zespołu>
cd <katalog repozytorium>
conda env create -f environment.yml
conda activate asi-ml
python -m pip install --no-deps -e .
python -m pip install -r requirements/preflight-s2.txt -r requirements/preflight-s3.txt -r requirements/preflight-s4.txt -r requirements/benchmark-s3.txt -c constraints.txt
python -m pip check
pre-commit install
python scripts/check_env.py
pytest
```

Jeśli środowisko `asi-ml` już istnieje, zamiast tworzenia użyj
`conda env update -n asi-ml -f environment.yml --prune`, a następnie powtórz instalacje pip.
Pełny test pakietu AutoGluona włączysz przez `pytest --run-autogluon-package`.
Podstawowe CI instaluje zależności Sprintów 2–4, sprawdza baseline i lokalny pakiet
bez treningu AutoGluona i połączenia z W&B.
Instrukcja niezależnego pobrania modelu: [smoke production](docs/notes/sprint-3-smoke-test.md).

### Workspace w VS Code

Otwórz [`ASI.code-workspace`](ASI.code-workspace) przez **File → Open Workspace
from File** lub wpisz `code ASI.code-workspace` w terminalu. Plik otwiera całe
repozytorium i ustawia pytest, importy z `src` oraz formatowanie Python przez
Ruff. VS Code zaproponuje też rozszerzenia do Pythona, notebooków i YAML.
Ścieżki są względne, więc każdy może używać tego samego pliku.

Po instalacji środowiska wybierz **Python: Select Interpreter → asi-ml**.
W notebooku kliknij **Select Kernel → Select Another Kernel → Python Environments
→ asi-ml**. VS Code zapamięta ten wybór lokalnie. Wybrany interpreter służy
również do debugowania przez F5 i uruchamiania testów z panelu testów.

W **Tasks: Run Task** znajdziesz zadania z prefiksem **ASI:**: sprawdzenie
środowiska i konfiguracji, testy, pre-commit, pobranie danych, uruchomienie
baseline oraz sprawdzenie wymagań Sprintu 1. Wszystkie korzystają z
`conda run -n asi-ml python …`. Wymagają gotowego środowiska `asi-ml` i polecenia
`conda` w PATH. Jeśli VS Code nie znajduje Condy, otwórz workspace poleceniem
`code ASI.code-workspace` z terminala, w którym działa `conda`.

Przed uruchomieniem baseline na pełnym zbiorze pobierz dane. Wynik trafi do
`metrics.json`. Zadanie dla próbki CI zapisuje wynik w ignorowanym pliku
`.pytest_cache/metrics_ci.json`.

Ten sam test z katalogu głównego repozytorium:

```bash
ASI_DATA_MODE=sample ASI_METRICS_PATH=.pytest_cache/metrics_ci.json \
  python scripts/run_notebook.py notebooks/02_baseline.ipynb
python scripts/check_metrics.py .pytest_cache/metrics_ci.json --data-mode sample
```

Względna ścieżka `ASI_METRICS_PATH` jest liczona od katalogu głównego repozytorium,
również gdy kernel notebooka pracuje w `notebooks/`.

Przy commitowaniu aktywuj `asi-ml` w terminalu, żeby hooki miały dostęp do
zależności projektu. Ruff formatuje pliki Python przy zapisie, a pre-commit
sprawdza zmiany przed commitem.

Najważniejsze pliki Sprintu 1:

| Plik | Kto edytuje | Po co |
|---|---|---|
| `project.yaml` | zespół | wybrany dataset, typy cech, parametry splitu |
| `src/asi_project/data.py` | zespół | input normalization i training-only filtering |
| `src/asi_project/model.py` | zespół | sklearn Pipeline z model preprocessing |
| `notebooks/01_eda.ipynb` | zespół | EDA i decyzje o danych |
| `notebooks/02_baseline.ipynb` | zespół | baseline i `metrics.json` |
| `docs/architecture.md` | zespół | aktualny diagram i architektura systemu |
| `src/asi_project/datasets.yaml` | prowadząca | kontrakt datasetów — nie edytujemy |

## Kedro quickstart — Sprint 2

Polecenia wykonuj z katalogu repozytorium, po utworzeniu środowiska `asi-ml`
zgodnie z [instrukcją środowiska](#przygotowanie-środowiska). Zainstaluj pakiet i zależności:

```bash
conda activate asi-ml
python -m pip install --no-deps -e .
python -m pip install -r requirements/preflight-s2.txt -c constraints.txt
kedro info
kedro registry list
```

Kontekst Kedro czyta `project.yaml` z katalogu wybranego projektu. Kolejność
ustawień to: `project.yaml` i kontrakt datasetu → `conf/base` → wybrane środowisko
(`local` albo `ci`) → parametry CLI. Częściowe nadpisania zachowują pozostałe pola;
naruszenia kontraktu są odrzucane przed wykonaniem nodów. Jawnie wybrany katalog
ma pierwszeństwo przed `ASI_PROJECT_ROOT` i bieżącym katalogiem terminala.

Pełny pipeline wykonuje przygotowanie danych, chronologiczny split 80/20, trening
LogisticRegression i dummy oraz zapis modelu i metryk. Notebook nie jest wymagany.

```bash
# Próbka jest w repozytorium; pełne dane nie są potrzebne.
kedro run --env ci

# Pełne dane Bank Marketing pobierane ze źródła zapisanego w kontrakcie.
python scripts/download_data.py
kedro run
```

| Tryb | Model wraz z preprocessingiem | Metryki |
| --- | --- | --- |
| `local` (domyślny) | `data/06_models/baseline.pkl` | `data/08_reporting/metrics.json` |
| `ci` | `data/06_models/ci/baseline.pkl` | `data/08_reporting/ci/metrics.json` |

Wyniki są ignorowane przez Git. Referencyjny `metrics.json` z S1 pozostaje bez zmian.
Pełną integrację i ponowny odczyt zapisanych artefaktów sprawdzisz poleceniem
`python scripts/check_pipeline_integration.py --env ci` (lub `--env local`).

GitHub Actions uruchamia pre-commit, pytest i `kedro run --env ci` na
Linuksie, Windowsie i macOS z Pythonem 3.11. Parametry i nadpisania opisuje
[konfiguracja Kedro](docs/notes/sprint-2-interfaces.md), a połączenie obu pipeline’ów
[handoff S2-2/S2-3](docs/notes/sprint-2-handoff.md).

## Visual exploration — marimo (opcjonalne)

To opcjonalne narzędzie poza sylabusem. Nie jest potrzebne do wymaganych notebooków
ani pipeline'u Kedro. W aktywnym środowisku `asi-ml` pierwsze uruchomienie:

```bash
python scripts/visual_exploration.py --setup --sample
```

Jedna komenda instaluje przypięte dodatki, udostępnia lokalny pakiet projektu i
otwiera marimo na próbce zapisanej w repo — bez pobierania pełnych danych.
Kolejne uruchomienia: `python scripts/visual_exploration.py`.
W VS Code dostępne są zadania **ASI: set up visual exploration (optional)**
i **ASI: visual exploration (marimo, asi-ml)**.

Notebook 03 zawiera PCA z płynną rotacją, hover, zaznaczanie regionów, t-SNE,
wykresy chronologiczne i boczny spis treści. PCA i t-SNE używają pierwszych 80% danych;
diagnostyka splitów pokazuje też końcowy test, oglądany już we wcześniejszych eksploracjach.
Notebook nie trenuje modeli. Bez `--sample` wybiera pełne dane, jeśli są lokalnie dostępne;
w przeciwnym razie próbkę CI. Serwer nasłuchuje tylko lokalnie.
Notebooki 01 i 02 pozostają w swoim oryginalnym formacie.
Instrukcje przejęcia przez marimo-pair i opis matematyki:
[Visual exploration](docs/notes/visual-exploration.md).

## Quickstart API (Sprint 4)

Po przygotowaniu środowiska `asi-ml` uruchom Docker Desktop lub Docker Engine.
Zatwierdzony model `bank-marketing-model:v0` pobieramy przed buildem na hoście,
a gotowy obraz API działa bez W&B i bez treningu. Pełne dane bankowe nie są
potrzebne do uruchomienia usługi.

1. Pobierz pakiet, przygotuj lokalny `.env` i zbuduj obraz według
   [instrukcji Docker](docker/README.md#przygotowanie-i-build).
2. Uruchom kontener z wolumenem SQLite na porcie 8080 według
   [instrukcji uruchomienia](docker/README.md#uruchomienie).
3. W PowerShell uruchom wspólny smoke test (z katalogu głównego repozytorium).

```powershell
$release = Get-Content docs/notes/results/sprint-3-production.json -Raw | ConvertFrom-Json
python scripts/smoke_api.py --base-url http://127.0.0.1:8080 --persistence sql --expected-ref $release.artifact_ref --container asi-s4-api --sqlite-path /var/lib/asi/predictions.sqlite
```

Wynik JSON zawiera wersję modelu, predykcję, wyniki kontroli autoryzacji i walidacji,
identyfikator nowego rekordu oraz liczby rekordów przed i po zapisie.
Oczekiwany wynik to `http_checks=passed` i `database_check=passed`.
API udostępnia też interaktywną dokumentację pod [localhost:8080/docs](http://localhost:8080/docs).

Tryb bez zapisu, ponowienie kontenera z tym samym wolumenem oraz kontrolę pamięci
opisano w [odbiorze kontenera](docker/README.md#odbiór). Testy smoke działają również
w zwykłym pytest na lekkim modelu i tymczasowej bazie.

## Gałęzie, Pull Requesty i review

- Gałąź `main` jest chroniona. Każda zmiana trafia przez gałąź i Pull Request.
- Jedna gałąź na jedno zadanie, np. `s1/data-contract`, `s1/baseline`.
- PR przegląda osoba inna niż autor. Review jest merytoryczne: recenzent sprawdza zgodność
  z kontraktem i DoD, a nie tylko styl.
- PR scalamy po zielonym CI i akceptacji recenzenta.
- Opis PR wypełniamy według szablonu (w tym informację o użyciu narzędzi AI).
- Przy pracy w parze dopiszcie w commicie `Co-authored-by: Imię Nazwisko <email>`.
- Nie ma wymogu konkretnej liczby PR-ów na osobę. Liczy się owned item i realny wkład.

## Zasady danych

- Pełne dane nigdy nie trafiają do repozytorium. Pobiera je `scripts/download_data.py`
  do `data/01_raw/<id datasetu>/` (katalog ignorowany przez git).
- W repozytorium jest tylko próbka CI `data/01_raw/sample.csv` (maks. 500 KB, obie klasy
  targetu), tworzona przez `scripts/make_ci_sample.py`.
- Odcisk SHA-256 pliku danych (z `fingerprint.json`) wpisujecie do karty projektu.
- Do X modelu trafiają wyłącznie ALLOWED FEATURES wybranego datasetu.
- Plików `.env` nie commitujemy; w repozytorium może być tylko `.env.example`
  bez prawdziwych wartości.
- Zbiory są na licencji CC BY 4.0 — podajcie źródło i cytowanie w karcie projektu.

## Testy, pre-commit i CI

```bash
pytest                       # wszystkie testy
pre-commit run --all-files   # ruff (lint i formatowanie), nbstripout, hooki plików
python scripts/check_dod.py --sprint 1  # raport Definition of Done Sprintu 1
```

Hooki pre-commit działają przy każdym commicie po `pre-commit install`. Commitujcie
w aktywnym środowisku `asi-ml`.

CI (GitHub Actions, `.github/workflows/ci.yml`) przy każdym pushu do `main` i każdym PR:

1. buduje środowisko z `environment.yml` i sprawdza wersje bibliotek;
2. uruchamia pre-commit na wszystkich plikach;
3. uruchamia `pytest`;
4. gdy w repozytorium jest `metrics.json`, wykonuje notebook 02 od początku do końca na
   próbce CI i sprawdza wynik;
5. publikuje raport Definition of Done w podsumowaniu joba.

CI nie korzysta z sekretów ani eksperymentów W&B/AutoGluona online.
Lokalne eksperymenty Sprintu 3 — holdout, bagging i foldy chronologiczne:
[komendy, kontrakt wyników i ograniczenia](docs/notes/sprint-3-local-experiments.md).
Porównanie jakości i kosztów modeli: [raport #19](docs/notes/sprint-3-model-comparison.md)
i [decyzja ADR-2](docs/adr/0002-wybor-modelu.md).
Opcjonalne logowanie eksperymentów: [W&B — tymczasowy dostęp, konfiguracja i ponowienia](docs/notes/sprint-3-wandb.md).
Zapis pakietu z gotowego eksperymentu, publikacja W&B Artifact, pobranie i predykcja bez treningu:
[komendy obsługi pakietu](src/asi_project/README.md#komendy-obsługi-pakietu).
Odbiór wybranego modelu: [smoke test `production` na świeżym checkoutcie](docs/notes/sprint-3-smoke-test.md).
Zwykłe CI sprawdza pakiet lokalnie bez sekretów; osobny workflow **Production model smoke**
pobiera zatwierdzoną wersję z W&B i zapisuje raport pięciu predykcji.
Stan wymagań i dowody odbioru: [zamknięcie Sprintu 3](docs/notes/sprint-3-closeout.md).

## Definition of Done Sprintu 1

- CI na `main` jest zielone, a żaden test z `tests/test_project.py` nie jest pominięty.
- Świeży klon → środowisko → dane → notebook 02 od zera → `metrics.json`.
- Kontrakt danych potwierdza dokładnie dwie klasy targetu i obecność klasy pozytywnej.
- LogisticRegression porównana z DummyClassifier na metryce głównej.
- `metrics.json` z pełnych danych przechodzi walidację.
- Karta projektu i diagram architektury są uzupełnione.
- Każda osoba ma owned item z merytorycznym review innej osoby.

Pełna lista i kroki: [`docs/sprints/SPRINT_1.md`](docs/sprints/SPRINT_1.md).
Wynik integracji i pozostałe potwierdzenia: [podsumowanie Sprintu 1](docs/notes/sprint-1-wrap-up.md).

## Architektura S1–S6

Docelowy system budujemy warstwami — każdy sprint aktywuje i rozwija kolejną:

dane → pipeline → eksperymenty i artefakt → API i stan → UI i compose → chmura

S1–S4 mają działający kod komponentów, a katalogi S5–S6 zawierają opisy planowanych
kontraktów. Bazowe moduły S1 zachowują niezależność od Kedro, W&B i AutoGluona.

| Element / katalog | Sprint | Rola |
|---|---|---|
| `src/asi_project/datasets.yaml` | S1 | kontrakt datasetów (prowadząca) |
| `project.yaml` | S1 | decyzje zespołu: dataset, typy cech, split |
| `src/asi_project/` (`config`, `data`, `model`, `metrics`, `download`) | S1 | kontrakt danych, trzy typy przetwarzania, baseline, metryki |
| `notebooks/` | S1 | EDA i baseline |
| `data/01_raw/` | S1 | pełne dane (poza gitem) i próbka CI |
| `scripts/` | S1, rozszerzany w S3–S6 | dane, środowisko, pakowanie, smoke modelu, setup i wspólny smoke API |
| `tests/` | S1–S4 | testy kontraktów, nodów, eksperymentów, pakietów i API |
| `.github/workflows/ci.yml` | S1 → S6 | CI rośnie razem z systemem |
| `conf/` (`base`, `local`, `ci`) | S2 | konfiguracja Kedro |
| `src/asi_project/pipelines/` | S2 → S3 | baseline S2 i trzy protokoły eksperymentów S3 |
| `data/02_intermediate/`, `data/06_models/`, `data/08_reporting/` | S2 → S3 | opcjonalne dane pośrednie oraz zapisane modele i raporty (poza gitem) |
| pakiet modelu (opis w `src/asi_project/README.md`) | S3 | katalog z modelem i `metadata.json` |
| `docs/model_card.md` | S3 | Model Card |
| `src/asi_project/api/` | S4 | usługa: kontrakt, ustawienia, persistence |
| `docker/` | S4 → S5 | obraz API w S4; obraz UI i Compose w S5 |
| `ui/` | S5 | interfejs Streamlit |
| `deploy/` | S6 | Cloud Run, Secret Manager, release |
| `docs/adr/` | S2 → S6 | ADR-1, ADR-2, ADR-3 |
| `docs/sprints/`, `github_issues/` | S1–S6 | wymagania sprintów |

Ogólną architekturę warstw opisuje [`docs/architecture.md`](docs/architecture.md).
Przypięte instalacje kolejnych sprintów: `requirements/preflight-s2.txt` (Kedro, pod koniec S1),
`requirements/preflight-s3.txt` (W&B i AutoGluon, pod koniec S2) oraz
`requirements/preflight-s4.txt` (FastAPI, Uvicorn, SQLAlchemy i testy HTTP).
Obraz API korzysta z osobnego, minimalnego `requirements/api-runtime.txt`.
