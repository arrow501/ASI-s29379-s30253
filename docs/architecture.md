# Architektura systemu

Aktualny system obejmuje przygotowanie danych, trening i eksperymenty, wersjonowanie
modelu oraz usługę API działającą w kontenerze z opcjonalnym zapisem predykcji do SQLite.
W S4-4 dodano wspólny smoke test API z kontrolą zawartości SQLite.
UI, Compose i wdrożenie w chmurze należą do S5–S6.

## Przepływ danych, modelu i predykcji

<!-- DIAGRAM-V0:START -->
```mermaid
flowchart TB
    subgraph TRAINING["Trening i eksperymenty — host"]
        RAW["UCI Bank Marketing<br/>pełne dane poza Gitem / próbka CI"]
        CONTRACT["datasets.yaml + project.yaml"]
        PREP["Kedro data_processing<br/>walidacja, normalize_input, training-only filtering"]
        TRAIN["Chronologiczny split i trening<br/>preprocessing w sklearn Pipeline"]
        SELECT["Wybór modelu i progu na validation"]
        PACKAGE["Pakiet modelu<br/>model/ + metadata.json"]
        RAW --> PREP --> TRAIN --> SELECT --> PACKAGE
        CONTRACT -.-> PREP
        CONTRACT -.-> TRAIN
        SELECT --> REPORT["Metryki i raporty eksperymentów"]
    end
    PACKAGE -->|"publikacja zatwierdzonego modelu"| WB["W&B Artifact: bank-marketing-model:v0"]
    REPORT -.->|"opcjonalny tracking"| WBREPORT["W&B experiment-report"]
    WB --> DOWNLOAD["Pobranie na hoście<br/>kontrola ref i SHA-256 + receipt"]
    DOWNLOAD --> BUILD["Dockerfile + runtime pip<br/>weryfikacja pakietu podczas builda"]
    BUILD --> IMAGE["Obraz API z pakietem v0"]
    subgraph SERVING["Kontener API — jeden proces, UID 10001"]
        START["Start: ApiSettings, weryfikacja receipt i sumy,<br/>load_model_package raz"]
        HEALTH["GET /healthz<br/>status, model_version, persistence"]
        PRED["POST /predict<br/>X-API-Key, walidacja, predict_model_package"]
        REPO["PredictionRepository"]
        START -.-> HEALTH
        START -.-> PRED
        PRED --> REPO
        REPO -->|sql| SQL["SQLAlchemy + transakcja"]
        REPO -->|disabled| NONE["Bez zapisu"]
        SQL -->|commit| RESPONSE["HTTP 200: prediction, probability_positive, model_version"]
        NONE --> RESPONSE
        RESPONSE -.-> LOG["JSON stdout: request_id, wynik lub błąd"]
        PRED -.->|"błąd predykcji"| LOG
        SQL -.->|"błąd zapisu"| LOG
    end
    IMAGE --> START
    ENV["Konfiguracja runtime<br/>API_KEY, PORT, MODEL_PACKAGE_PATH,<br/>PERSISTENCE_MODE, DATABASE_URL"] --> START
    SQL --> VOLUME[("Nazwany wolumen SQLite<br/>predictions.sqlite")]
    CLIENT["Klient HTTP"] --> HEALTH
    CLIENT --> PRED
    HEALTH --> CLIENT
    RESPONSE --> CLIENT
    SMOKE["scripts/smoke_api.py — host<br/>HTTP i oczekiwana wersja modelu"] -.-> HEALTH
    SMOKE -.-> PRED
    SMOKE -.->|"sql: odczyt przez docker exec"| VOLUME
```
<!-- DIAGRAM-V0:END -->

## Trening i pakiet modelu

- Kontrakt danych w `src/asi_project/datasets.yaml` oraz decyzje zespołu w `project.yaml`
  określają target `y`, cechy i chronologiczną strategię podziału.
- Pipeline Kedro przekazuje `prepared_data` z `data_processing` do `data_science`.
  Normalizacja wejścia jest wspólna dla treningu i predykcji, a filtrowanie rekordów bez targetu
  dotyczy treningu. Imputacja, skalowanie i kodowanie wymagające `fit` pozostają w modelu.
- Eksperymenty obejmują holdout, foldy chronologiczne i bagging. Konfigurację i próg
  wybieramy na validation przed końcowym testem. Raporty i pakiety są zapisywane lokalnie;
  tracking W&B jest opcjonalny. Publikacja zatwierdzonego modelu jest osobną operacją.
- Produkcyjny `v0` to chronologiczny baseline LogisticRegression ze sklearn Pipeline.
  Metadane zawierają kontrakt cech, próg, metryki, wersje bibliotek i pochodzenie modelu.
  Potwierdzenie `.wandb.json` wskazuje konkretny ref i sumę pakietu;
  starszy `v0` jest weryfikowany względem sumy z raportu S3.

Szczegóły: [ADR-1 — przetwarzanie](adr/0001-gdzie-zyje-przetwarzanie.md),
[ADR-2 — wybór modelu](adr/0002-wybor-modelu.md), [Model Card](model_card.md),
[pakiet modelu i komendy](../src/asi_project/README.md).

## API, stan i kontener

Usługa wczytuje i sprawdza pakiet jednokrotnie przy starcie. `/healthz` jest dostępne bez
klucza; `/predict` wymaga `X-API-Key`, waliduje jedno wejście bez targetu i używa
`predict_model_package` wraz z zapisanym preprocessingiem i progiem. Błędy autoryzacji
lub walidacji nie uruchamiają predykcji. W trybie SQL zapis zatwierdza się przed HTTP 200,
a błąd zapisu zwraca 503. `request_id` w JSON logu odpowiada `predictions.id`.
Tryb `disabled` nie otwiera bazy ani nie tworzy jej pliku. Plik SQLite znajduje się
poza obrazem na nazwanym wolumenie, który zachowuje stan po odtworzeniu kontenera.

Obraz Python 3.11 slim zawiera minimalne zależności pip i pobrany pakiet `v0`.
Budowanie oraz uruchamianie API wykorzystują gotowe pliki modelu, a sekret i ustawienia
są przekazywane w runtime. API nasłuchuje na `0.0.0.0:$PORT`; klient hosta korzysta
z mapowanego portu, klient na wspólnej sieci kontenerowej z nazwy usługi i portu
wewnętrznego. Wymiana modelu oznacza ponowny build i tag obrazu. Opcjonalnie można
wskazać inny zweryfikowany pakiet przez `MODEL_PACKAGE_PATH`.

Szczegóły: [kontrakt HTTP i persistence](../src/asi_project/api/README.md),
[uruchomienie kontenera](../docker/README.md), [ADR-3 — decyzja S4](adr/0003-model-delivery.md),
[wyniki odbioru S4-3](notes/results/sprint-4-container.md).

## Integracja i dalszy rozwój

Obraz z produkcyjnym modelem, HTTP, SQLite i sieć kontenerowa zostały zweryfikowane
na Podmanie i Docker Desktop. Wspólny `scripts/smoke_api.py` sprawdza usługę z hosta,
niezależnie od procesu API: status, model, persistence, predykcję i odrzucanie
błędnych żądań. Dla `sql` porównuje rekordy SQLite przed i po żądaniach;
dla `disabled` kontrola bazy jest pomijana. Adres usługi, wersja i tryb
pozostają parametrami skryptu.

Wyniki dotychczasowej weryfikacji i otwarte kryteria odbioru zawiera
[raport S4-4](notes/results/sprint-4-smoke.md). Końcowy odbiór na `main` wymaga
potwierdzenia po scaleniu.

| Etap | Zakres |
| --- | --- |
| S5 | Streamlit jako klient HTTP, PostgreSQL jako implementacja repository, wspólne środowisko Docker Compose |
| S6 | Obrazy `linux/amd64` w Cloud Run, Secret Manager, Cloud Logging, persistence domyślnie wyłączone |

Architektura treningu pozostaje dostępna niezależnie od usługi i umożliwia odtworzenie
modelu oraz ponowne przygotowanie jego pakietu.
