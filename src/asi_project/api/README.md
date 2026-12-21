# API — usługa predykcji Bank Marketing

Moduł udostępnia model przygotowany w Sprincie 3 przez FastAPI.
Klasa pozytywna oznacza `yes` — klient założy lokatę.

## Aktualny stan

Zaimplementowano:

- schematy Pydantic żądania, odpowiedzi predykcji i healthchecka;
- walidację typów, zakresów, braków i kategorii Bank Marketing;
- aplikację FastAPI z `GET /healthz` i `POST /predict`;
- wspólną konfigurację przez pydantic-settings i `.env.example`;
- uruchomienie serwera z portem odczytanym z konfiguracji;
- interfejs repository, klasę rekordu predykcji i implementacje `disabled` i `sql`;
- przekazanie poprawnej predykcji do repository przed odpowiedzią HTTP;
- mapowanie `PersistenceError` na HTTP 503;
- logi JSON predykcji na stdout;
- wczytanie lokalnego pakietu modelu podczas startu aplikacji;
- odczyt konkretnej wersji z potwierdzenia artefaktu;
- sprawdzenie sumy SHA-256 pakietu, Git SHA i fingerprintu danych przy starcie.

Identyfikator `request_id` w logu odpowiada `predictions.id` w trybie SQL.
Istniejące bazy wymagają jawnej migracji przy zmianie schematu (`create_all` nie aktualizuje tabel).

Uruchomienie kontenera i wspólny smoke test opisano w
[docker/README.md](../../../docker/README.md).

`/predict` wymaga `X-API-Key`, a `/healthz` pozostaje dostępne bez tokenu.

## Pliki

| Plik | Rola |
| --- | --- |
| `__init__.py` | Pakiet API |
| `app.py` | Tworzenie aplikacji, wczytanie modelu, `/healthz` i `/predict` |
| `settings.py` | ApiSettings: wspólne ustawienia z env, `.env` i argumentów |
| `repository.py` | PredictionRecord, interfejs persistence, disabled, fabryka repository i PersistenceError |
| `sql_repository.py` | Model ORM i transakcyjny zapis SQLite |
| `__main__.py` | Uruchomienie `python -m asi_project.api` z portem z ApiSettings |
| `schemas.py` | Schematy Pydantic i walidacja danych |
| `.env.example` | Wzór konfiguracji kopiowany do lokalnego `.env` w katalogu repozytorium |

Testy znajdują się w `tests/api/`.

## Instalacja zależności

Polecenia wykonuj w katalogu repozytorium, w aktywnym środowisku projektu:

```powershell
python -m pip install -r requirements/preflight-s4.txt -c constraints.txt
python -m pip install --no-deps -e .
python -m pip check
```

`preflight-s4.txt` zawiera zależności API i testów HTTP.
Biblioteki potrzebne do wczytania konkretnego modelu muszą dodatkowo
odpowiadać jego `metadata.json`.

## Pakiet modelu i potwierdzenie wersji

Przed uruchomieniem API przygotuj lokalny pakiet modelu ze Sprintu 3.
Serwer nie pobiera modelu podczas obsługi żądań i nie wymaga wtedy połączenia z W&B.

Wymagana struktura:

```text
katalog-modeli/
├── production/
│   ├── model/
│   └── metadata.json
└── production.wandb.json
```

Dla katalogu pakietu `production` aplikacja odczytuje potwierdzenie
`production.wandb.json` z jego katalogu nadrzędnego.

Publikacja i pobranie pakietu zapisują w potwierdzeniu następujące pola.

- `artifact_ref` — pełny identyfikator konkretnej wersji
- `package_sha256` — suma SHA-256 względnych ścieżek i zawartości wszystkich plików pakietu
- `git_sha` — SHA kodu treningowego
- `data_fingerprint` — fingerprint danych

Przyjmowany identyfikator wersji ma postać:

```text
entity/project/artifact:vN
```

Potwierdzenie pobrania zawiera też `requested_ref`. Jeśli podano konkretną wersję,
np. `v0`, pobieranie i API odrzucą wynik z inną wersją w `artifact_ref`. Dla aliasów
takich jak `production` i `latest` API sprawdza zgodność nazwy artefaktu oraz
podanego projektu i zespołu. Numer wersji odczytuje z `artifact_ref` bez łączenia
z W&B. Potwierdzenie publikacji nie wymaga `requested_ref`.

Przed wczytaniem modelu API porównuje sumę plików pakietu z `package_sha256`.
Zmiana choćby progu w `metadata.json` lub podmiana pliku modelu przerywa start,
nawet jeśli oba modele wytrenowano na tych samych danych i kodzie.
Po wczytaniu API porównuje też `git_sha` i `data_fingerprint` z metadanymi.

Tylko dla konkretnego artefaktu `bank-marketing-model:v0` z
[raportu S3](../../../docs/notes/results/sprint-3-production.json) API zna sumę
z raportu i sprawdza ją również przy starszym potwierdzeniu bez `package_sha256`.
Inne wersje wymagają potwierdzenia z sumą. Pakiet i potwierdzenie muszą pochodzić
z zaufanego źródła, bo sama suma nie chroni przed celową podmianą obu naraz.

## Konfiguracja

Ustawienia opisuje `ApiSettings` w `settings.py`, z użyciem pydantic-settings.
Są wczytywane raz przy uruchomieniu aplikacji i przechowywane w jej stanie.
Import modułu `app.py` nie wymaga jeszcze skonfigurowanego pakietu modelu.

Kolejność pierwszeństwa:

1. Jawne argumenty konstruktora ustawień lub fabryki aplikacji.
2. Zmienne środowiskowe procesu.
3. Wartości z `.env` w bieżącym katalogu roboczym.
4. Wartości domyślne.

| Zmienna | Znaczenie i walidacja |
| --- | --- |
| `MODEL_PACKAGE_PATH` | Wymagana, niepusta ścieżka lokalnego pakietu modelu |
| `PERSISTENCE_MODE` | `disabled` albo `sql`; domyślnie `disabled` |
| `DATABASE_URL` | Adres bazy wymagany dla konfiguracji `sql`; opcjonalny dla `disabled` |
| `API_KEY` | Wymagany przenośny token ASCII w obu trybach persistence; bez spacji i cudzysłowów |
| `PORT` | Liczba całkowita od 1 do 65535; domyślnie 8000 |

Pusty `DATABASE_URL=` oznacza brak wartości. Pusty `API_KEY` przerywa start.
Wartości składające się wyłącznie z białych znaków są odrzucane.
Adres bazy jest w ApiSettings sprawdzany pod kątem obecności i niepustości;
obsługa konkretnego połączenia należy do implementacji SQL.

`DATABASE_URL` i `API_KEY` są przechowywane jako `SecretStr`, maskowane w repr
oraz serializacji JSON. Warstwa persistence odczytuje adres jawnie przez `get_secret_value()`. Nie wypisujemy rzeczywistych sekretów.

Plik `.env` może zawierać także ustawienia innych części projektu; nierozpoznane
wpisy są ignorowane przez ApiSettings. Poprawność nazw zmiennych trzeba zachować.
Ścieżki względne dotyczą katalogu roboczego, nie lokalizacji pliku `.env`.
Uruchamiaj usługę z katalogu repozytorium. Nie szukamy `.env` w katalogach nadrzędnych.

Domyślny tryb `disabled` nie otwiera bazy. W trybie `sql` ustaw w `.env`:

```dotenv
PERSISTENCE_MODE=sql
DATABASE_URL=sqlite:///data/predictions.sqlite
```

Katalog nadrzędny musi istnieć. SQLite tworzy plik i tabelę podczas startu.
Błędna konfiguracja bazy przerywa start aplikacji.

`model_version` nadal pochodzi z potwierdzenia artefaktu obok pakietu;
nie konfigurujemy niezależnej, ręcznie wpisanej wersji.

## Uruchomienie

Szablon znajduje się w `.env.example`, a rzeczywisty `.env`
powinien znajdować się w katalogu repozytorium.

W katalogu repozytorium uruchom:

```bash
python scripts/setup_api_env.py
```

Skrypt tworzy `.env` z szablonu, jeśli go brakuje, i generuje losowy `API_KEY`,
jeżeli pole jest puste lub nieobecne. Zachowuje pozostałe ustawienia i istniejący
klucz. Ujednolica zapis istniejącego przenośnego klucza do `API_KEY=wartość` bez cudzysłowów. Klucz może zawierać litery i cyfry ASCII oraz znaki `._~+/-` i końcowe `=`. Zmienne środowiskowe mają pierwszeństwo przy uruchomieniu lokalnym; kontener z `--env-file` korzysta z wartości w pliku. Aby zmienić lokalny klucz,
wyczyść jego wartość w `.env`, uruchom skrypt ponownie i zrestartuj usługę.

W `.env` ustaw rzeczywisty katalog wcześniej pobranego pakietu i wybrany port.
Obok pakietu musi pozostać pasujące potwierdzenie `.wandb.json`.
Nie wpisuj prawdziwych sekretów do `.env.example`; lokalny `.env` jest ignorowany przez Git.

Uruchom serwer:

```powershell
python -m asi_project.api
```

Ten sposób uruchomienia pobiera `PORT` z ApiSettings, w tym z `.env`.
Serwer nasłuchuje na `0.0.0.0`; lokalnie korzystaj z `127.0.0.1`.

W drugim terminalu, dla portu 8000:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/healthz
```

Jeśli zmieniłeś `PORT`, użyj tego samego portu w adresie żądania.
Wcześniej ustawione zmienne środowiskowe mają pierwszeństwo przed zmianą `.env`;
np. `Remove-Item Env:PORT -ErrorAction SilentlyContinue` usuwa lokalne nadpisanie portu.

Alternatywnie można użyć `python -m uvicorn asi_project.api.app:app`, ale port
podany przez CLI Uvicorn nie jest automatycznie pobierany z naszego `.env`.
Dla jednego wspólnego źródła konfiguracji preferowane jest `python -m asi_project.api`.

Model jest wczytywany raz na start aplikacji w procesie. Kilka workerów oznacza
osobny model w każdym procesie. Zmiany `.env` wymagają ponownego uruchomienia;
ustawienia nie są odczytywane ponownie przy każdym żądaniu.

## GET /healthz

Endpoint jest dostępny bez tokenu.

Po poprawnym starcie zwraca HTTP 200:

```json
{
  "status": "ok",
  "model_version": "<artifact_ref konkretnej wersji>",
  "persistence": "disabled"
}
```

`model_version` pochodzi z potwierdzenia odczytanego przy starcie,
a nie z ręcznie wpisanej etykiety.

Healthcheck:

- potwierdza uruchomienie aplikacji z wczytanym modelem;
- nie wykonuje predykcji ani treningu;
- nie odczytuje ponownie modelu przy każdym żądaniu;
- nie sprawdza zapisu do bazy.

Zmiana plików pakietu lub potwierdzenia nie przeładowuje działającego modelu.
Uruchomienie innej wersji wymaga ponownego startu aplikacji.

## POST /predict

Endpoint przewiduje jeden rekord przez wspólną funkcję predykcji S3.

### Wejście

Endpoint przyjmuje jeden rekord jako obiekt JSON, bez listy rekordów
i bez opakowania `data`.

Przykładowe żądanie:

```json
{
  "age": 35,
  "balance": 1200,
  "day": 12,
  "campaign": 1,
  "pdays": -1,
  "previous": 0,
  "job": "technician",
  "marital": "married",
  "education": "secondary",
  "default": "no",
  "housing": "yes",
  "loan": "no",
  "contact": "cellular",
  "month": "may",
  "poutcome": "unknown"
}
```

Przykład przedstawia format danych, nie konkretny rekord ze zbioru.

Wszystkie pola są wymagane. W każdym dopuszczalne jest `null`;
pozostałe ograniczenia dotyczą wartości innych niż `null`.

| Pole | Typ | Dopuszczalne wartości |
| --- | --- | --- |
| `age` | liczba całkowita | Od 1 do `9223372036854775807` |
| `balance` | liczba | Skończona; dopuszczalne wartości ujemne |
| `day` | liczba całkowita | Od 1 do 31 |
| `campaign` | liczba całkowita | Od 1 do `9223372036854775807` |
| `pdays` | liczba całkowita | od `-1` do `9223372036854775807` (zakres normalizacji `Int64`) |
| `previous` | liczba całkowita | Od 0 do `9223372036854775807` |
| `job` | tekst | `admin.`, `blue-collar`, `entrepreneur`, `housemaid`, `management`, `retired`, `self-employed`, `services`, `student`, `technician`, `unemployed`, `unknown` |
| `marital` | tekst | `divorced`, `married`, `single` |
| `education` | tekst | `primary`, `secondary`, `tertiary`, `unknown` |
| `default` | tekst | `yes`, `no` |
| `housing` | tekst | `yes`, `no` |
| `loan` | tekst | `yes`, `no` |
| `contact` | tekst | `cellular`, `telephone`, `unknown` |
| `month` | tekst | `jan`, `feb`, `mar`, `apr`, `may`, `jun`, `jul`, `aug`, `sep`, `oct`, `nov`, `dec` |
| `poutcome` | tekst | `failure`, `other`, `success`, `unknown` |

Kategorie odpowiadają definicji `bank-full.csv`, a nie wyłącznie wartościom
obecnym podczas konkretnego treningu.

### Walidacja i normalizacja

Schemat `PredictionRequest`:

- wymaga obecności wszystkich pól;
- dopuszcza jawne `null`;
- odrzuca tekst zamiast liczby i wartości logiczne zamiast liczb;
- odrzuca ułamki w polach całkowitych;
- odrzuca dodatkowe pola, w tym target `y` i wykluczone `duration`;
- sprawdza kategorie na kopii danych po wspólnym `normalize_input`;
- zachowuje zwalidowane wejście przed normalizacją.

Wspólna normalizacja:

- przycina spacje w tekstach;
- zamienia pusty tekst i same spacje na brak;
- zamienia `pdays=-1` na brak;
- nie zmienia wielkości liter i nie poprawia literówek.

Przykładowo `" technician "` jest dopuszczalne,
ale `"Technician"` i `"tehcnician"` są odrzucane.
`"unknown"` jest dopuszczalne wyłącznie w odpowiednich polach.

Kontrakt dopuszcza rekord z samymi brakami. Możliwość obliczenia takiej
predykcji nie oznacza, że jej jakość będzie wystarczająca.

Niepoprawny JSON lub dane niespełniające schematu powodują 422 bez wywołania modelu.
Body, którego nie można zdekodować (np. niepoprawne UTF-8), może zwrócić 400. Bezpośrednie użycie
schematu poza HTTP zgłasza `ValidationError` Pydantic.

### Predykcja i odpowiedź

Endpoint korzysta z `predict_model_package`.
Nie implementujemy ponownie normalizacji, imputacji, skalowania ani kodowania.

Nie stosujemy filtrowania treningowego i nie wykonujemy `fit`.
Próg klasyfikacji pochodzi z `decision_threshold` w metadanych modelu.

Przykładowa odpowiedź HTTP 200:

```json
{
  "prediction": "yes",
  "probability_positive": 0.18,
  "model_version": "<artifact_ref konkretnej wersji>"
}
```

Wartości w przykładzie są ilustracyjne, nie stanowią wyniku
dla przedstawionego wcześniej żądania.

- `prediction` — `yes` albo `no`.
- `probability_positive` — skończona liczba z `[0, 1]`, dotycząca klasy `yes`.
- `model_version` — konkretna wersja wczytanego pakietu.

Nie zaokrąglamy prawdopodobieństwa przed zastosowaniem progu.

### Przykład wywołania i błędy

Zapisz pokazany wyżej obiekt JSON w lokalnym pliku `request.json`, a następnie
wykonaj dla portu 8000, po ustawieniu lokalnego `$env:API_KEY` na wartość z `.env`.
Możesz też użyć `/docs` i przycisku **Authorize**:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
    -Headers @{ "X-API-Key" = $env:API_KEY } `
    -ContentType "application/json" -InFile request.json
```

Poprawna predykcja zwraca 200, błędne wejście 422 (lub 400 przy błędzie dekodowania) bez wywołania modelu.
Błąd backendu lub niepoprawny wynik modelu zwraca 500 ze stałym JSON-em:

```json
{"detail": "Prediction failed."}
```

Nie zwracamy szczegółów technicznych backendu. Poprawny wynik jest przekazywany
do repository; domyślne `disabled` nie wykonuje zapisu.

## Repository i tryby persistence

Endpoint przekazuje poprawną predykcję do repository przez:

```python
repository.save_prediction(record)
```

`PredictionRecord` jest osobną klasą danych. Zawiera:

- `input_payload` — zwalidowane wejście przed normalizacją;
- `prediction` — etykietę z poprawnej odpowiedzi modelu;
- `probability_positive` — prawdopodobieństwo klasy pozytywnej;
- `model_version` — konkretną wersję wczytanego modelu;
- `request_id` — identyfikator UUID przekazywany przez endpoint, opcjonalny dla bezpośrednich wywołań repository.

Nie zapisujemy zamiast wejścia cech po imputacji, skalowaniu czy kodowaniu.
Jawne `null`, `pdays=-1` i spacje w zwalidowanym tekście pozostają w payloadzie.
Rekord powstaje po sprawdzeniu poprawności wyniku modelu.

`PredictionRepository` definiuje metodę `save_prediction` bez wartości zwrotnej.
`DisabledPredictionRepository` implementuje ją bez zapisu, połączenia z bazą,
plików i przechowywania rekordów w pamięci. Implementacja SQL używa przekazanego
`request_id` jako `id` i zapisuje czas UTC. Dla bezpośredniego wywołania repository
bez `request_id` generuje nowy UUID.

Fabryka `create_repository` wybiera implementację podczas startu aplikacji.
Obiekt jest przechowywany w `application.state.repository` i współdzielony
przez żądania tej aplikacji. Inna aplikacja ma osobne domyślne repository.

W testach można wstrzyknąć własną implementację:

```python
application = create_app(settings=settings, repository=test_repository)
```

Podstawienie działa w obu trybach. Za zamknięcie wstrzykniętego repository
odpowiada wywołujący. Domyślne repository SQL jest tworzone po sprawdzeniu
pakietu modelu i zamykane przy końcu lifespan.

### Kolejność i błędy zapisu

```text
walidacja wejścia
→ predykcja
→ walidacja wyniku
→ utworzenie PredictionRecord
→ save_prediction
→ HTTP 200
```

Błędne wejście (400/422), błąd predykcji i niepoprawny wynik modelu (500)
nie wywołują zapisu. `/healthz` również nie zapisuje rekordu.

Zgłoszony przez repository `PersistenceError` powoduje HTTP 503:

```json
{"detail": "Prediction persistence failed."}
```

API nie zwraca wtedy sukcesu, nie ponawia automatycznie operacji i nie przełącza
się na `disabled`. Niezgłoszone jako `PersistenceError` błędy programistyczne
pozostają błędami serwera 500, zamiast udawać poprawny zapis.

## Transakcje i dalsze kroki

Repository SQL korzysta z osobnej sesji dla każdego zapisu. SQLite ma jednego
writera, więc pula połączeń kolejkuje zapisy w obrębie jednej instancji API.
Blokada przez zewnętrzny proces może nadal spowodować HTTP 503. HTTP 200 oznacza
zatwierdzoną transakcję w trybie `sql`. Nieudana transakcja jest wycofywana,
a błąd zapisu zgłaszany jako `PersistenceError`. Endpoint nie zarządza SQL.
Testy sprawdzają rzeczywisty zapis i odzyskanie działania po awarii SQLite.

Autoryzacja korzysta z nagłówka:

```text
X-API-Key: <wartość API_KEY>
```

Brak lub zły token powoduje 401 przed odczytem body, bez predykcji i zapisu.
`/healthz` pozostaje otwarte. Oba tryby wymagają klucza do predykcji.
W Compose i Cloud Run przekazujemy ten sam `API_KEY` przez środowisko.

## Logi predykcji

Każda wykonana próba predykcji emituje jedną linię JSON na stdout.
Przykład udanej predykcji:

```json
{"timestamp":"2026-12-19T15:00:00Z","severity":"INFO","event":"prediction","request_id":"a9b70a58-f8af-41ea-87ae-b0b37b7cf572","model_version":"team/project/model:v0","persistence":"sql","status":"success","http_status":200,"duration_ms":12.4,"prediction":"yes","probability_positive":0.18}
```

Sukces pojawia się po zakończeniu zapisu (commit w trybie `sql`). Błąd modelu
(500) ma status `prediction_failed`, a błąd zapisu (503 lub nieoczekiwany 500)
`persistence_failed`. Błędy mają severity `ERROR`. Żądania odrzucone przed
predykcją (400, 401, 422) i healthcheck nie tworzą zdarzenia predykcji.
Czas obejmuje predykcję i zapis; w trybie SQL `request_id` odpowiada `predictions.id`
po zatwierdzeniu transakcji.
Log nie zawiera payloadu, nagłówków, sekretów ani treści wyjątków.
Uvicorn może dodatkowo emitować własne access logi.

Uruchom API i wykonaj predykcję przez `/docs` po autoryzacji. Linia JSON
pojawi się w terminalu, a później w logach kontenera lub Cloud Logging.

## Testy

W katalogu repozytorium:

```powershell
pytest -q tests/api
```

Testy schematów obejmują wymagane pola, typy, zakresy, kategorie,
braki, wspólną normalizację i format odpowiedzi.

Testy healthchecka obejmują:

- dostęp bez tokenu;
- poprawny status, wersję i tryb persistence;
- wczytanie modelu raz przy starcie;
- brak predykcji i treningu podczas healthchecka;
- odrzucenie brakującego lub błędnego potwierdzenia;
- odrzucenie aliasu zamiast konkretnej wersji;
- niezgodne SHA i fingerprint danych;
- podmianę potwierdzeń między pakietami z różnymi progami oraz zmianę bajtu modelu;
- błędy konfiguracji i wczytania modelu;
- niezależny stan osobnych aplikacji;
- wczytanie rzeczywiście zapisanego małego modelu sklearn.

Testy predykcji obejmują odpowiedź HTTP, wersję, zapisany próg, wspólną
normalizację, wybór cech, 422 bez predykcji, awarie backendu i zgodność wyniku
HTTP z rzeczywiście zapisanym pakietem sklearn.

Testy konfiguracji obejmują źródła i priorytety ustawień, odczyt `.env`, ścieżki,
port, warunkowe wymaganie `DATABASE_URL`, maskowanie sekretów, brak ponownego
odczytu konfiguracji oraz przekazanie portu do Uvicorn. Fixture w
`tests/api/conftest.py` izoluje testy od lokalnego `.env` i zmiennych użytkownika.

Testy repository obejmują brak plików i połączeń SQLite w disabled, wstrzyknięcie
repository, przekazanie rekordu i jego oryginalnego payloadu, kolejność operacji,
brak zapisu po błędach oraz obsługę PersistenceError bez ponowienia i fallbacku.
Testy HTTP z bazą SQLite sprawdzają kompletność zapisu, awarię transakcji,
kolejny poprawny zapis i zamknięcie repository.

CI sprawdza również instalację i współpracę bibliotek HTTP oraz SQLite w testach pre-flight.
Testy nie wymagają W&B online, treningu AutoGluona ani produkcyjnego artefaktu.
Odbiór rzeczywistego modelu w kontenerze na Podman opisano w
[raporcie S4-3](../../../docs/notes/results/sprint-4-container.md).
Wspólny smoke API i wyniki odbioru Docker Engine opisuje
[raport S4-4](../../../docs/notes/results/sprint-4-smoke.md).

## Kolejne sprinty

S5 rozszerza persistence o PostgreSQL i uruchomienie przez Docker Compose.
S6 obejmuje między innymi dostarczenie `API_KEY` z Secret Managera
oraz jawny tryb `disabled` w Cloud Run bez zewnętrznej bazy.
