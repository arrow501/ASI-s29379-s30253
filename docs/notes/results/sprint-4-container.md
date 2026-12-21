# S4-3 — odbiór komponentu kontenerowego

- Data: 2026-12-21, Fedora, rootless Podman 5.8.11, cgroups v2, amd64.
- Kod obrazu: `2a4bb7af777ea3e0c8f70bce2a2d51a70543af6a`.
- Obraz: `localhost/asi-api:s4`, ID `40bbba889376d08111b7ad3edc88ffbc47937621cf6c29cb2c8aaf17125b99df`, rozmiar 531737274 B.
- Python 3.11.18, UID 10001, pip check OK. Brak W&B, Kedro, AutoGluon, Marimo i httpx. Kontrola obrazu nie wykazała `.env`, bazy SQLite ani zmiennych z kluczami API/W&B. Start z błędną ścieżką modelu zakończył się kodem 3.
- Pakiet `bank-marketing-model:v0` (6406 B), SHA-256 `089a28947016594322108d190ee52ae11d94482a500b8628a7aa663db948f1d5`.
- Limit pamięci: 536870912 B (512 MiB), port 8091 mapowany na 18087.

| Tryb | Po starcie | Po predykcji | Rekordy SQL |
| --- | ---: | ---: | ---: |
| disabled | 121 MB | 121 MB | 0 |
| sql | 136,8 MB | 137,8 MB | 1 |
| sql po odtworzeniu kontenera | 136,9 MB | 138,1 MB | 2 |

Pomiary `podman stats --no-stream`, jednostki dziesiętne zgodne z wyjściem narzędzia. Brak OOM i restartów. To próbki użycia pamięci; nie wyznaczają minimalnego limitu.

Oba tryby zwróciły 200 oraz prawidłowy ref. Wyniki porównano z predykcją bezpośrednio na hoście: `no`, 0,03388418255047166 oraz po odtworzeniu kontenera `no`, 0,04131038990208636. Brak i zły klucz zwracały 401, błędny payload 422, bez dodatkowych rekordów. Odczyt SQLite potwierdził wartości oraz zgodność `id` z logiem `request_id`. Nowy wolumen działał z UID 10001; poprzedni rekord zachował się po usunięciu kontenera.

Własna weryfikacja komponentu na Podman zakończyła się sukcesem. Odbiór na rzeczywistym Docker Engine i wspólny smoke test pozostają do wykonania przez integratora w #34. Compose na hoście Arrow nie jest jeszcze dostępny (#36).

## Ponowny odbiór po review

Czysty checkout ze spacją w ścieżce, ponowne pobranie `v0`, setup `.env` oraz build obrazu po korekcie kontekstu i kluczy (`8248b8a`, obraz `84c060d6e6e11271634d78ea33effe51835430c75ce582a764892c9e184f89c5`).

| Sprawdzenie | Wynik |
| --- | --- |
| 96 równoległych predykcji, 12 wątków | 96 × 200, zgodność z predykcją lokalną, 96 unikalnych ID w bazie i logach |
| 37 błędnych żądań (401/422, w tym podwójny nagłówek) | Brak dodatkowych rekordów i logów predykcji |
| Wymuszony błąd zapisu | 503, brak rekordu, kolejny zapis OK |
| Usunięcie kontenera i ponowny zapis | 98 zachowanych rekordów |
| Pamięć po obciążeniu / po odtworzeniu | 140,4 MB / 138,5 MB, limit 512 MiB |
| Ponowny test disabled / sql | 120,9 MB / 137,7 MB po predykcji, poprawna trwałość |
| Błędna suma pakietu (zmiana jednego bajtu) | Build odrzucony |
| Kontekst builda z syntetycznymi plikami | Po korekcie wykluczono surowe dane, dodatkowe modele, klucze i pliki konfiguracji |
| Klucz w cudzysłowie w `.env` | Setup zachował wartość, usunął cudzysłowy; HTTP 200 na kontenerze |
| Klucz powłoki różny od `.env` | `--env-file` używa klucza z pliku; jawne `-e API_KEY` nadpisuje go |
| Pusty, biały, cytowany lub zawierający spację klucz runtime | Start odrzucony bez ujawnienia wartości |

Pomiary dotyczą obrazu z poprawką. Test Docker Engine pozostaje częścią niezależnego odbioru.

## Odbiór połączenia HTTP i sieci kontenerowej

Obraz po korekcie OpenAPI (`af2ac48`, ID `e0987b0ca792328dc3bb7be29423ad1cf51589998340d4ccfabd2ca47048a8d5`), Podman 5.8.11. Port wewnętrzny 8093, port hosta 18091; osobny test domyślnego 8000 z dynamicznym mapowaniem hosta.

- `/healthz`, `/openapi.json` i `/docs` zwróciły 200. OpenAPI deklaruje `X-API-Key` i odpowiedzi 200/400/401/422/500/503.
- Trzy predykcje na jednym połączeniu HTTP/1.1 oraz predykcja z body chunked zwróciły 200.
- Drugi kontener na wspólnej sieci wywołał `http://api:8093/healthz` i `/predict` przez DNS sieci kontenerowej. Kontrola `/healthz` wewnątrz samego kontenera przez standardową bibliotekę Pythona również działała.
- Brak lub zły klucz (także przy uszkodzonym JSON), klucz w query stringu: 401. Niepoprawny JSON, NaN, Infinity, liczba całkowita poza zakresem, zły Content-Type, brak body i tablica zamiast obiektu: 422. Niepoprawne UTF-8: 400. Nieznana ścieżka: 404; niewłaściwa metoda: 405.
- Pięć poprawnych predykcji, pięć rekordów i pięć zdarzeń JSON; błędne żądania nie tworzyły zapisów. Klucz przekazywany w nagłówku nie pojawił się w logach.

Sprawdzenie wykonano na rzeczywistym połączeniu HTTP z kontenerem, nie przez TestClient. Odbiór Docker Engine nadal należy do integracji.

## Końcowy przebieg przed review

Czysty checkout `ba78fcf90defb9e091994f74aced9060896cea79`, ponowna instalacja pakietu projektu,
pobranie produkcyjnego `v0`, idempotentny setup klucza oraz `podman build --no-cache`.
Obraz `localhost/asi-api:s4-final` / `localhost/asi-api:s4`, ID
`7d821c8e75c1bb00e8882c27fb9f41c84816b8678f95a9b19263487f923f4b2c`.

- Pytest: 888 passed, 1 opcjonalny test pominięty; dodatkowo test pakietu AutoGluona uruchomiony jawnie i zaliczony (1 passed).
- Pre-commit, ścisły DoD S1, wersje środowiska, pip check, oba pipeline’y Kedro, smoke lokalnego pakietu i notebook baseline z walidacją metryk: OK.
- Rzeczywisty Uvicorn na hoście oraz kontener z `v0`: `sql` i `disabled`, właściwa predykcja, 401/422, zgodność rekordu i logu, brak zapisu w `disabled`.
- Powtórzono pełny test HTTP i DNS, 96 równoległych predykcji, 37 błędnych żądań, wymuszony 503, odzyskanie zapisu oraz 98 rekordów po odtworzeniu kontenera.
- Użycie pamięci po obciążeniu: 141,8 MB / 536,9 MB (limit 512 MiB), po odtworzeniu 138 MB. Brak OOM i nieplanowanych restartów.
- Obraz uruchomiony jako UID 10001, pip check OK, bez zbędnych zależności, `.env`, bazy SQLite i sekretów API/W&B w konfiguracji obrazu.

Weryfikacja komponentu na aktualnym kodzie zakończona. Odbiór Docker Engine, wspólny smoke i CI po scaleniu pozostają w S4-4.

## Przebieg z nowym modelem

W osobnym checkoutcie `3b24fa0` wytrenowano baseline na pełnych danych w protokole
holdout. Pakiet (6254 B) opublikowano w osobnej kolekcji testowej jako
`bank-marketing-s4-review-20261221-629053bd:v0` ([run W&B](https://wandb.ai/wnukdominika-polish-japanese-academy-of-information-tec/ASI-s29379-s30253/runs/rn27t4pq)).
Ponowne pobranie zachowało SHA-256 `999015c96e665f115d6cfdfe19db5528dbd0e730046f2c7f4dc6d27f9c46bf9e`;
smoke pięciu predykcji przeszedł. Kontener z zamontowanym pakietem zwrócił `no`,
0,030861414843766345, zgodnie z predykcją lokalną dla przykładu z instrukcji Docker.
Tryby `sql` i `disabled`, odrzucenie złego klucza i zachowanie dwóch rekordów po
odtworzeniu kontenera przeszły. Build z tym pakietem w miejscu produkcyjnego
został odrzucony przez kontrolę dokładnego refu.

Potwierdzenie pobrania ma uprawnienia `0600`. Przy montowaniu pakietu na rootless
Podman sprawdzono `--userns=keep-id:uid=10001,gid=10001`, dzięki czemu proces
kontenera zachował UID 10001 i odczytał plik bez zmiany jego uprawnień.
Produkcji i aliasu `production` nie modyfikowano.
