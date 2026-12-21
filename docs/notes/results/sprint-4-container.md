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
