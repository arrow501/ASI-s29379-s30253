# Testy API — Sprint 4

Testy działają lokalnie i w CI z `requirements/preflight-s4.txt`. Używają
`fastapi.testclient.TestClient`, lekkich podstawień modelu, rzeczywiście zapisanego
małego pakietu sklearn i tymczasowych baz SQLite. Nie wymagają konta W&B ani pełnych danych.

- `/healthz`, `/predict`, kody 200/400/401/422/500/503, schemat odpowiedzi i OpenAPI;
- autoryzacja przed odczytem body, konfiguracja i setup klucza;
- integralność pakietu, model wczytywany raz i zgodność z predykcją bezpośrednią;
- zapis, rollback, równoległe transakcje, tryb `disabled` i korelacja logów z bazą.

```text
python -m pytest -q tests/api
python -m pytest -q tests/test_smoke_api.py
```

Rzeczywiste uruchomienie kontenera z modelem `v0` opisują
[instrukcja](../../docker/README.md) i [raport S4-3](../../docs/notes/results/sprint-4-container.md).
Testy wspólnego smoke sprawdzają kontrakt HTTP, niezgodną wersję lub tryb,
niepoprawny zapis i rzeczywisty zapis do tymczasowej SQLite. Nie wymagają Dockera.
Przebieg na prawdziwym kontenerze wykonuje się według [instrukcji odbioru](../../docker/README.md#odbiór).
Wyniki integracji zapisujemy w [raporcie S4-4](../../docs/notes/results/sprint-4-smoke.md).
