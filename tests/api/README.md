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
```

Rzeczywiste uruchomienie kontenera z modelem `v0` opisują
[instrukcja](../../docker/README.md) i [raport S4-3](../../docs/notes/results/sprint-4-container.md).
Wspólny smoke test HTTP i niezależny odbiór Docker Engine pozostają w S4-4.
