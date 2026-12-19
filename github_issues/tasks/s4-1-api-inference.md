# S4-1 — API, kontrakt predykcji i obsługa pakietu modelu

Owner: Anton (`sanderJa`, s30253) · Review: Arrow (`arrow501`, s29379)
Zależność: scalona aktualizacja referencyjna S4 oraz pakiet modelu ze Sprintu 3.
Kolejność: pierwszy z czterech PR-ów implementacyjnych S4.

## Cel i zakres

Udostępnić działające API FastAPI w `src/asi_project/api/`, początkowo w trybie
persistence `disabled`. Przygotować kontrakty potrzebne do rozszerzenia w S4-2.

- Uzgodnić i zapisać w README API pojedynczy rekord wejściowy, odpowiedź, nazwy
  ustawień, metodę repository, zachowanie przy błędzie zapisu i nagłówek `X-API-Key`.
- Zdefiniować schematy Pydantic zgodne z cechami pakietu. Nie przyjmować targetu
  ani `duration`; określić typy, wymagane pola, dopuszczalne braki i zakresy,
  z zachowaniem normalizacji `pdays=-1` z S1.
- Dodać `GET /healthz`: status, konkretna wersja modelu i tryb persistence.
- Dodać `POST /predict`: `prediction`, `probability_positive`, `model_version`.
  Wersję jednoznacznie powiązać z pakietem i potwierdzeniem publikacji S3.
- Ładować model raz podczas startu przez `load_model_package`. Przewidywać przez
  `predict_model_package`, zachowując normalizację, preprocessing i zapisany próg.
- Przygotować ustawienia przez `pydantic-settings` i `.env.example`: lokalizacja
  i wersja pakietu, persistence, `DATABASE_URL`, `API_KEY`, `PORT`.
- Zdefiniować minimalny interfejs repository i dostarczyć implementację `disabled`.
  Przygotować podłączenie SQL w S4-2; do tego czasu wybór `sql` ma zgłaszać jawny
  błąd konfiguracji zamiast po cichu pomijać zapis.
- Umożliwić podstawienie lekkiego modelu, ustawień i repository w testach.
  Opisać, że kontrola tokenu oraz logowanie JSON zostaną dodane w S4-2.

## Kryteria odbioru

- [ ] API uruchamia się lokalnie w `disabled`; `/healthz` jest otwarte.
- [ ] Poprawny request zwraca etykietę, skończone prawdopodobieństwo w `[0, 1]`
  oraz wersję odpowiadającą użytemu pakietowi.
- [ ] Brakujące lub błędne pola oraz cechy wykluczone dają 422 zgodnie z kontraktem.
- [ ] Model jest ładowany raz; kolejne requesty nie uruchamiają loadera ani `fit`.
- [ ] Testy potwierdzają wybór cech, zastosowanie progu i brak filtrowania rekordów.
- [ ] `disabled` nie tworzy połączenia ani pliku bazy; endpoint nie zawiera SQL.
- [ ] Ustawienia działają przez env, a `.env.example` nie zawiera prawdziwych sekretów.
- [ ] Testy w `tests/api/` działają bez W&B online i produkcyjnego artefaktu.
- [ ] README opisuje uruchomienie, request/response i przekazanie do S4-2.
- [ ] Testy oraz pre-commit przechodzą; Arrow wykonał merytoryczne review.

## Zależności i przekazanie

Przed scaleniem uzgodnić z Arrow kontrakt repository, danych zapisywanej predykcji,
ustawień i błędów. Przekazać gotową aplikację oraz testowe zależności do S4-2.
Autoryzacja i logi są świadomie zakresem następnego PR-a; pełny odbiór usługi wymaga S4-2–4.
