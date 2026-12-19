# Sprint 4 — API, persistence i pierwszy kontener

> Treść generowana z `docs/sprints/SPRINT_4.md` przez `python scripts/build_issues.py`. Zmiany wprowadzaj w pliku sprintu.

**Daty:** 26.11.2026 – 17.12.2026

## Cel

Zespół udostępnia model przez FastAPI, dodaje walidację, persistence i prosty token dostępu,
a następnie uruchamia usługę w kontenerze.

## Definition of Done

- [ ] `/healthz` działa i zwraca status, wersję modelu i tryb persistence.
- [ ] `/predict` ma schemat Pydantic zgodny z kontraktem modelu.
- [ ] `/predict` zwraca etykietę, prawdopodobieństwo klasy pozytywnej i wersję modelu.
- [ ] Model jest ładowany raz przy starcie aplikacji.
- [ ] API wykonuje input normalization przed modelem.
- [ ] Model preprocessing pozostaje wewnątrz zapisanego modelu.
- [ ] Konfiguracja działa przez `pydantic-settings`.
- [ ] `.env.example` znajduje się w repozytorium i nie zawiera sekretów.
- [ ] `/predict` wymaga poprawnego `API_KEY`.
- [ ] Brak lub zły token zwraca 401.
- [ ] `/healthz` nie wymaga tokenu.
- [ ] Repository obsługuje tryby `sql` i `disabled`.
- [ ] SQLite działa przez SQLAlchemy.
- [ ] Predykcje są zapisywane w trybie `sql`.
- [ ] Każda predykcja generuje log JSON.
- [ ] Testy API przechodzą.
- [ ] Dockerfile API działa lokalnie.
- [ ] Port usługi jest pobierany z `$PORT`.
- [ ] SQLite jest podłączone przez wolumen.
- [ ] Kontener został sprawdzony z limitem pamięci.
- [ ] Wspólny smoke test API przechodzi.
- [ ] Szkic ADR-3 jest zmergowany.
- [ ] W repozytorium nie ma sekretów.
- [ ] CI na `main` jest zielone.
- [ ] Każda osoba w zespole ma własny obszar pracy i zrobiła merytoryczne review pracy innej osoby.

## Podział pracy (uzupełnia zespół na początku sprintu)

| Element sprintu | Owner | Recenzent |
| --- | --- | --- |
| S4-1 — API, kontrakt predykcji i obsługa pakietu modelu | Anton (`sanderJa`, s30253) | Arrow (`arrow501`, s29379) |
| S4-2 — SQLite, repository, autoryzacja i logowanie JSON | Arrow (`arrow501`, s29379) | Anton (`sanderJa`, s30253) |
| S4-3 — Kontener API, wolumen SQLite, pamięć i szkic ADR-3 | Arrow (`arrow501`, s29379) | Anton (`sanderJa`, s30253) |
| S4-4 — Wspólny smoke test API, CI, odbiór i przekazanie do Sprintu 5 | Anton (`sanderJa`, s30253) | Arrow (`arrow501`, s29379) |

Integrator sprintu: Anton (`sanderJa`, s30253). Kolejność scalania PR-ów:
S4-1 → S4-2 → S4-3 → S4-4, czyli Anton → Arrow → Arrow → Anton.
Aktualizacja referencyjna S4 jest osobnym fundamentem, scalanym przed implementacją.

S4-1 obejmuje podstawowe ustawienia i działające API z repository `disabled`;
kontrolę tokenu, logi JSON i SQL dodaje Arrow w S4-2. Kontrakt ustalony w S4-1
obejmuje request/response, konfigurację, `X-API-Key`, dane zapisu i błędy repository.
Pierwszy PR nie oznacza jeszcze pełnego odbioru zabezpieczonej usługi.

Każdy autor przygotowuje testy i dokumentację swojego zakresu. Druga osoba wykonuje
merytoryczne review. Anton odpowiada za niezależny odbiór końcowy, a właściciele
komponentów poprawiają wykryte usterki. Pre-flight GCP i Docker Compose sprawdzają obie osoby.
Podział celuje w porównywalny nakład; po pierwszych dwóch PR-ach zespół ocenia rzeczywistą pracę.

Lokalne opisy zadań do publikacji:

- S4-1: `github_issues/tasks/s4-1-api-inference.md`
- S4-2: `github_issues/tasks/s4-2-persistence-security.md`
- S4-3: `github_issues/tasks/s4-3-docker-runtime.md`
- S4-4: `github_issues/tasks/s4-4-integration-smoke.md`

## Pełny opis

Plik `docs/sprints/SPRINT_4.md` w repozytorium.
