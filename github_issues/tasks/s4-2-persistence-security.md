# S4-2 — SQLite, repository, autoryzacja i logowanie JSON

Owner: Arrow (`arrow501`, s29379) · Review: Anton (`sanderJa`, s30253)
Zależność: S4-1. Kolejność: drugi PR implementacyjny S4.

## Cel i zakres

Rozszerzyć API z S4-1 o zapis predykcji, kontrolę tokenu i logowanie. Zachować
uzgodniony kontrakt endpointów, ustawień oraz repository.

- Dodać implementację repository `sql` przez SQLAlchemy i SQLite. Zdefiniować
  tabelę w ORM, bez ręcznego SQL DDL. Korzystać z `DATABASE_URL` z konfiguracji.
- Zapisywać identyfikator, czas, uzgodniony payload wejściowy, etykietę,
  prawdopodobieństwo i wersję modelu. Jawnie obsłużyć transakcję i rollback.
- Podłączyć wybór `sql`/`disabled` do API. Endpoint ma przekazywać dane do repository
  i nie znać szczegółów SQL. Błąd zapisu w `sql` ma dawać uzgodniony błąd 5xx,
  bez raportowania pełnego sukcesu predykcji z pominięciem wymaganego zapisu.
- Dodać sprawdzanie `API_KEY` w nagłówku `X-API-Key` dla `/predict`. Brak lub zły
  token zwraca 401; `/healthz` pozostaje otwarte. Sekret pochodzi z ustawień S4-1.
- Generować jedną linię logu JSON dla wykonanej predykcji, z informacjami
  technicznymi, wersją modelu i wynikiem operacji. Nie logować kluczy ani haseł.
- Dodać własne testy repository oraz integracyjne testy API i konfiguracji.
  Uzupełnić instrukcje uruchomienia obu trybów i wymaganego tokenu.

## Kryteria odbioru

- [ ] W `sql` poprawny autoryzowany request zapisuje kompletny rekord w SQLite.
- [ ] Test sprawdza rzeczywistą zawartość rekordu w tymczasowej bazie, nie tylko
  wywołanie metody repository.
- [ ] `disabled` zachowuje poprawną predykcję bez zapisu i dostępu do bazy.
- [ ] Brak lub zły token daje 401 bez wywołania predykcji i zapisu; poprawny działa.
- [ ] `/healthz` nie wymaga tokenu; błędne wejście z poprawnym tokenem daje 422
  i nie zapisuje predykcji.
- [ ] Awaria zapisu powoduje uzgodniony błąd; transakcja nie pozostawia częściowego rekordu.
- [ ] Testy odczytują log jako JSON, sprawdzają jego pola i brak ujawnienia sekretów.
- [ ] API korzysta z istniejących ustawień; wymagania `DATABASE_URL` zależą od trybu,
  a brak poprawnej konfiguracji jest zgłaszany jasno.
- [ ] Testy działają bez prawdziwego modelu, konta W&B i zewnętrznej bazy.
- [ ] Dokumentacja, pytest i pre-commit są aktualne; Anton wykonał review.

## Zależności i przekazanie

PR bazuje na scalonym S4-1. Każdy autor pisze testy swojego zakresu; końcowy smoke
Antona nie zastępuje testów persistence i zabezpieczeń. Do S4-3 przekazać działające
API, zmienne env, lokalizację SQLite i przykłady requestów z tokenem. Interfejs repository
ma pozwalać na rozszerzenie o PostgreSQL w S5; implementacja PostgreSQL nie należy do S4.
