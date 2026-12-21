# ADR-3: Dostarczenie modelu, konfiguracja i stan usługi

- **Status:** przyjęty w zakresie S4 (21.12.2026)
- **Sprint:** S4, rozwijany w S5 i S6
- **Autor:** Arrow (`arrow501`, s29379)
- **Recenzent:** Anton (`sanderJa`, s30253)

## Kontekst

Model wybrany w [ADR-2](0002-wybor-modelu.md) jest dostępny jako wersjonowany
artefakt W&B. Chcemy uruchamiać tę samą wersję API lokalnie, w Compose i docelowo
w Cloud Run, z przewidywalnym wynikiem predykcji i prostym wdrożeniem.
Trzeba ustalić, kiedy dostarczamy model oraz gdzie przechowujemy konfigurację,
sekrety i dane powstające podczas działania usługi.

## Decyzja (S4)

Pakiet `bank-marketing-model:v0` pobieramy na hoście przed buildem i umieszczamy
w obrazie API wraz z potwierdzeniem pobrania. Build sprawdza dokładny ref, sumę
SHA-256 pakietu i możliwość wczytania modelu. Przy starcie API ponownie sprawdza
integralność i wczytuje model do pamięci. Usługa może działać bez połączenia z W&B
i bez poświadczeń do rejestru. Wersja zwracana przez API i zapisywana w bazie wynika
z potwierdzenia artefaktu.

| Pomiar | Wynik | Źródło |
| --- | ---: | --- |
| Rozmiar pakietu | 6406 B | [Publikacja S3](../notes/results/sprint-3-production.json) |
| Pamięć kontenera po obciążeniu | 141,8 MB | [Odbiór S4-3](../notes/results/sprint-4-container.md) |
| Sprawdzony limit pamięci | 512 MiB | Odbiór S4-3 |

Pakiet jest niewielki, więc koszt umieszczenia go w obrazie jest pomijalny w praktyce.
Obraz wiąże wersję kodu z wersją modelu, co upraszcza odtworzenie wdrożenia i powrót
do poprzedniej wersji. Wynik pomiaru pamięci obejmuje cały proces API z bibliotekami
i bazą SQLite podczas testu lokalnego.

Konfigurację usługi i klucz API przekazujemy przy uruchomieniu. W trybie `sql` baza
SQLite znajduje się na osobnym wolumenie, dzięki czemu wymiana kontenera zachowuje
historię predykcji. Tryb `disabled` pozwala uruchomić usługę bez zapisu.

## Alternatywy

- **Pakiet montowany z zewnątrz.** Przydatny przy eksperymentach i częstej wymianie
  modelu. Wymaga osobnego dostarczenia pakietu i potwierdzenia oraz zapewnienia
  ich odczytu przez użytkownika kontenera. Zachowujemy tę możliwość przez
  `MODEL_PACKAGE_PATH` do lokalnych testów.
- **Pobieranie przy starcie usługi.** Ułatwia zmianę modelu bez przebudowy obrazu,
  ale uzależnia start od dostępności W&B, sieci i poświadczeń. Przy obecnym rozmiarze
  pakietu dodatkowa złożoność wdrożenia jest trudna do uzasadnienia.

## Konsekwencje i dalsze decyzje

Wydanie nowego modelu wymaga aktualizacji przypiętego refu w Dockerfile, pobrania
pakietu, ponownego builda i oznaczenia obrazu. Jeżeli wymiana modeli stanie się
częsta, warto przenieść ref do jawnego argumentu builda, zachowując kontrolę jego
zgodności z potwierdzeniem. Pełny przebieg z nowym modelem potwierdził możliwość
podmiany pakietu w runtime oraz odrzucenie innego refu podczas builda.

W S5 ustalimy sposób dostarczania konfiguracji poszczególnym usługom Compose,
przechowywania stanu w Postgresie oraz inicjalizacji i migracji schematu. W S6
uzupełnimy decyzję o zarządzanie sekretami, trwałością danych i wdrożeniem w Cloud Run.
Szczegóły uruchomienia lokalnego opisuje [instrukcja kontenera](../../docker/README.md).

## Historia

| Data | Zmiana |
| --- | --- |
| 2026-12-21 | Propozycja po odbiorze kontenera i teście wymiany modelu |
| 2026-12-21 | Akceptacja decyzji S4 po review Antona i weryfikacji na Docker Desktop. Dalsze decyzje pozostają w zakresie S5–S6. |
