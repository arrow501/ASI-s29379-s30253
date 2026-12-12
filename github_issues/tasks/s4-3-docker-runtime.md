# S4-3 — Kontener API, wolumen SQLite, pamięć i szkic ADR-3

Owner: Arrow (`arrow501`, s29379) · Review: Anton (`sanderJa`, s30253)
Zależność: S4-2. Kolejność: trzeci PR implementacyjny S4.

## Cel i zakres

Uruchomić kompletną aplikację z prawdziwym pakietem modelu w kontenerze oraz
przygotować odtwarzalne polecenia do końcowego odbioru Antona.

- Dodać `docker/api.Dockerfile`, korzystając z pip i środowiska Python bez Condy.
  Wersje bibliotek runtime dobrać do pakietu i `metadata.json` z S3.
- Zapewnić uruchomienie FastAPI na `$PORT`, także przy wartości innej niż domyślna.
- Ustalić dostarczenie zatwierdzonego pakietu do kontenera: przed budową albo
  przez zamontowany katalog. Udokumentować konkretną wersję i ścieżkę modelu;
  nie umieszczać sekretów W&B lub API w obrazie.
- Uzupełnić `.dockerignore`, aby obraz nie zawierał sekretów, zbędnych danych,
  notebooków i artefaktów treningowych.
- Podłączyć plik SQLite w trybie `sql` przez wolumen poza warstwą zapisywalną
  kontenera. Ustawienia i `API_KEY` przekazywać w czasie uruchomienia.
- Wykonać rzeczywiste sprawdzenie `/healthz`, `/predict` i zapisu SQL w kontenerze.
- Uruchomić z limitem `--memory`; zapisać limit, obserwowane zużycie, środowisko,
  wersję modelu i wynik poprawnego żądania. Nie wywodzić RAM z rozmiaru pickle.
- Przygotować szkic ADR-3 zgodny z szablonem w `docs/adr/`: jak model trafia
  do usługi i obrazu, dlaczego, rozważana alternatywa oraz konsekwencje.

## Kryteria odbioru

- [ ] Obraz buduje się według zapisanej komendy i uruchamia API bez Condy.
- [ ] Kontener wczytuje prawdziwy pakiet wybranego modelu i zwraca jego wersję.
- [ ] Sprawdzono rzeczywisty port ustawiony przez `$PORT` i request z tokenem.
- [ ] W trybie `sql` powstaje rekord; dane SQLite pozostają po usunięciu kontenera
  i ponownym uruchomieniu z tym samym wolumenem.
- [ ] Baza nie jest kopiowana do obrazu jako trwały magazyn danych.
- [ ] Instrukcja zawiera build/run, env, model, mapowanie portu, wolumen i kontrolę rekordu.
- [ ] Udokumentowano działanie kontenera z limitem pamięci i rzeczywistą predykcją.
- [ ] Repozytorium i obraz nie zawierają prawdziwych kluczy ani haseł.
- [ ] ADR-3 ma szkic decyzji oparty na rzeczywiście wybranym sposobie dostarczenia modelu.
- [ ] Testy i pre-commit przechodzą; Anton odtworzył uruchomienie i wykonał review.

## Zależności i przekazanie

PR bazuje na scalonym S4-2. Przekazać do S4-4 komendy, konkretny pakiet, adres API,
sposób dostępu do SQLite i wyniki pomiaru pamięci. Budowanie obrazu w CI jest opcjonalne;
rzeczywisty lokalny odbiór kontenera jest wymagany. Zabezpieczenia i persistence
pozostają kodem z S4-2, a model jest obsługiwany wspólnym interfejsem z S3.
