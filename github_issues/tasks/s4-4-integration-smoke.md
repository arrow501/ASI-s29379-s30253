# S4-4 — Wspólny smoke test API, CI, odbiór i przekazanie do Sprintu 5

Owner i integrator: Anton (`sanderJa`, s30253) · Review: Arrow (`arrow501`, s29379)
Zależność: S4-3. Kolejność: czwarty, zamykający PR implementacyjny S4.

## Cel i zakres

Potwierdzić działanie połączonego API, modelu, tokenu i persistence w kontenerze.
Przygotować wspólny smoke test rozwijany w S5–S6 oraz dowody zamknięcia Sprintu 4.

- Dodać jeden skrypt smoke HTTP z konfigurowalnym adresem usługi i tokenem.
  Kolejno sprawdzić `/healthz`, oczekiwany tryb persistence, autoryzowany `/predict`
  oraz schemat, etykietę, skończone prawdopodobieństwo i konkretną wersję modelu.
- W `sql` potwierdzić rzeczywisty zapis pasującej predykcji w bazie. Sprawdzić
  zawartość rekordu, nie tylko status 200. W `disabled` poprawnie pominąć kontrolę
  zapisu, zachowując kontrolę odpowiedzi i trybu usługi.
- Wykonać rzeczywisty smoke kontenera z modelem i SQLite oraz sprawdzić brak/zły
  token (401), błędne wejście z poprawnym tokenem (422) i działanie `disabled`.
- Dodać adekwatne testy skryptu, w tym odrzucanie błędnej odpowiedzi, niezgodnej
  wersji/trybu i brakującego zapisu. Zachować własne testy autorów S4-1–3.
- Sprawdzić zwykłe CI na wspieranych systemach: testy API z lekkim modelem
  i tymczasową SQLite, `WANDB_MODE=disabled`, bez pełnych eksperymentów AutoGluona.
  Zachować kontrole S2/S3; osobny workflow production z S3 pozostaje oddzielny.
- Uzupełnić quickstart i notatkę odbioru: checkout, środowisko, model, env, Docker,
  komendy, rzeczywiste wyniki, SHA, wersja modelu, tryb persistence i limit pamięci.
- Sprawdzić checklistę S4, spójność ADR-3 i dokumentacji oraz przekazanie do S5.
  Zebrać wyniki GCP pre-flightu według `docs/GCP_CREDENTIALS_PREFLIGHT.md`
  i `docker compose version`; każda osoba sprawdza własne dostępy i narzędzia.

## Kryteria odbioru

- [ ] Smoke przechodzi na lokalnym kontenerze z prawdziwym modelem i SQLite w `sql`.
- [ ] Sprawdzono status i wersję w `/healthz`, właściwą odpowiedź `/predict`
  oraz zgodną zawartość nowego rekordu w bazie.
- [ ] Potwierdzono 401 dla braku/złego tokenu, 422 dla błędnego wejścia z poprawnym
  tokenem i brak niezamierzonego zapisu w tych przypadkach.
- [ ] `disabled` działa bez bazy; skrypt nie zgłasza błędu z powodu poprawnego braku zapisu.
- [ ] Skrypt może zostać użyty z innym adresem API w S5–S6 bez tworzenia jego kopii.
- [ ] Anton niezależnie odtworzył instrukcję; wynik zawiera komendy, datę, SHA,
  konkretną wersję modelu i faktyczne rezultaty zamiast deklaracji lub samych mocków.
- [ ] Pytest, pre-commit i dotychczasowe kontrole Kedro przechodzą; CI działa bez sekretów.
- [ ] Przed zamknięciem sprintu CI na końcowym `main` jest zielone.
- [ ] ADR-3 jest scalony; quickstart, raport odbioru i checklisty są aktualne.
- [ ] Obie osoby zapisały wynik własnego pre-flightu GCP i dostępność Docker Compose;
  ewentualne ograniczenia uprawnień są opisane zgodnie z instrukcją prowadzącej.
- [ ] Arrow wykonał merytoryczne review i sprawdził kompletność DoD sprintu.

## Zależności i przekazanie

PR bazuje na scalonym S4-3. Podział i kolejność to Anton → Arrow → Arrow → Anton.
Autorzy S4-1–3 poprawiają swoje komponenty, jeśli odbiór ujawni usterkę; integrator
nie przejmuje całej pracy naprawczej. Do S5 przekazać API i model, kontrakt repository,
konfigurację, obraz, wspólny smoke, wynik pamięci oraz opis persistence `sql`/`disabled`.
