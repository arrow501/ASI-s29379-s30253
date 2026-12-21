# ADR-3: Dostarczenie modelu do obrazu API

- **Status:** proponowany
- **Sprint:** S4
- **Autor:** Arrow (s29379)
- **Recenzent:** Anton (s30253)

## Kontekst

API wymaga konkretnej wersji modelu wraz z metadanymi i potwierdzeniem artefaktu. Obraz będzie używany lokalnie, w Compose i później w Cloud Run.

## Rozważone opcje

1. Wbudowanie pakietu pobranego na hoście w obraz.
2. Dostarczenie pakietu przez zamontowany katalog lub pobranie przy starcie.

## Decyzja

Wbudowujemy `bank-marketing-model:v0` wraz z potwierdzeniem. Build i start sprawdzają integralność pakietu; runtime nie potrzebuje dostępu do W&B.

| Wielkość | Wartość | Źródło |
| --- | ---: | --- |
| Rozmiar pakietu | 6406 B | [Raport S3](../notes/results/sprint-3-production.json) |
| Największa próbka pamięci SQL | 141,8 MB | [Odbiór S4-3](../notes/results/sprint-4-container.md) |
| Sprawdzony limit | 512 MiB | Odbiór S4-3 |

## Odrzucone alternatywy

Mount modelu ułatwia częste eksperymenty, ale wymaga dostarczenia plików osobno w środowisku docelowym. Pobieranie przy starcie wymaga dostępu sieciowego i osobnych poświadczeń. Mały pakiet nie uzasadnia tej dodatkowej zależności.

## Konsekwencje

Zmiana modelu wymaga ponownego builda i oznaczenia obrazu. `MODEL_PACKAGE_PATH` umożliwia lokalne wskazanie innego pakietu. SQLite pozostaje na wolumenie, a konfiguracja i klucz są przekazywane w runtime. W S5 dostosujemy persistence do Postgresa; w S6 zweryfikujemy ustawienia Cloud Run i dostęp do sekretów.

## Historia

| Data | Zmiana |
| --- | --- |
| 2026-12-21 | Propozycja po teście kontenera |
