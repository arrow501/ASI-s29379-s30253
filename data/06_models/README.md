# data/06_models

- `baseline.pkl`: baseline S2, zapisany razem z preprocessingiem.
- `packages/<run_id>/<candidate>/`: pakiety S3 z `model/` i `metadata.json`.
- `production/` i `production.wandb.json`: pobrany pakiet `v0` i potwierdzenie
  wykorzystywane przez API oraz build kontenera S4.
- `ci/`: oddzielne modele i pakiety z próbki CI.

Ścieżki wyjść pipeline’u definiuje catalog Kedro; pakiet produkcyjny pobieramy osobno. Zawartość poza README jest ignorowana przez Git.
[Zapis, publikacja, pobranie i predykcja](../../src/asi_project/README.md#komendy-obsługi-pakietu).
