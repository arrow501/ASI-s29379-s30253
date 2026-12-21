"""Publikacja i pobieranie wersjonowanych pakietów modeli przez W&B Artifacts."""

import re
import tempfile
from pathlib import Path

from asi_project.model_package import load_model_package
from asi_project.pipelines.experiments.artifacts import write_json
from asi_project.provenance import artifact_inventory
from asi_project.tracking import tracking_settings

# Wersja z S3 powstała przed dodaniem sumy do potwierdzeń W&B.
# Źródło obu wartości: docs/notes/results/sprint-3-production.json.
_S3_PRODUCTION_REF = (
    "wnukdominika-polish-japanese-academy-of-information-tec/"
    "ASI-s29379-s30253/bank-marketing-model:v0"
)
_S3_PRODUCTION_SHA256 = "089a28947016594322108d190ee52ae11d94482a500b8628a7aa663db948f1d5"


_VERSION_REF = re.compile(r"[^/:\s]+/[^/:\s]+/[^/:\s]+:v[0-9]+")
_REQUESTED_REF = re.compile(r"((?:[^/:\s]+/){0,2}[^/:\s]+):([^/:\s]+)")


def validate_requested_ref(requested_ref: object, artifact_ref: str) -> None:
    """Porównuje żądaną wersję lub alias z wynikiem pobrania z W&B."""
    validate_artifact_ref(artifact_ref)
    match = _REQUESTED_REF.fullmatch(requested_ref) if isinstance(requested_ref, str) else None
    if not match:
        raise ValueError("Invalid requested_ref in model artifact receipt.")

    requested_name, selector = match.groups()
    resolved_name, version = artifact_ref.rsplit(":", 1)
    # W&B pozwala pominąć nazwę zespołu lub zespołu i projektu.
    if not f"/{resolved_name}".endswith(f"/{requested_name}"):
        raise ValueError("requested_ref and artifact_ref identify different artifacts.")
    if re.fullmatch(r"v[0-9]+", selector) and selector != version:
        raise ValueError("requested_ref and artifact_ref identify different versions.")


def validate_artifact_ref(artifact_ref):
    if not isinstance(artifact_ref, str) or not _VERSION_REF.fullmatch(artifact_ref):
        raise ValueError("artifact_ref must identify entity/project/artifact:vN.")


def verify_package_checksum(package_dir, artifact_ref, metadata):
    """Sprawdza cały pakiet przed deserializacją modelu i zwraca potwierdzoną sumę."""
    pinned = _S3_PRODUCTION_SHA256 if artifact_ref == _S3_PRODUCTION_REF else None
    expected = metadata.get("package_sha256", pinned)
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Missing or invalid package_sha256 for model artifact.")
    if pinned is not None and expected != pinned:
        raise ValueError("Model package checksum conflicts with the S3 production report.")
    if artifact_inventory(package_dir)["sha256"] != expected:
        raise ValueError("Model package checksum mismatch.")
    return expected


def _online_settings(tracking):
    """Odrzuca tryby disabled i offline przed uzyskaniem dostępu do W&B."""
    settings = tracking_settings(tracking)

    if settings["mode"] != "online":
        raise ValueError("Publishing and downloading artifacts require online tracking.")

    return settings


def _version_ref(artifact):
    """Zwraca identyfikator artefaktu wskazujący konkretną wersję."""
    name = artifact.name.rsplit(":", 1)[0]

    return f"{artifact.entity}/{artifact.project}/{name}:{artifact.version}"


def publish_model_package(
    package_dir,
    tracking,
    *,
    artifact_name,
    production=False,
):
    """Publikuje sprawdzony pakiet i zapisuje konkretną wersję artefaktu."""
    settings = _online_settings(tracking)
    package_dir = Path(package_dir).resolve()
    checksum = artifact_inventory(package_dir)["sha256"]
    _, metadata = load_model_package(package_dir)

    if not isinstance(production, bool):
        raise ValueError("production must be a boolean.")

    import wandb

    artifact_metadata = {
        key: metadata[key]
        for key in ("model_kind", "dataset_id", "git_sha", "data_fingerprint", "decision_threshold")
    }
    artifact_metadata["package_sha256"] = checksum
    artifact = wandb.Artifact(artifact_name, type="model", metadata=artifact_metadata)
    artifact.add_dir(str(package_dir))

    aliases = ["latest", "production"] if production else ["latest"]

    with wandb.init(
        entity=settings["entity"],
        project=settings["project"],
        mode="online",
        job_type="publish-model",
        dir=str(package_dir.parent),
        save_code=False,
        settings=wandb.Settings(
            disable_code=True,
            disable_git=True,
            console="off",
            init_timeout=45,
        ),
    ) as run:
        uploaded = run.log_artifact(artifact, aliases=aliases)
        uploaded.wait()

        receipt = {
            "artifact_ref": _version_ref(uploaded),
            "aliases": aliases,
            "package_sha256": checksum,
            "git_sha": metadata["git_sha"],
            "data_fingerprint": metadata["data_fingerprint"],
        }

    write_json(
        package_dir.parent / f"{package_dir.name}.wandb.json",
        receipt,
    )

    return receipt


def download_model_package(artifact_ref, package_dir, tracking):
    """Pobiera i sprawdza pakiet modelu oraz zapisuje jego konkretną wersję."""
    settings = _online_settings(tracking)
    package_dir = Path(package_dir).resolve()

    if package_dir.exists():
        raise FileExistsError(package_dir)

    import wandb

    api = wandb.Api(
        overrides={
            "entity": settings["entity"],
            "project": settings["project"],
        }
    )
    artifact = api.artifact(artifact_ref, type="model")
    resolved_ref = _version_ref(artifact)
    validate_requested_ref(artifact_ref, resolved_ref)

    package_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".model-download-",
        dir=package_dir.parent,
    ) as temporary:
        staging = Path(temporary) / "package"
        artifact.download(root=str(staging))

        checksum = verify_package_checksum(staging, resolved_ref, artifact.metadata or {})
        _, metadata = load_model_package(staging)

        receipt = {
            "requested_ref": artifact_ref,
            "artifact_ref": resolved_ref,
            "package_sha256": checksum,
            "git_sha": metadata["git_sha"],
            "data_fingerprint": metadata["data_fingerprint"],
        }

        staging.rename(package_dir)

        try:
            write_json(
                package_dir.parent / f"{package_dir.name}.wandb.json",
                receipt,
            )
        except OSError:
            # Cofnij przeniesienie, aby awaria zapisu nie blokowała ponownego pobrania.
            package_dir.rename(staging)
            raise

    return package_dir, receipt
