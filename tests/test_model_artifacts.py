"""Integralność publikowanego i pobieranego pakietu oraz obsługa błędów W&B."""

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from asi_project import model_artifacts
from asi_project.model_package import load_model_package, predict_model_package
from asi_project.pipelines.experiments import artifacts
from asi_project.provenance import artifact_inventory


@pytest.fixture
def online_settings(monkeypatch):
    for key in ("WANDB_MODE", "WANDB_ENTITY", "WANDB_PROJECT"):
        monkeypatch.delenv(key, raising=False)
    return {"mode": "online", "entity": "team", "project": "project"}


def test_publish_and_download_share_checksum(saved_package, tmp_path, monkeypatch, online_settings):
    source, _ = saved_package
    expected = artifact_inventory(source)["sha256"]
    wandb = MagicMock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    run = wandb.init.return_value.__enter__.return_value
    uploaded = run.log_artifact.return_value
    uploaded.entity, uploaded.project = "team", "project"
    uploaded.name, uploaded.version = "model:v7", "v7"
    receipt = model_artifacts.publish_model_package(
        source, online_settings, artifact_name="model", production=True
    )
    uploaded.metadata = wandb.Artifact.call_args.kwargs["metadata"]
    assert uploaded.metadata["package_sha256"] == receipt["package_sha256"] == expected
    assert artifacts.read_json(source.with_suffix(".wandb.json")) == receipt

    wandb.Api.return_value.artifact.return_value = uploaded
    uploaded.download.side_effect = lambda *, root: shutil.copytree(source, root)
    destination, downloaded = model_artifacts.download_model_package(
        "team/project/model:production", tmp_path / "relocated", online_settings
    )
    assert downloaded["artifact_ref"] == receipt["artifact_ref"] == "team/project/model:v7"
    assert downloaded["package_sha256"] == expected
    assert artifacts.read_json(destination.with_suffix(".wandb.json")) == downloaded


@pytest.mark.parametrize("metadata", [{}, {"package_sha256": "0" * 64}])
def test_unverified_download_never_loads_or_installs_package(
    saved_package, tmp_path, monkeypatch, online_settings, metadata
):
    source, _ = saved_package
    destination = tmp_path / "downloaded"
    artifact = SimpleNamespace(
        entity="team",
        project="project",
        name="model:v0",
        version="v0",
        metadata=metadata,
        download=lambda *, root: shutil.copytree(source, root),
    )
    wandb = Mock()
    wandb.Api.return_value.artifact.return_value = artifact
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    loader = Mock()
    monkeypatch.setattr(model_artifacts, "load_model_package", loader)
    with pytest.raises(ValueError, match="package_sha256|checksum mismatch"):
        model_artifacts.download_model_package(
            "team/project/model:production", destination, online_settings
        )
    loader.assert_not_called()
    assert not destination.exists()
    assert not destination.with_suffix(".wandb.json").exists()
    assert not list(tmp_path.glob(".model-download-*"))


def test_legacy_production_requires_checksum_from_s3_report(repo_root, tmp_path, monkeypatch):
    report = artifacts.read_json(repo_root / "docs/notes/results/sprint-3-production.json")
    ref = report["artifact_ref"]
    expected = report["artifact"]["sha256"]
    inventory = Mock(return_value=report["artifact"])
    monkeypatch.setattr(model_artifacts, "artifact_inventory", inventory)
    assert model_artifacts.verify_package_checksum(tmp_path, ref, {}) == expected
    inventory.assert_called_once_with(tmp_path)
    with pytest.raises(ValueError, match="package_sha256"):
        model_artifacts.verify_package_checksum(tmp_path, report["requested_ref"], {})
    with pytest.raises(ValueError, match="conflicts"):
        model_artifacts.verify_package_checksum(tmp_path, ref, {"package_sha256": "0" * 64})
    inventory.return_value = {"sha256": "0" * 64}
    with pytest.raises(ValueError, match="checksum mismatch"):
        model_artifacts.verify_package_checksum(tmp_path, ref, {})


@pytest.mark.parametrize("existing_receipt", [False, True])
def test_download_can_be_retried_after_receipt_write_failure(
    saved_package, tmp_path, monkeypatch, existing_receipt, online_settings
):
    source, raw = saved_package
    destination = tmp_path / "downloaded"
    receipt_path = tmp_path / "downloaded.wandb.json"
    original_receipt = b'{"artifact_ref": "team/project/model:v1"}\n'
    if existing_receipt:
        receipt_path.write_bytes(original_receipt)
    downloads = []

    def download(*, root):
        downloads.append(root)
        shutil.copytree(source, root)
        return root

    artifact = SimpleNamespace(
        entity="team",
        project="project",
        name="model:v7",
        version="v7",
        download=download,
        metadata={"package_sha256": artifact_inventory(source)["sha256"]},
    )

    def get_artifact(ref, *, type):
        assert ref == "team/project/model:production" and type == "model"
        return artifact

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(Api=lambda **kwargs: SimpleNamespace(artifact=get_artifact)),
    )
    original_replace = artifacts.os.replace
    failed = False

    def fail_receipt_replace_once(source_path, target_path):
        nonlocal failed
        if Path(target_path) == receipt_path and not failed:
            failed = True
            assert destination.is_dir()
            raise OSError("receipt write failed")
        return original_replace(source_path, target_path)

    monkeypatch.setattr(artifacts.os, "replace", fail_receipt_replace_once)
    with pytest.raises(OSError, match="receipt write failed"):
        model_artifacts.download_model_package(
            "team/project/model:production", destination, online_settings
        )

    assert not destination.exists()
    assert not list(tmp_path.glob(".model-download-*"))
    assert not list(tmp_path.glob("downloaded.wandb.json.*.tmp"))
    if existing_receipt:
        assert receipt_path.read_bytes() == original_receipt
    else:
        assert not receipt_path.exists()
    assert source.is_dir()

    package_dir, receipt = model_artifacts.download_model_package(
        "team/project/model:production", destination, online_settings
    )

    assert package_dir == destination.resolve()
    assert receipt["artifact_ref"] == "team/project/model:v7"
    assert artifacts.read_json(receipt_path) == receipt
    model, metadata = load_model_package(package_dir)
    assert len(predict_model_package(model, metadata, raw)) == len(raw)
    assert len(downloads) == 2
    assert not list(tmp_path.glob(".model-download-*"))


@pytest.mark.parametrize("requested", ["team/project/model:v7", "other/model:production"])
def test_mismatched_download_reference_rejected_before_loading(
    tmp_path, monkeypatch, online_settings, requested
):
    artifact = Mock(entity="team", project="project", version="v8")
    artifact.name = "model:v8"
    sdk = Mock()
    sdk.Api.return_value.artifact.return_value = artifact
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    loader = Mock()
    monkeypatch.setattr(model_artifacts, "load_model_package", loader)
    destination = tmp_path / "downloaded"
    with pytest.raises(ValueError, match="requested_ref"):
        model_artifacts.download_model_package(requested, destination, online_settings)
    artifact.download.assert_not_called()
    loader.assert_not_called()
    assert not destination.exists()
