import json
import shutil
from pathlib import Path

from src.common.errors import ModelNotFoundError, RegistryError


class LocalModelRegistry:
    def __init__(self, root_path: Path) -> None:
        self.root_path = Path(root_path)
        self.models_path = self.root_path / "models"
        self.manifest_path = self.root_path / "registry.json"
        self._ensure_layout()

    def _ensure_layout(self) -> None:
        self.models_path.mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            self._write_manifest({"active_version": None, "versions": []})

    def _read_manifest(self) -> dict:
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RegistryError("Registry manifest is corrupted.") from exc

    def _write_manifest(self, manifest: dict) -> None:
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

    def get_active_version(self) -> str | None:
        return self._read_manifest()["active_version"]

    def get_model_path(self, version: str) -> Path:
        model_path = self.models_path / version / "model.joblib"
        if not model_path.exists():
            raise ModelNotFoundError(f"Model version '{version}' is not registered.")
        return model_path

    def register_model(self, version: str, artifact_path: Path, metadata: dict) -> None:
        destination_dir = self.models_path / version
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination_artifact = destination_dir / "model.joblib"
        shutil.copy2(artifact_path, destination_artifact)
        metadata_path = destination_dir / "metadata.json"
        persisted_metadata = {
            **metadata,
            "artifact_path": str(destination_artifact.as_posix()),
        }
        metadata_path.write_text(
            json.dumps(persisted_metadata, indent=2),
            encoding="utf-8",
        )

        manifest = self._read_manifest()
        versions = [entry for entry in manifest["versions"] if entry["version"] != version]
        versions.append(
            {
                "version": version,
                "metadata_path": str(metadata_path.as_posix()),
                "artifact_path": str(destination_artifact.as_posix()),
            }
        )
        manifest["versions"] = versions
        self._write_manifest(manifest)

    def set_active_version(self, version: str) -> None:
        self.get_model_path(version)
        manifest = self._read_manifest()
        manifest["active_version"] = version
        self._write_manifest(manifest)

    def list_versions(self) -> list[dict]:
        return self._read_manifest()["versions"]

    def get_metadata(self, version: str) -> dict:
        metadata_path = self.models_path / version / "metadata.json"
        if not metadata_path.exists():
            raise ModelNotFoundError(f"Metadata for version '{version}' is not registered.")
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    def update_metadata(self, version: str, metadata: dict) -> None:
        metadata_path = self.models_path / version / "metadata.json"
        if not metadata_path.exists():
            raise ModelNotFoundError(f"Metadata for version '{version}' is not registered.")
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
