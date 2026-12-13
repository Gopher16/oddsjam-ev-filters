"""Local append-only brief revisions with locked and atomic writes."""

import json
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from oddsjam_ev.analysis.research_briefs import validate_brief, validate_source
from oddsjam_ev.analysis.sizing_config import aware
from oddsjam_ev.io.manifests import write_json, writer_lock
from oddsjam_ev.io.source_csv import fingerprint

BRIEF_ID = re.compile(r"[0-9a-f]{32}\Z")
FILE = re.compile(r"[0-9]{6}\.json\Z")
VERSION_FIELDS = {
    "contract_version",
    "brief_id",
    "revision",
    "previous_version_id",
    "saved_at",
    "source",
    "intent",
    "version_id",
}


def load_brief(root: Path, brief_id: str) -> list[dict]:
    if not BRIEF_ID.fullmatch(brief_id):
        raise ValueError("Invalid research brief identifier.")
    folder = root / brief_id
    if folder.is_symlink():
        raise ValueError("Invalid research brief folder.")
    if not folder.exists():
        return []
    versions = []
    paths = sorted(path for path in folder.iterdir() if FILE.fullmatch(path.name))
    for number, path in enumerate(paths, start=1):
        if path.is_symlink() or path.name != f"{number:06d}.json":
            raise ValueError("Research brief history is incomplete.")
        version = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(version, dict) or set(version) != VERSION_FIELDS:
            raise ValueError("Invalid research brief version.")
        payload = dict(version)
        ident = payload.pop("version_id")
        expected_parent = versions[-1]["version_id"] if versions else None
        if (
            type(version["contract_version"]) is not int
            or version["contract_version"] != 1
            or version["brief_id"] != brief_id
            or type(version["revision"]) is not int
            or version["revision"] != number
            or version["previous_version_id"] != expected_parent
            or ident != fingerprint(payload)
            or validate_brief(version["intent"]) != version["intent"]
        ):
            raise ValueError("Research brief history failed integrity verification.")
        validate_source(version["source"])
        aware(version["saved_at"])
        versions.append(version)
    return versions


def brief_catalogue(root: Path) -> list[dict]:
    """Read only the verified heads of recognized brief histories."""
    if not root.exists():
        return []
    heads = []
    for folder in sorted(root.iterdir()):
        if BRIEF_ID.fullmatch(folder.name):
            if versions := load_brief(root, folder.name):
                heads.append(versions[-1])
    return sorted(heads, key=lambda row: (row["intent"]["name"].casefold(), row["brief_id"]))


def save_brief(root: Path, intent, source, *, brief_id=None, previous_version_id=None) -> dict:
    intent, source = validate_brief(intent), validate_source(source)
    creating = brief_id is None
    brief_id = brief_id or uuid4().hex
    root = Path(root)
    with writer_lock(root):
        history = load_brief(root, brief_id)
        prior = history[-1] if history else None
        if creating != (prior is None) or previous_version_id != (
            prior["version_id"] if prior else None
        ):
            raise ValueError("The brief changed. Reload its latest revision before saving.")
        if prior and prior["intent"] == intent and prior["source"] == source:
            return prior
        number = len(history) + 1
        if number > 999999:
            raise ValueError("Research brief revision limit reached.")
        payload = {
            "contract_version": 1,
            "brief_id": brief_id,
            "revision": number,
            "previous_version_id": previous_version_id,
            "saved_at": datetime.now(UTC).isoformat(),
            "source": source,
            "intent": intent,
        }
        version = {**payload, "version_id": fingerprint(payload)}
        folder = root / brief_id
        folder.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".brief-", dir=folder) as staging:
            path = Path(staging) / "revision.json"
            # The enclosing private staging directory prevents exposure until publication.
            write_json(path, version)
            path.chmod(0o600)
            path.rename(folder / f"{number:06d}.json")
    return version
