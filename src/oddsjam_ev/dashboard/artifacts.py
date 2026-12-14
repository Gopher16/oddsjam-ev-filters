"""Verify a whole persisted run and its lineage before presenting any research."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from oddsjam_ev.analysis.experiment_config import aware
from oddsjam_ev.io.atlas import load_atlas
from oddsjam_ev.io.canonical import load_canonical_bundle
from oddsjam_ev.io.discovery import load_discovery
from oddsjam_ev.io.experiment_reports import load_experiment_report
from oddsjam_ev.io.manifests import verify_bytes
from oddsjam_ev.io.recommendations import load_recommendations
from oddsjam_ev.io.source_csv import fingerprint
from oddsjam_ev.pipeline import research_jobs
from oddsjam_ev.pipeline.manifests import load_result

LOADERS = {
    "canonical": load_canonical_bundle,
    "atlas": load_atlas,
    "discovery": load_discovery,
    "recommendations": load_recommendations,
    "experiments": load_experiment_report,
}
ID = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class DashboardConfig:
    """Trusted local configuration; the UI does not accept arbitrary filesystem paths."""

    refresh_pipeline_config: str | None = None
    workspace_shell: bool = False
    study_stages: bool = False
    study_review: bool = False
    interactive_diagnostics: bool = False
    calendar_exploration: bool = False
    research_briefs_root: str | None = None
    research_briefs_demo: bool = False
    suggestion_journal_root: str | None = None
    suggestion_experiment_root: str | None = None
    artifact_root: str = "data/processed/weekly_research"
    max_display_rows: int = 200
    min_analyzed_wagers: int = 100
    contract_version: int = 1
    display_timezone: str = "America/Chicago"
    evidence_root: str = "data/processed"
    paper_definitions_publication: str | None = None
    prospective_report_publication: str | None = None
    lifecycle_report_publication: str | None = None
    decision_records_publication: str | None = None
    evidence_publications: dict = field(default_factory=dict)
    workspace_publications: dict = field(default_factory=dict)
    broad_discovery_publications: dict[str, str] = field(default_factory=dict)
    research_queue_publications: dict[str, str] = field(default_factory=dict)
    explanation_publications: dict = field(default_factory=dict)

    def __post_init__(self):
        from zoneinfo import ZoneInfo

        if type(self.workspace_shell) is not bool:
            raise ValueError("Workspace shell must be enabled explicitly with a boolean")
        if type(self.study_stages) is not bool or (self.study_stages and not self.workspace_shell):
            raise ValueError("Study stages require explicit opt-in and the workspace shell")
        if type(self.study_review) is not bool or (self.study_review and not self.study_stages):
            raise ValueError("Study review requires explicit opt-in and study stages")
        if type(self.interactive_diagnostics) is not bool:
            raise ValueError("Interactive diagnostics must be enabled explicitly with a boolean")
        if type(self.calendar_exploration) is not bool:
            raise ValueError("Calendar exploration must be enabled explicitly with a boolean")
        if type(self.research_briefs_demo) is not bool:
            raise ValueError("Research brief demo mode requires an explicit boolean")
        if self.research_briefs_root is not None:
            if (
                not isinstance(self.research_briefs_root, str)
                or not self.research_briefs_root.strip()
            ):
                raise ValueError("An explicit local research brief root is required")
            briefs = Path(self.research_briefs_root).resolve()
            if isinstance(self.artifact_root, str):
                reports = Path(self.artifact_root).resolve()
                if briefs.is_relative_to(reports) or reports.is_relative_to(briefs):
                    raise ValueError("Research briefs require a separate local store")
            if {".git", ".local", ".codex", ".ssh", ".aws"} & set(briefs.parts):
                raise ValueError("Invalid research brief root")
        for location in (self.suggestion_journal_root, self.suggestion_experiment_root):
            if location is None:
                continue
            if not isinstance(location, str) or not location.strip():
                raise ValueError("Use an explicit local suggestion or experiment journal.")
            journal = Path(location).resolve()
            reports = Path(self.artifact_root).resolve()
            if journal.is_relative_to(reports) or reports.is_relative_to(journal):
                raise ValueError("Suggestion and experiment journals require private local roots.")
            if {".git", ".aws", ".local", ".codex", ".ssh"} & set(journal.parts):
                raise ValueError("Use private journal roots outside credential directories.")
        if self.suggestion_experiment_root and not self.suggestion_journal_root:
            raise ValueError("Suggestion follow-through requires an explicit decision journal.")
        if self.refresh_pipeline_config is not None and (
            not isinstance(self.refresh_pipeline_config, str) or not self.refresh_pipeline_config
        ):
            raise ValueError("Explicit local refresh pipeline configuration required")
        ZoneInfo(self.display_timezone)
        if self.lifecycle_report_publication is not None and (
            not isinstance(self.lifecycle_report_publication, str)
            or not self.lifecycle_report_publication
        ):
            raise ValueError("Explicit lifecycle report publication required")
        if self.prospective_report_publication is not None and (
            not isinstance(self.prospective_report_publication, str)
            or not self.prospective_report_publication
        ):
            raise ValueError("Explicit prospective report publication required")
        if self.decision_records_publication is not None and (
            not isinstance(self.decision_records_publication, str)
            or not self.decision_records_publication
        ):
            raise ValueError("Explicit decision publication path required")
        if self.paper_definitions_publication is not None and (
            not isinstance(self.paper_definitions_publication, str)
            or not self.paper_definitions_publication
        ):
            raise ValueError("Explicit paper definition publication required")
        if not isinstance(self.evidence_root, str) or not self.evidence_root:
            raise ValueError("Explicit evidence root required")
        if ".local" in Path(self.evidence_root).resolve().parts:
            raise ValueError("Credential directories are not evidence roots")
        if not isinstance(self.evidence_publications, dict):
            raise ValueError("Evidence publications must be a run-ID mapping")
        for run_id, links in self.evidence_publications.items():
            if not ID.fullmatch(str(run_id)) or not isinstance(links, dict):
                raise ValueError("Invalid evidence report mapping")
            if set(links) != {"discovery", "prioritization"} or not all(
                isinstance(v, str) and v for v in links.values()
            ):
                raise ValueError("Explicit discovery and prioritization paths required")
        if not isinstance(self.workspace_publications, dict):
            raise ValueError("Workspace publications must be a report mapping")
        for run_id, links in self.workspace_publications.items():
            if (
                not ID.fullmatch(str(run_id))
                or not isinstance(links, dict)
                or set(links) != {"queues", "visuals"}
                or not all(isinstance(v, str) and v for v in links.values())
            ):
                raise ValueError("Explicit queue and visual publication links required")
        for mappings in (self.broad_discovery_publications, self.research_queue_publications):
            if not isinstance(mappings, dict) or any(
                not ID.fullmatch(str(run_id))
                or not isinstance(path, str)
                or not path.strip()
                or Path(path).is_absolute()
                for run_id, path in mappings.items()
            ):
                raise ValueError(
                    "Research attachments need report IDs and evidence-root relative paths"
                )
        if not self.research_queue_publications.keys() <= self.broad_discovery_publications.keys():
            raise ValueError(
                "Research queues require a broad discovery publication for the same report"
            )
        if not isinstance(self.explanation_publications, dict):
            raise ValueError("Explanation publications must be a report mapping")
        for run_id, links in self.explanation_publications.items():
            if (
                not ID.fullmatch(str(run_id))
                or not isinstance(links, dict)
                or set(links) != {"global", "subsets"}
                or not isinstance(links["global"], str)
                or not links["global"]
                or not isinstance(links["subsets"], list)
                or len(links["subsets"]) > 8
                or not all(isinstance(p, str) and p for p in links["subsets"])
                or len(set([links["global"], *links["subsets"]])) != len(links["subsets"]) + 1
            ):
                raise ValueError("Explicit global and distinct offline subset model paths required")
        if type(self.contract_version) is not int or self.contract_version != 1:
            raise ValueError("Unsupported dashboard contract")
        if not isinstance(self.artifact_root, str) or not self.artifact_root:
            raise ValueError("Explicit artifact root required")
        if ".local" in Path(self.artifact_root).resolve().parts:
            raise ValueError("Credential directories are not artifact roots")
        if (
            type(self.min_analyzed_wagers) is not int
            or not 1 <= self.min_analyzed_wagers <= 1000000
        ):
            raise ValueError("Minimum analyzed wagers must be between 1 and 1000000")
        if type(self.max_display_rows) is not int or not 1 <= self.max_display_rows <= 1000:
            raise ValueError("Display row limit must be between 1 and 1000")


def read_dashboard_config(path: Path) -> DashboardConfig:
    """Load known local settings only; credentials are never consulted."""
    return DashboardConfig(**yaml.safe_load(path.read_text()))


def within(root: Path, path: Path) -> Path:
    """Reject path and symlink escapes from the explicitly configured artifact root."""
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Artifact outside configured root")
    return resolved


def discover_runs(root: Path) -> list[str]:
    """List candidate result IDs only; no selection, metrics, or 'latest' inference."""
    results = root / "results"
    if not results.exists():
        return []
    within(root, results)
    return sorted(
        p.name
        for p in results.iterdir()
        if ID.fullmatch(p.name) and within(root, p).is_dir() and (p / "manifest.json").is_file()
    )


@dataclass
class PublishedRun:
    """Session-local verified tables and the exact bytes required for cache reuse."""

    result: dict
    manifests: dict
    tables: dict[str, dict[str, pd.DataFrame]]
    expected_files: dict[Path, str]
    root: Path

    def verify(self) -> None:
        """Rehash files before each cached display; mtimes are not integrity evidence."""
        for path, digest in self.expected_files.items():
            verify_bytes(within(self.root, path), digest)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(condition):
    if not condition:
        raise ValueError("Unsupported or inconsistent published research lineage")


# These audit/detail frames have no dashboard consumer. The readers still
# validate them in full before the task shell releases their in-memory copies.
_WORKSPACE_UNUSED = {
    "canonical": {"bet_legs", "source_features", "opportunity_facts", "bet_opportunity_links"},
    "atlas": {"opportunity_dimensions"},
    "discovery": {"candidate_memberships"},
}
_UNUSED_STAGES = {"sizing", "sizing_diagnostics"}


def _verify_table_lineage(stage, stage_tables, manifest, snapshot_id):
    version_column = {
        "canonical": "canonical_contract_version",
        "atlas": "atlas_contract_version",
        "discovery": "discovery_contract_version",
        "recommendations": "recommendation_contract_version",
        "experiments": "experiment_contract_version",
    }.get(stage)
    if version_column is None:
        return  # The optional research readers verify their own table contracts.
    parent_columns = {
        "canonical": {"ingestion_snapshot_id": snapshot_id},
        "atlas": {
            "canonical_bundle_id": manifest["specification"].get("canonical_bundle_id"),
            "ingestion_snapshot_id": snapshot_id,
        },
        "discovery": {"atlas_id": manifest["specification"].get("atlas_id")},
        "recommendations": {"recommendation_bundle_id": manifest.get("bundle_id")},
        "experiments": {},
    }[stage]
    for frame in stage_tables.values():
        _require(version_column in frame and frame[version_column].eq(1).all())
        for column, identity in parent_columns.items():
            _require(column in frame and frame[column].eq(identity).all())


def load_published_run(root: Path, run_id: str, *, omit_unused_tables=False) -> PublishedRun:
    """Load verified bundles only. Never invoke builders or read current configs.

    Old code versions are valid provenance, not a reason to rebuild a historical run.
    Raw source CSVs, credentials and live decision/experiment registers are not read.
    The task shell can release unused tables after validation. Their files still
    participate in integrity verification on every cached use.
    """
    if not ID.fullmatch(run_id):
        raise ValueError("Explicit published run ID required")
    directory = within(root, root / "results" / run_id)
    for file in ("manifest.json", "report.md", "job.json"):
        within(root, directory / file)
    result = load_result(directory)
    spec = result["specification"]
    _require(result["run_id"] == run_id and spec["contract_version"] == 1)
    _require(spec["mode"] in {"manual_import", "historical_reanalysis"})
    aware(spec["as_of"])
    _require(spec["freshness"]["export_status"] in {"recent", "stale", "unverified", "missing"})
    _require(isinstance(spec["freshness"]["sources"], list))
    _require(isinstance(spec["source_diagnostics"], list) and isinstance(spec["code"], dict))
    outputs = result["outputs"]
    required = {"canonical", "atlas", "discovery", "recommendations"}
    allowed = required | {"experiments"} | set(spec.get("research_job", {}).get("order", []))
    _require(required <= set(outputs) <= allowed)
    files = {directory / name: _digest(directory / name) for name in ("manifest.json", "report.md")}
    if "research_job" in spec:
        files[directory / "job.json"] = _digest(directory / "job.json")
    manifests, tables = {}, {}
    hashes = {}
    for stage, record in outputs.items():
        _require(record["stage"] == stage and record["run_id"] == run_id)
        _require(
            fingerprint({k: v for k, v in record.items() if k != "checkpoint_sha256"})
            == record["checkpoint_sha256"]
        )
        path = within(root, Path(record["path"]))
        manifest_path = within(root, path / "manifest.json")
        verify_bytes(manifest_path, record["manifest_sha256"])
        manifest = json.loads(manifest_path.read_text())
        files[manifest_path] = record["manifest_sha256"]
        hashes[stage] = record["manifest_sha256"]
        for name, digest in manifest["output_sha256"].items():
            is_stage_json = name in {
                "sizing": {"audit.json", "history.json"},
                "sizing_diagnostics": {"audit.json"},
                "within_filter_discovery": {"audit.json"},
                "prioritization": {"audit.json"},
                "sheets": {"audit.json", "decisions.json"},
                "visuals": {"audit.json"},
                "queues": {"audit.json", "review.json"},
            }.get(stage, set())
            if Path(name).name != name or not (name.endswith(".parquet") or is_stage_json):
                raise ValueError("Unexpected artifact filename")
            file = within(root, path / name)
            verify_bytes(file, digest)
            files[file] = digest
        stage_tables = (
            LOADERS[stage](path) if stage in LOADERS else research_jobs.load_stage(stage, path)
        )
        _verify_table_lineage(stage, stage_tables, manifest, spec["snapshot_id"])
        if not omit_unused_tables or stage not in _UNUSED_STAGES:
            if omit_unused_tables:
                for name in _WORKSPACE_UNUSED.get(stage, ()):
                    stage_tables.pop(name, None)
            tables[stage] = stage_tables
        manifests[stage] = manifest
        del stage_tables
    c, a, d, r = (manifests[n] for n in ("canonical", "atlas", "discovery", "recommendations"))
    ingestion = c["specification"]["ingestion_manifest"]
    _require(c["specification"]["canonical_contract_version"] == 1)
    _require(
        ingestion["snapshot_id"] == spec["snapshot_id"] == fingerprint(ingestion["specification"])
    )
    serialized = json.dumps(ingestion, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    _require(hashlib.sha256(serialized.encode()).hexdigest() == spec["snapshot_manifest_sha256"])
    _require(
        all(
            aware(i["imported_at"]) <= aware(spec["as_of"])
            for i in ingestion["specification"]["imports"]
        )
    )
    if ingestion["specification"]["as_of"]:
        _require(aware(ingestion["specification"]["as_of"]) <= aware(spec["as_of"]))
    for manifest in (a, d, r):
        _require(manifest["specification"]["policy"]["contract_version"] == 1)
    _require(a["specification"]["canonical_bundle_id"] == c["bundle_id"])
    _require(a["specification"]["canonical_manifest_sha256"] == hashes["canonical"])
    _require(a["specification"]["ingestion_snapshot_id"] == spec["snapshot_id"])
    _require(d["specification"]["atlas_id"] == a["atlas_id"])
    _require(d["specification"]["atlas_manifest_sha256"] == hashes["atlas"])
    _require(d["specification"]["canonical_bundle_id"] == c["bundle_id"])
    _require(r["specification"]["source_report_id"] == d["report_id"])
    _require(r["specification"]["atlas_id"] == a["atlas_id"])
    _require(r["specification"]["canonical_bundle_id"] == c["bundle_id"])
    _require(
        r["specification"]["source_manifest_sha256"]
        == {
            "canonical": hashes["canonical"],
            "atlas": hashes["atlas"],
            "report": hashes["discovery"],
        }
    )
    if "experiments" in manifests:
        e = manifests["experiments"]["specification"]
        _require(
            e["canonical_bundle_id"] == c["bundle_id"]
            and e["canonical_manifest_sha256"] == hashes["canonical"]
        )
        _require(aware(e["as_of"]) == aware(spec["as_of"]))
        _require(e["events"] == spec["experiment_events"])
    else:
        _require(spec["experiment_events"] is None)
    snapshot = PublishedRun(result, manifests, tables, files, root.resolve())
    snapshot.verify()
    return snapshot


def operational_attempts(root: Path) -> list[dict]:
    """Return allowlisted operational metadata, never treat attempts as research results."""
    attempts = root / "attempts"
    if not attempts.exists():
        return []
    within(root, attempts)
    allowed = {
        "completed",
        "completed_historical",
        "missing_input",
        "no_new_source_content",
        "stale_input",
        "freshness_unverified",
        "failed",
    }
    rows = []
    for path in sorted(attempts.iterdir()):
        if not re.fullmatch(r"[0-9a-f]{32}", path.name):
            continue
        outcome = within(root, path / "outcome.json")
        try:
            record = json.loads(outcome.read_text())
            status = record.get("status")
            rows.append(
                {
                    "attempt_id": path.name,
                    "status": status if status in allowed else "unrecognized",
                    "run_id": record.get("run_id")
                    if ID.fullmatch(str(record.get("run_id")))
                    else None,
                }
            )
        except (OSError, ValueError, TypeError):
            rows.append(
                {"attempt_id": path.name, "status": "incomplete_or_unreadable", "run_id": None}
            )
    return rows


def catalogue_labels(root: Path, zone="America/Chicago") -> dict[str, str]:
    """Newest recorded publication first; operational times never imply source freshness."""
    import pandas as pd

    from oddsjam_ev.dashboard.labels import local_time

    completed = {}
    attempts = root / "attempts"
    if attempts.exists():
        within(root, attempts)
        for directory in attempts.iterdir():
            if not re.fullmatch(r"[0-9a-f]{32}", directory.name):
                continue
            try:
                record = json.loads(within(root, directory / "outcome.json").read_text())
                time = pd.Timestamp(record["completed_at"])
                if (
                    record["status"] not in {"completed", "completed_historical"}
                    or time.tzinfo is None
                ):
                    continue
                identity = record["run_id"]
                # First successful completion identifies publication, not later replay.
                completed[identity] = min(time, completed.get(identity, time))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    rows = []
    for identity in discover_runs(root):
        try:
            directory = within(root, root / "results" / identity)
            within(root, directory / "manifest.json")
            within(root, directory / "report.md")
            record = load_result(directory)
            if record["run_id"] != identity:
                raise ValueError("Catalogue identity mismatch")
            cutoff = pd.Timestamp(record["specification"]["as_of"])
            if cutoff.tzinfo is None:
                raise ValueError("Unconfirmed cutoff")
            stamp = completed.get(identity)
            label = (
                "Generated " + local_time(stamp, zone)
                if stamp is not None
                else "Generation time unavailable · Cutoff " + local_time(cutoff, zone)
            )
            rows.append((stamp if stamp is not None else cutoff, identity, label))
        except (OSError, ValueError, KeyError, TypeError):
            rows.append(
                (pd.Timestamp.min.tz_localize("UTC"), identity, "Report metadata unavailable")
            )
    rows.sort(key=lambda row: (row[0], row[1]), reverse=True)
    labels = {}
    seen = {}
    for _, identity, label in rows:
        seen[label] = seen.get(label, 0) + 1
        labels[identity] = label + (f" · version {seen[label]}" if seen[label] > 1 else "")
    return labels
