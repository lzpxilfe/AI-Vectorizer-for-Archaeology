"""Yes/no verification of the public benchmark lines.

Two people, working independently, look at each reference line and answer
one question: does it follow the described printed line? A line is accepted
when two different people said yes to the same geometry and nobody said no.
Any no sends the line back to be redrawn; the redrawn line starts again with
no verdicts.

Reviewers use a static web page (``site`` below) and send back the JSON file
it downloads. The maintainer imports that file, which is stored verbatim
under ``review/submissions/``. Every plan annotation is then recomputed from
all stored submissions, so importing is idempotent and the record can be
rebuilt from the repository alone.

Usage::

    python3 -m benchmarks.review_verdicts site   PLAN OUT_DIR
    python3 -m benchmarks.review_verdicts import PLAN SUBMISSION.json [...]
    python3 -m benchmarks.review_verdicts status PLAN

Kept out of the plugin; nothing here is imported by ArchaeoTrace.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from .public_dataset import validate_public_dataset_plan


SUBMISSION_SCHEMA_VERSION = "archaeotrace-review-verdicts/1"
SITE_DATA_SCHEMA_VERSION = "archaeotrace-review-site/1"
VERDICTS = ("yes", "no")
PROBLEM_REASONS = ("other_line", "off_ink", "wrong_line", "ends", "other")
SUBMISSION_DIR = Path("review") / "submissions"
SITE_TEMPLATE = Path(__file__).resolve().parent / "review_site" / "index.html"
DRAFT_STATUS = "draft_unreviewed"
ACCEPTED_STATUS = "accepted_by_two_reviewers"
DRAFT_USE = "forbidden until independent review and adjudication"
ACCEPTED_USE = "allowed once every crop of the plan is accepted"
PREVIOUS_POINT_DISTANCE = 15.0
MAX_SUBMISSION_BYTES = 2_000_000
MAX_TEXT = 2000
_ORCID = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")
_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$")


class ReviewError(ValueError):
    """Raised when a submission or the review record cannot be used."""


# ---------------------------------------------------------------------------
# Shared helpers (also used by the QGIS redraw kit).


def read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReviewError(f"could not read {path}: {exc}") from exc


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def line_sha256(points: Sequence[Sequence[float]]) -> str:
    """Hash of a line's geometry alone, so metadata edits keep verdicts valid."""

    canonical = json.dumps([[float(x), float(y)] for x, y in points], separators=(",", ":"))
    return sha256_bytes(canonical.encode("utf-8"))


def atomic_write(path: Path, data: bytes) -> None:
    # Replace rather than rewrite in place, so a hard-linked copy of the
    # checked-in tree is never modified through a shared inode.
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def write_all_or_nothing(writes: Mapping[Path, bytes], check) -> None:
    """Write files, run ``check()``, and restore every file if anything fails."""

    originals = {path: (path.read_bytes() if path.exists() else None) for path in writes}
    try:
        for path, data in writes.items():
            atomic_write(path, data)
        check()
    except BaseException:
        for path, data in originals.items():
            if data is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write(path, data)
        raise


def previous_point(points: Sequence[Sequence[float]], width: int, height: int) -> list[float]:
    """The point 15 px before the start, against the first segment, clamped."""

    x0, y0 = points[0]
    for x1, y1 in points[1:]:
        dx, dy = x1 - x0, y1 - y0
        norm = math.hypot(dx, dy)
        if norm > 0:
            break
    else:
        raise ReviewError("a line needs positive length")
    return [
        min(width - 1, max(0, round(x0 - dx / norm * PREVIOUS_POINT_DISTANCE))),
        min(height - 1, max(0, round(y0 - dy / norm * PREVIOUS_POINT_DISTANCE))),
    ]


def plan_crops(plan: Mapping[str, Any]) -> dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]]:
    return {crop["id"]: (sheet, crop) for sheet in plan["sheets"] for crop in sheet["crops"]}


def crop_size(crop: Mapping[str, Any]) -> tuple[int, int]:
    _, _, width, height = (int(v) for v in crop["source_crop_xywh"])
    return width, height


def verify_assets_if_possible(plan_path: Path, sheet_ids: Iterable[str] | None = None) -> None:
    try:
        import PIL  # noqa: F401
    except ImportError:  # pragma: no cover - the structural check still ran
        return
    from .public_assets import verify_public_dataset_assets

    verify_public_dataset_assets(plan_path, sheet_ids=None if sheet_ids is None else set(sheet_ids))


# ---------------------------------------------------------------------------
# Submissions.


def _text(value: Any, label: str, *, required: bool, limit: int = MAX_TEXT) -> str | None:
    if value is None:
        if required:
            raise ReviewError(f"{label} is required")
        return None
    if not isinstance(value, str):
        raise ReviewError(f"{label} must be text")
    text = value.strip()
    if not text:
        if required:
            raise ReviewError(f"{label} is required")
        return None
    if len(text) > limit:
        raise ReviewError(f"{label} is longer than {limit} characters")
    return text


def _exact_keys(value: Any, label: str, required: set[str], optional: set[str] = frozenset()) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReviewError(f"{label} must be an object")
    keys = set(value)
    missing = required - keys
    unknown = keys - required - optional
    if missing:
        raise ReviewError(f"{label} is missing {sorted(missing)}")
    if unknown:
        raise ReviewError(f"{label} has unknown fields {sorted(unknown)}")
    return value


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def person_key(reviewer: Mapping[str, Any]) -> str:
    """Identity used to tell reviewers apart: ORCID if given, else the name."""

    if reviewer.get("orcid"):
        return "orcid:" + reviewer["orcid"]
    return "name:" + " ".join(reviewer["name"].casefold().split())


def person_label(reviewer: Mapping[str, Any]) -> str:
    if reviewer.get("orcid"):
        return f"{reviewer['name']} (ORCID {reviewer['orcid']})"
    return reviewer["name"]


def parse_submission(data: bytes, plan: Mapping[str, Any]) -> dict[str, Any]:
    """Check a submission against the schema and the plan; return it parsed."""

    if len(data) > MAX_SUBMISSION_BYTES:
        raise ReviewError("the submission is too large")
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReviewError(f"the submission is not valid JSON: {exc}") from exc
    top = _exact_keys(value, "submission",
                      {"schema_version", "dataset_id", "site_build", "reviewer", "submitted_at", "verdicts"})
    if top["schema_version"] != SUBMISSION_SCHEMA_VERSION:
        raise ReviewError(f"the submission is not {SUBMISSION_SCHEMA_VERSION}")
    if top["dataset_id"] != plan["dataset_id"]:
        raise ReviewError("the submission is for a different dataset")
    _text(top["site_build"], "site_build", required=True, limit=128)
    if not isinstance(top["submitted_at"], str) or not _TIME.match(top["submitted_at"]):
        raise ReviewError("submitted_at must be a UTC time such as 2026-12-01T09:30:00Z")
    reviewer = _exact_keys(top["reviewer"], "reviewer", {"name", "orcid", "public_name_consent"})
    name = _text(reviewer["name"], "reviewer.name", required=True, limit=120)
    orcid = _text(reviewer["orcid"], "reviewer.orcid", required=False, limit=19)
    if orcid is not None and not _ORCID.match(orcid):
        raise ReviewError("reviewer.orcid must look like 0000-0002-1825-0097")
    if reviewer["public_name_consent"] is not True:
        raise ReviewError("the reviewer did not agree to having their name recorded publicly")

    crops = plan_crops(plan)
    verdicts = top["verdicts"]
    if not isinstance(verdicts, list) or not verdicts:
        raise ReviewError("the submission has no verdicts")
    seen = set()
    clean = []
    for index, item in enumerate(verdicts):
        label = f"verdicts[{index}]"
        item = _exact_keys(item, label, {"crop_id", "line_sha256", "verdict"}, {"problems", "note", "seconds"})
        crop_id = item["crop_id"]
        if crop_id not in crops:
            raise ReviewError(f"{label}: unknown crop {crop_id!r}")
        if crop_id in seen:
            raise ReviewError(f"{label}: {crop_id} appears twice")
        seen.add(crop_id)
        if not isinstance(item["line_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["line_sha256"]):
            raise ReviewError(f"{label}: line_sha256 is invalid")
        if item["verdict"] not in VERDICTS:
            raise ReviewError(f"{label}: verdict must be yes or no")
        note = _text(item.get("note"), f"{label}.note", required=False)
        seconds = item.get("seconds")
        if seconds is not None and (not _is_number(seconds) or seconds < 0):
            raise ReviewError(f"{label}: seconds must be a non-negative number")
        width, height = crop_size(crops[crop_id][1])
        problems = item.get("problems") or []
        if not isinstance(problems, list):
            raise ReviewError(f"{label}: problems must be a list")
        if item["verdict"] == "yes" and problems:
            raise ReviewError(f"{label}: a yes verdict cannot list problems")
        if item["verdict"] == "no" and not problems:
            raise ReviewError(f"{label}: a no verdict needs at least one marked problem")
        clean_problems = []
        for p_index, problem in enumerate(problems):
            p_label = f"{label}.problems[{p_index}]"
            problem = _exact_keys(problem, p_label, {"x", "y", "reason"})
            x, y = problem["x"], problem["y"]
            for coordinate in (x, y):
                if not _is_number(coordinate):
                    raise ReviewError(f"{p_label}: x and y must be numbers")
            if not (0 <= x < width and 0 <= y < height):
                raise ReviewError(f"{p_label}: the mark lies outside the crop")
            if problem["reason"] not in PROBLEM_REASONS:
                raise ReviewError(f"{p_label}: reason must be one of {PROBLEM_REASONS}")
            if problem["reason"] == "other" and note is None:
                raise ReviewError(f"{p_label}: reason 'other' needs a note")
            clean_problems.append({"x": float(x), "y": float(y), "reason": problem["reason"]})
        clean.append({"crop_id": crop_id, "line_sha256": item["line_sha256"], "verdict": item["verdict"],
                      "problems": clean_problems, "note": note, "seconds": seconds})
    return {
        "submitted_at": top["submitted_at"],
        "site_build": top["site_build"],
        "reviewer": {"name": name, "orcid": orcid},
        "verdicts": clean,
    }


def _submissions(root: Path, plan: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    folder = root / SUBMISSION_DIR
    if not folder.is_dir():
        return []
    result = []
    for path in sorted(folder.glob("*.json")):
        data = path.read_bytes()
        if path.stem != sha256_bytes(data)[:16]:
            raise ReviewError(f"{path} does not match its content hash; stored submissions must not be edited")
        try:
            result.append((path.name, parse_submission(data, plan)))
        except ReviewError as exc:
            raise ReviewError(f"stored submission {path.name}: {exc}") from exc
    result.sort(key=lambda item: (item[1]["submitted_at"], item[0]))
    return result


# ---------------------------------------------------------------------------
# Deriving the record.


@dataclass(frozen=True)
class CropReview:
    crop_id: str
    sheet_id: str
    line_sha256: str
    people: tuple[str, ...]
    yes: int
    no: int
    state: str  # "accepted", "needs_second", "needs_first", "redraw"
    problems: tuple[Mapping[str, Any], ...]
    stale_verdicts: int


def _current_line(root: Path, crop: Mapping[str, Any]) -> list[list[float]]:
    reference = read_json(root / crop["ordered_reference"])
    return reference["paths"][0]["points"]


def derive(plan_path: str | Path) -> tuple[dict[str, dict[str, Any]], list[CropReview]]:
    """Annotations implied by the stored submissions, and a per-crop summary."""

    plan_path = Path(plan_path).resolve()
    root = plan_path.parent
    plan = read_json(plan_path)
    submissions = _submissions(root, plan)
    annotations: dict[str, dict[str, Any]] = {}
    summary: list[CropReview] = []
    for crop_id, (sheet, crop) in plan_crops(plan).items():
        current = line_sha256(_current_line(root, crop))
        latest: dict[str, tuple[dict[str, Any], dict[str, Any], str]] = {}
        first_seen: dict[str, str] = {}
        stale = 0
        for name, submission in submissions:
            for verdict in submission["verdicts"]:
                if verdict["crop_id"] != crop_id:
                    continue
                if verdict["line_sha256"] != current:
                    stale += 1
                    continue
                key = person_key(submission["reviewer"])
                first_seen.setdefault(key, submission["submitted_at"])
                latest[key] = (submission["reviewer"], verdict, name)
        order = sorted(latest, key=lambda key: (first_seen[key], key))
        verdicts = [latest[key] for key in order]
        yes = sum(1 for _, v, _ in verdicts if v["verdict"] == "yes")
        no = len(verdicts) - yes
        annotation = {"reviewer_id": None, "review_status": "unreviewed",
                      "adjudicator_id": None, "adjudication_status": "pending"}
        if verdicts:
            first_person, first_verdict, _ = verdicts[0]
            annotation["reviewer_id"] = person_label(first_person)
            annotation["review_status"] = "approved" if first_verdict["verdict"] == "yes" else "rejected"
        if len(verdicts) > 1:
            second_person, _, _ = verdicts[1]
            annotation["adjudicator_id"] = person_label(second_person)
            annotation["adjudication_status"] = "accepted" if (yes >= 2 and no == 0) else "rejected"
        if no:
            state = "redraw"
        elif yes >= 2:
            state = "accepted"
        elif yes == 1:
            state = "needs_second"
        else:
            state = "needs_first"
        problems = tuple(
            {**problem, "by": person_label(person), "note": verdict["note"]}
            for person, verdict, _ in verdicts if verdict["verdict"] == "no"
            for problem in verdict["problems"]
        )
        annotations[crop_id] = annotation
        summary.append(CropReview(crop_id, sheet["id"], current, tuple(person_label(p) for p, _, _ in verdicts),
                                  yes, no, state, problems, stale))
    return annotations, summary


def apply(plan_path: str | Path) -> list[str]:
    """Rewrite plan annotations and reference metadata from the submissions."""

    plan_path = Path(plan_path).resolve()
    root = plan_path.parent
    validate_public_dataset_plan(plan_path)
    annotations, _ = derive(plan_path)
    plan = read_json(plan_path)
    writes: dict[Path, bytes] = {}
    changed = []
    sheets = set()
    for crop_id, (sheet, crop) in plan_crops(plan).items():
        annotation = annotations[crop_id]
        accepted = annotation["review_status"] == "approved" and annotation["adjudication_status"] == "accepted"
        reference_path = root / crop["ordered_reference"]
        reference = read_json(reference_path)
        metadata = dict(reference.get("metadata") or {})
        wanted_status = ACCEPTED_STATUS if accepted else DRAFT_STATUS
        wanted_use = ACCEPTED_USE if accepted else DRAFT_USE
        if annotation == crop["annotation"] and metadata.get("annotation_status") == wanted_status:
            continue
        if metadata.get("annotation_status") != wanted_status or metadata.get("publication_use") != wanted_use:
            metadata["annotation_status"] = wanted_status
            metadata["publication_use"] = wanted_use
            reference["metadata"] = metadata
            data = json_bytes(reference)
            writes[reference_path] = data
            crop["ordered_reference_sha256"] = sha256_bytes(data)
        crop["annotation"] = annotation
        changed.append(crop_id)
        sheets.add(sheet["id"])
    if not changed:
        return []
    writes[plan_path] = json_bytes(plan)

    def check():
        validate_public_dataset_plan(plan_path)
        verify_assets_if_possible(plan_path, sheets)

    write_all_or_nothing(writes, check)
    return changed


def import_submissions(plan_path: str | Path, paths: Sequence[str | Path]) -> tuple[list[str], list[str]]:
    """Store submission files verbatim and recompute the record.

    Returns (stored file names, crops whose annotation changed).
    """

    plan_path = Path(plan_path).resolve()
    root = plan_path.parent
    validate_public_dataset_plan(plan_path)
    plan = read_json(plan_path)
    stored = []
    added: list[Path] = []
    folder = root / SUBMISSION_DIR
    try:
        for path in paths:
            data = Path(path).read_bytes()
            parse_submission(data, plan)
            target = folder / f"{sha256_bytes(data)[:16]}.json"
            if target.exists():
                continue
            atomic_write(target, data)
            added.append(target)
            stored.append(target.name)
        changed = apply(plan_path)
    except BaseException:
        for target in added:
            target.unlink(missing_ok=True)
        raise
    return stored, changed


# ---------------------------------------------------------------------------
# Reporting.


STATE_ORDER = ("redraw", "needs_first", "needs_second", "accepted")


def status_text(plan_path: str | Path) -> str:
    _, summary = derive(plan_path)
    lines = []
    totals = {state: 0 for state in STATE_ORDER}
    for item in summary:
        totals[item.state] += 1
    lines.append("  ".join(f"{state}: {totals[state]}" for state in STATE_ORDER))
    for sheet_id in dict.fromkeys(item.sheet_id for item in summary):
        crops = [item for item in summary if item.sheet_id == sheet_id]
        lines.append(f"{sheet_id}: " + ", ".join(f"{item.crop_id[-7:]} {item.state}" for item in crops))
    for item in summary:
        if item.state == "redraw":
            lines.append(f"redraw {item.crop_id}:")
            for problem in item.problems:
                note = f" - {problem['note']}" if problem.get("note") else ""
                lines.append(f"  ({problem['x']:.0f}, {problem['y']:.0f}) {problem['reason']} by {problem['by']}{note}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Site.


def site_data(plan_path: str | Path) -> dict[str, Any]:
    """Everything the review page needs, minus the crop images."""

    plan_path = Path(plan_path).resolve()
    root = plan_path.parent
    plan = read_json(plan_path)
    _, summary = derive(plan_path)
    states = {item.crop_id: item.state for item in summary}
    sheets = []
    for sheet in plan["sheets"]:
        crops = []
        for crop in sheet["crops"]:
            if states[crop["id"]] in ("accepted", "redraw"):
                continue
            reference = read_json(root / crop["ordered_reference"])
            points = reference["paths"][0]["points"]
            width, height = crop_size(crop)
            crops.append({
                "id": crop["id"],
                "stratum": crop["difficulty_stratum"],
                "description": (reference.get("metadata") or {}).get("target_description") or crop.get("notes") or "",
                "image": f"crops/{crop['id']}.png",
                "width": width,
                "height": height,
                "points": points,
                "line_sha256": line_sha256(points),
            })
        if crops:
            sheets.append({
                "id": sheet["id"],
                "title": sheet["source"]["title"],
                "detail": sheet["source"]["date_or_sheet"],
                "crops": crops,
            })
    build = sha256_bytes(json.dumps(sheets, sort_keys=True).encode("utf-8"))[:16]
    return {
        "schema_version": SITE_DATA_SCHEMA_VERSION,
        "submission_schema_version": SUBMISSION_SCHEMA_VERSION,
        "dataset_id": plan["dataset_id"],
        "build": build,
        "reasons": list(PROBLEM_REASONS),
        "sheets": sheets,
    }


def build_site(plan_path: str | Path, out_dir: str | Path) -> Path:
    """Write the static review page, its data and the crop images to ``out_dir``."""

    plan_path = Path(plan_path).resolve()
    validate_public_dataset_plan(plan_path)
    root = plan_path.parent
    out = Path(out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise ReviewError(f"{out} is not empty")
    data = site_data(plan_path)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    for sheet in data["sheets"]:
        for crop in sheet["crops"]:
            shutil.copyfile(root / "images" / f"{crop['id']}.png", out / crop["image"])
    shutil.copyfile(SITE_TEMPLATE, out / "index.html")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (out / "data.js").write_text(f"window.REVIEW_DATA = {payload};\n", encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return out / "index.html"


# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    usage = (
        "usage: python3 -m benchmarks.review_verdicts site PLAN OUT_DIR\n"
        "       python3 -m benchmarks.review_verdicts import PLAN SUBMISSION.json [...]\n"
        "       python3 -m benchmarks.review_verdicts status PLAN"
    )
    try:
        if len(args) == 3 and args[0] == "site":
            print(build_site(args[1], args[2]))
        elif len(args) >= 3 and args[0] == "import":
            stored, changed = import_submissions(args[1], args[2:])
            print(f"stored {len(stored)} new submission(s); updated {len(changed)} crop(s)")
            print(status_text(args[1]))
        elif len(args) == 2 and args[0] == "status":
            print(status_text(args[1]))
        else:
            print(usage, file=sys.stderr)
            return 2
    except (ReviewError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
