"""Yes/no verdicts on the public benchmark lines (no QGIS needed)."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from benchmarks.public_dataset import validate_public_dataset_plan
from benchmarks.review_verdicts import (
    ACCEPTED_STATUS,
    DRAFT_STATUS,
    SUBMISSION_DIR,
    ReviewError,
    apply,
    build_site,
    derive,
    import_submissions,
    line_sha256,
    parse_submission,
    site_data,
    status_text,
)

try:
    import PIL  # noqa: F401
except ImportError:  # pragma: no cover - dependency-free environment
    PIL = None


TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "benchmarks/data/public-8x6-template"
SITE_TEMPLATE = Path(__file__).resolve().parents[1] / "benchmarks/review_site/index.html"


def copy_plan(target: Path) -> Path:
    """Copy the template; large immutable files are hard links, never rewritten."""

    def link_or_copy(source, destination):
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    shutil.copytree(
        TEMPLATE_DIR,
        target,
        copy_function=link_or_copy,
        ignore=shutil.ignore_patterns("references", "dataset-plan.json", "review"),
    )
    shutil.copytree(TEMPLATE_DIR / "references", target / "references")
    shutil.copy2(TEMPLATE_DIR / "dataset-plan.json", target / "dataset-plan.json")
    return target / "dataset-plan.json"


def crop_record(plan_path: Path, crop_id: str) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    return next(c for s in plan["sheets"] for c in s["crops"] if c["id"] == crop_id)


def current_hash(plan_path: Path, crop_id: str) -> str:
    crop = crop_record(plan_path, crop_id)
    reference = json.loads((plan_path.parent / crop["ordered_reference"]).read_text(encoding="utf-8"))
    return line_sha256(reference["paths"][0]["points"])


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.plan = copy_plan(self.root / "plan")
        self.dataset_id = json.loads(self.plan.read_text(encoding="utf-8"))["dataset_id"]
        self.count = 0

    def tearDown(self):
        self.folder.cleanup()

    def submission(self, name, verdicts, *, when="2026-12-01T09:00:00Z", orcid=None, **overrides):
        value = {
            "schema_version": "archaeotrace-review-verdicts/1",
            "dataset_id": self.dataset_id,
            "site_build": "test",
            "reviewer": {"name": name, "orcid": orcid, "public_name_consent": True},
            "submitted_at": when,
            "verdicts": verdicts,
        }
        value.update(overrides)
        self.count += 1
        path = self.root / f"submission-{self.count}.json"
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        return path

    def yes(self, crop_id, **extra):
        return {"crop_id": crop_id, "line_sha256": current_hash(self.plan, crop_id), "verdict": "yes", **extra}

    def no(self, crop_id, reason="other_line", note=None):
        item = {"crop_id": crop_id, "line_sha256": current_hash(self.plan, crop_id), "verdict": "no",
                "problems": [{"x": 100, "y": 120.5, "reason": reason}]}
        if note:
            item["note"] = note
        return item

    def states(self):
        return {item.crop_id: item.state for item in derive(self.plan)[1]}

    def test_two_independent_yes_accept_a_line(self):
        crop_id = "hold-03-crop-01"
        stored, changed = import_submissions(self.plan, [self.submission("Kim A", [self.yes(crop_id, seconds=42)])])
        self.assertEqual(len(stored), 1)
        self.assertEqual(changed, [crop_id])
        self.assertEqual(crop_record(self.plan, crop_id)["annotation"], {
            "reviewer_id": "Kim A", "review_status": "approved",
            "adjudicator_id": None, "adjudication_status": "pending",
        })
        self.assertEqual(self.states()[crop_id], "needs_second")

        import_submissions(self.plan, [self.submission(
            "Lee B", [self.yes(crop_id)], when="2026-12-02T09:00:00Z", orcid="0000-0002-1825-0097")])
        crop = crop_record(self.plan, crop_id)
        self.assertEqual(crop["annotation"], {
            "reviewer_id": "Kim A", "review_status": "approved",
            "adjudicator_id": "Lee B (ORCID 0000-0002-1825-0097)", "adjudication_status": "accepted",
        })
        reference = json.loads((self.plan.parent / crop["ordered_reference"]).read_text(encoding="utf-8"))
        self.assertEqual(reference["metadata"]["annotation_status"], ACCEPTED_STATUS)
        self.assertEqual(self.states()[crop_id], "accepted")
        validate_public_dataset_plan(self.plan)
        # The accepted line is no longer offered on the review page.
        offered = {c["id"] for s in site_data(self.plan)["sheets"] for c in s["crops"]}
        self.assertNotIn(crop_id, offered)
        self.assertEqual(len(offered), 47)
        # The checked-in reference was not touched through a shared inode.
        original = json.loads((TEMPLATE_DIR / crop["ordered_reference"]).read_text(encoding="utf-8"))
        self.assertEqual(original["metadata"]["annotation_status"], DRAFT_STATUS)

    def test_any_no_sends_the_line_to_redraw(self):
        crop_id = "cal-02-crop-03"
        import_submissions(self.plan, [
            self.submission("Kim A", [self.yes(crop_id)]),
            self.submission("Lee B", [self.no(crop_id, "other", "follows the bank")], when="2026-12-02T09:00:00Z"),
        ])
        crop = crop_record(self.plan, crop_id)
        self.assertEqual(crop["annotation"]["adjudication_status"], "rejected")
        self.assertEqual(self.states()[crop_id], "redraw")
        self.assertIn("follows the bank", status_text(self.plan))

    def test_same_person_counts_once_and_latest_answer_wins(self):
        crop_id = "cal-03-crop-02"
        import_submissions(self.plan, [
            self.submission("Kim  A", [self.no(crop_id)]),
            self.submission("kim a", [self.yes(crop_id)], when="2026-12-03T09:00:00Z"),
        ])
        annotation = crop_record(self.plan, crop_id)["annotation"]
        self.assertEqual(annotation["review_status"], "approved")
        self.assertIsNone(annotation["adjudicator_id"])
        self.assertEqual(self.states()[crop_id], "needs_second")

    def test_verdicts_on_an_old_geometry_do_not_count(self):
        crop_id = "cal-04-crop-01"
        stale = self.yes(crop_id)
        stale["line_sha256"] = "0" * 64
        import_submissions(self.plan, [self.submission("Kim A", [stale]), self.submission("Lee B", [stale])])
        self.assertEqual(self.states()[crop_id], "needs_first")
        self.assertEqual(crop_record(self.plan, crop_id)["annotation"]["review_status"], "unreviewed")
        summary = {item.crop_id: item for item in derive(self.plan)[1]}
        self.assertEqual(summary[crop_id].stale_verdicts, 2)

    def test_import_is_idempotent_and_stores_files_verbatim(self):
        path = self.submission("Kim A", [self.yes("hold-01-crop-01")])
        import_submissions(self.plan, [path])
        before = self.plan.read_bytes()
        stored, changed = import_submissions(self.plan, [path])
        self.assertEqual((stored, changed), ([], []))
        self.assertEqual(self.plan.read_bytes(), before)
        files = list((self.plan.parent / SUBMISSION_DIR).glob("*.json"))
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].read_bytes(), path.read_bytes())
        self.assertEqual(apply(self.plan), [])

    def test_edited_stored_submission_is_refused(self):
        import_submissions(self.plan, [self.submission("Kim A", [self.yes("hold-01-crop-01")])])
        stored = next((self.plan.parent / SUBMISSION_DIR).glob("*.json"))
        stored.write_text(stored.read_text(encoding="utf-8").replace("Kim A", "Kim B"), encoding="utf-8")
        with self.assertRaisesRegex(ReviewError, "must not be edited"):
            derive(self.plan)

    def test_bad_submissions_are_refused_without_changes(self):
        crop_id = "hold-02-crop-01"
        plan = json.loads(self.plan.read_text(encoding="utf-8"))
        cases = {
            "did not agree": dict(reviewer={"name": "A", "orcid": None, "public_name_consent": False}),
            "reviewer.name is required": dict(reviewer={"name": " ", "orcid": None, "public_name_consent": True}),
            "orcid must look like": dict(reviewer={"name": "A", "orcid": "12345", "public_name_consent": True}),
            "different dataset": dict(dataset_id="other"),
            "submitted_at must be": dict(submitted_at="yesterday"),
            "unknown crop": dict(verdicts=[{**self.yes(crop_id), "crop_id": "nope"}]),
            "appears twice": dict(verdicts=[self.yes(crop_id), self.yes(crop_id)]),
            "needs at least one marked problem": dict(
                verdicts=[{"crop_id": crop_id, "line_sha256": "a" * 64, "verdict": "no"}]),
            "cannot list problems": dict(verdicts=[{**self.yes(crop_id), "problems": self.no(crop_id)["problems"]}]),
            "outside the crop": dict(verdicts=[
                {**self.no(crop_id), "problems": [{"x": 600, "y": 1, "reason": "off_ink"}]}]),
            "reason must be one of": dict(verdicts=[
                {**self.no(crop_id), "problems": [{"x": 6, "y": 1, "reason": "x"}]}]),
            "needs a note": dict(verdicts=[self.no(crop_id, "other")]),
            "unknown fields": dict(verdicts=[{**self.yes(crop_id), "score": 3}]),
            "has no verdicts": dict(verdicts=[]),
        }
        before = self.plan.read_bytes()
        for message, override in cases.items():
            with self.subTest(message):
                override = dict(override)
                path = self.submission("A", override.pop("verdicts", [self.yes(crop_id)]), **override)
                with self.assertRaisesRegex(ReviewError, message):
                    parse_submission(path.read_bytes(), plan)
                with self.assertRaises(ReviewError):
                    import_submissions(self.plan, [path])
                self.assertEqual(self.plan.read_bytes(), before)
                self.assertFalse((self.plan.parent / SUBMISSION_DIR).exists() and any(
                    (self.plan.parent / SUBMISSION_DIR).iterdir()))

    def test_site_is_built_from_the_plan(self):
        out = self.root / "site"
        index = build_site(self.plan, out)
        self.assertEqual(index.read_bytes(), SITE_TEMPLATE.read_bytes())
        script = (out / "data.js").read_text(encoding="utf-8")
        self.assertTrue(script.startswith("window.REVIEW_DATA = "))
        data = json.loads(script[len("window.REVIEW_DATA = "):].rstrip().rstrip(";"))
        crops = [c for s in data["sheets"] for c in s["crops"]]
        self.assertEqual(len(crops), 48)
        for crop in crops:
            self.assertTrue((out / crop["image"]).is_file())
            self.assertEqual(crop["line_sha256"], current_hash(self.plan, crop["id"]))
            self.assertEqual(crop["line_sha256"], line_sha256(crop["points"]))
        self.assertEqual(data["reasons"], ["other_line", "off_ink", "wrong_line", "ends", "other"])
        with self.assertRaisesRegex(ReviewError, "not empty"):
            build_site(self.plan, out)

    def test_page_reads_every_field_it_needs(self):
        page = SITE_TEMPLATE.read_text(encoding="utf-8")
        for needle in ("D.submission_schema_version", "D.dataset_id", "D.build", "crop.line_sha256",
                       "public_name_consent", "submitted_at", "D.reasons", '<script src="data.js">'):
            self.assertIn(needle, page)
        self.assertNotIn("http://", page.replace("http://www.w3.org", ""))

    @unittest.skipIf(PIL is None, "Pillow is not installed")
    def test_accepted_lines_pass_the_asset_verifier(self):
        from benchmarks.public_assets import verify_public_dataset_assets

        sheet = [f"hold-04-crop-{n:02d}" for n in range(1, 7)]
        import_submissions(self.plan, [
            self.submission("Kim A", [self.yes(c) for c in sheet]),
            self.submission("Lee B", [self.yes(c) for c in sheet[:5]] + [self.no(sheet[5])],
                            when="2026-12-02T09:00:00Z"),
        ])
        report = verify_public_dataset_assets(self.plan, sheet_ids={"hold-04"})
        self.assertEqual(report.draft_reference_count, 1)
        self.assertFalse(validate_public_dataset_plan(self.plan).materialized)


if __name__ == "__main__":
    unittest.main()
