"""Review and adjudication kits for the public benchmark plan (no QGIS needed)."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

from benchmarks.public_dataset import validate_public_dataset_plan
from benchmarks.review_kit import (
    ACCEPTED_STATUS,
    DRAFT_STATUS,
    LINE_TABLE,
    ReviewKitError,
    export_kit,
    gpkg_geometry,
    import_kit,
    read_gpkg_line,
    to_map,
)

try:
    import PIL  # noqa: F401
except ImportError:  # pragma: no cover - dependency-free environment
    PIL = None


TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "benchmarks/data/public-8x6-template"
SHEET = "hold-03"
WHEN = datetime(2026, 11, 30, 1, 2, 3, tzinfo=timezone.utc)


def _copy_plan(target: Path) -> Path:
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
        ignore=shutil.ignore_patterns("references", "dataset-plan.json", "review-log"),
    )
    shutil.copytree(TEMPLATE_DIR / "references", target / "references")
    shutil.copy2(TEMPLATE_DIR / "dataset-plan.json", target / "dataset-plan.json")
    return target / "dataset-plan.json"


def _crop(plan_path: Path, crop_id: str) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    return next(c for s in plan["sheets"] for c in s["crops"] if c["id"] == crop_id)


def _set(gpkg: Path, crop_id: str, **values) -> None:
    connection = sqlite3.connect(gpkg)
    try:
        for name, value in values.items():
            connection.execute(f"UPDATE {LINE_TABLE} SET {name} = ? WHERE crop_id = ?", (value, crop_id))
        connection.commit()
    finally:
        connection.close()


def _line(gpkg: Path, crop_id: str) -> list:
    connection = sqlite3.connect(gpkg)
    try:
        (blob,) = connection.execute(f"SELECT geom FROM {LINE_TABLE} WHERE crop_id = ?", (crop_id,)).fetchone()
    finally:
        connection.close()
    return read_gpkg_line(blob)


def _set_line(gpkg: Path, crop_id: str, points) -> None:
    _set(gpkg, crop_id, geom=gpkg_geometry("LINESTRING", points))


class ReviewKitTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.plan = _copy_plan(self.root / "plan")
        self.crop_ids = [f"{SHEET}-crop-{n:02d}" for n in range(1, 7)]

    def tearDown(self):
        self.folder.cleanup()

    def export(self, stage, name="kits"):
        return export_kit(self.plan, SHEET, stage, self.root / name, now=WHEN, qgis_project=False)

    def approve_all(self, gpkg, reviewer="Reviewer A"):
        for crop_id in self.crop_ids:
            _set(gpkg, crop_id, reviewer_id=reviewer, review_status="approved")

    def test_export_places_lines_in_sheet_pixels_and_keeps_the_template_untouched(self):
        before = (TEMPLATE_DIR / "dataset-plan.json").read_bytes()
        gpkg = self.export("review")
        kit = gpkg.parent
        self.assertEqual(sorted(p.name for p in (kit / "crops").glob("*.png")),
                         [f"{c}.png" for c in self.crop_ids])
        self.assertIn("reviewer_id", (kit / "README.txt").read_text(encoding="utf-8"))
        crop = _crop(self.plan, self.crop_ids[0])
        reference = json.loads((self.plan.parent / crop["ordered_reference"]).read_text(encoding="utf-8"))
        expected = [to_map(crop, p) for p in reference["paths"][0]["points"]]
        self.assertEqual(_line(gpkg, self.crop_ids[0]), expected)
        x0, y0 = crop["source_crop_xywh"][:2]
        self.assertEqual((kit / "crops" / f"{self.crop_ids[0]}.pgw").read_text().split(),
                         ["1", "0", "0", "-1", str(x0), str(-y0)])
        connection = sqlite3.connect(gpkg)
        try:
            self.assertEqual(connection.execute("PRAGMA application_id").fetchone()[0], 1196444487)
            tables = {row[0] for row in connection.execute("SELECT table_name FROM gpkg_geometry_columns")}
        finally:
            connection.close()
        self.assertEqual(tables, {"review_lines", "original_lines", "crop_footprints", "prompt_points"})
        self.assertEqual((TEMPLATE_DIR / "dataset-plan.json").read_bytes(), before)

    def test_unchanged_kit_changes_nothing(self):
        before = self.plan.read_bytes()
        report = import_kit(self.plan, self.export("review"), now=WHEN)
        self.assertEqual(report.changed_crops, ())
        self.assertEqual(self.plan.read_bytes(), before)
        self.assertFalse((self.plan.parent / "review-log").exists())

    def test_review_records_reviewer_and_edited_line(self):
        gpkg = self.export("review")
        self.approve_all(gpkg)
        edited = self.crop_ids[1]
        points = _line(gpkg, edited)
        points[2] = (points[2][0] + 1.234, points[2][1])
        _set_line(gpkg, edited, points)
        _set(gpkg, edited, review_note="moved one vertex onto the ink")

        report = import_kit(self.plan, gpkg, now=WHEN)

        self.assertEqual(report.changed_crops, tuple(self.crop_ids))
        self.assertEqual(report.edited_geometry, (edited,))
        validate_public_dataset_plan(self.plan)
        crop = _crop(self.plan, edited)
        self.assertEqual(crop["annotation"], {
            "reviewer_id": "Reviewer A", "review_status": "approved",
            "adjudicator_id": None, "adjudication_status": "pending",
        })
        reference = json.loads((self.plan.parent / crop["ordered_reference"]).read_text(encoding="utf-8"))
        line = reference["paths"][0]["points"]
        self.assertEqual(line[0], crop["prompt"]["start_xy"])
        self.assertEqual(line[-1], crop["prompt"]["end_xy"])
        self.assertAlmostEqual(line[2][0], round(points[2][0] - crop["source_crop_xywh"][0], 1))
        self.assertEqual(reference["metadata"]["annotation_status"], DRAFT_STATUS)
        self.assertEqual(reference["metadata"]["revision_history"][-1]["note"], "moved one vertex onto the ink")
        log = json.loads(report.log_path.read_text(encoding="utf-8"))
        self.assertEqual(log["events"][0]["stage"], "review")
        self.assertEqual(len(log["events"][0]["crops"]), 6)
        # The checked-in references were not touched through a shared inode.
        original = json.loads((TEMPLATE_DIR / crop["ordered_reference"]).read_text(encoding="utf-8"))
        self.assertNotIn("revision_history", original["metadata"])

    @unittest.skipIf(PIL is None, "Pillow is not installed")
    def test_reviewed_and_adjudicated_lines_pass_the_asset_verifier(self):
        from benchmarks.public_assets import verify_public_dataset_assets

        gpkg = self.export("review")
        self.approve_all(gpkg)
        import_kit(self.plan, gpkg, now=WHEN)
        adjudication = self.export("adjudication", "kits2")
        for crop_id in self.crop_ids:
            _set(adjudication, crop_id, adjudicator_id="Adjudicator B", adjudication_status="accepted")
        _set(adjudication, self.crop_ids[5], adjudication_status="rejected",
             adjudication_note="follows the bank, not the centre")

        report = import_kit(self.plan, adjudication, now=WHEN)

        self.assertEqual(len(report.changed_crops), 6)
        assets = verify_public_dataset_assets(self.plan, sheet_ids={SHEET})
        self.assertEqual(assets.verified_crop_count, 6)
        self.assertEqual(assets.draft_reference_count, 1)
        accepted = _crop(self.plan, self.crop_ids[0])
        reference = json.loads((self.plan.parent / accepted["ordered_reference"]).read_text(encoding="utf-8"))
        self.assertEqual(reference["metadata"]["annotation_status"], ACCEPTED_STATUS)
        rejected = _crop(self.plan, self.crop_ids[5])
        self.assertEqual(rejected["annotation"]["adjudication_status"], "rejected")
        self.assertFalse(validate_public_dataset_plan(self.plan).materialized)
        log = json.loads(report.log_path.read_text(encoding="utf-8"))
        self.assertEqual([e["stage"] for e in log["events"]], ["review", "adjudication"])

    def test_review_errors_are_reported_and_leave_the_plan_unchanged(self):
        cases = {
            "reviewer_id is required": lambda g: _set(g, self.crop_ids[0], review_status="approved"),
            "review_status must be one of": lambda g: _set(
                g, self.crop_ids[0], reviewer_id="A", review_status="ok"),
            "still unreviewed": lambda g: _set_line(
                g, self.crop_ids[0], [(p[0] + 0.5, p[1]) for p in _line(g, self.crop_ids[0])]),
            "outside the 512 x 512 crop": lambda g: (
                self.approve_all(g),
                _set_line(g, self.crop_ids[0], [(p[0] - 600, p[1]) for p in _line(g, self.crop_ids[0])]),
            ),
            "lost the lines": lambda g: self._delete(g, self.crop_ids[2]),
        }
        before = self.plan.read_bytes()
        for index, (message, mutate) in enumerate(cases.items()):
            with self.subTest(message):
                gpkg = self.export("review", f"bad{index}")
                mutate(gpkg)
                with self.assertRaisesRegex(ReviewKitError, message):
                    import_kit(self.plan, gpkg, now=WHEN)
                self.assertEqual(self.plan.read_bytes(), before)

    def _delete(self, gpkg, crop_id):
        connection = sqlite3.connect(gpkg)
        connection.execute(f"DELETE FROM {LINE_TABLE} WHERE crop_id = ?", (crop_id,))
        connection.commit()
        connection.close()

    def test_adjudication_rules(self):
        with self.assertRaisesRegex(ReviewKitError, "not been reviewed"):
            self.export("adjudication")
        gpkg = self.export("review")
        self.approve_all(gpkg)
        _set(gpkg, self.crop_ids[4], review_status="rejected")
        import_kit(self.plan, gpkg, now=WHEN)
        cases = {
            "different person": lambda g: _set(
                g, self.crop_ids[0], adjudicator_id="Reviewer A", adjudication_status="accepted"),
            "only a line the reviewer approved": lambda g: _set(
                g, self.crop_ids[4], adjudicator_id="B", adjudication_status="accepted"),
            "cannot be edited during adjudication": lambda g: _set_line(
                g, self.crop_ids[0], [(p[0], p[1] + 0.5) for p in _line(g, self.crop_ids[0])]),
            "read-only during adjudication": lambda g: _set(g, self.crop_ids[1], reviewer_id="Someone"),
            "adjudicator_id is required": lambda g: _set(g, self.crop_ids[1], adjudication_status="rejected"),
        }
        before = self.plan.read_bytes()
        for index, (message, mutate) in enumerate(cases.items()):
            with self.subTest(message):
                kit = self.export("adjudication", f"adj{index}")
                mutate(kit)
                with self.assertRaisesRegex(ReviewKitError, message):
                    import_kit(self.plan, kit, now=WHEN)
                self.assertEqual(self.plan.read_bytes(), before)

    def test_stale_kit_is_refused(self):
        first = self.export("review", "first")
        second = self.export("review", "second")
        self.approve_all(first)
        import_kit(self.plan, first, now=WHEN)
        self.approve_all(second, "Reviewer C")
        with self.assertRaisesRegex(ReviewKitError, "export a new kit"):
            import_kit(self.plan, second, now=WHEN)

    def test_new_review_reopens_adjudication(self):
        gpkg = self.export("review")
        self.approve_all(gpkg)
        import_kit(self.plan, gpkg, now=WHEN)
        adjudication = self.export("adjudication", "adj")
        _set(adjudication, self.crop_ids[0], adjudicator_id="B", adjudication_status="rejected")
        import_kit(self.plan, adjudication, now=WHEN)
        again = self.export("review", "again")
        points = _line(again, self.crop_ids[0])
        _set_line(again, self.crop_ids[0], points[1:])
        import_kit(self.plan, again, now=WHEN)
        crop = _crop(self.plan, self.crop_ids[0])
        self.assertEqual(crop["annotation"]["adjudication_status"], "pending")
        self.assertIsNone(crop["annotation"]["adjudicator_id"])
        other = _crop(self.plan, self.crop_ids[1])
        self.assertEqual(other["annotation"]["review_status"], "approved")

    def test_geometry_reader_accepts_iso_z_and_multi_part_lines(self):
        import struct

        header = b"GP" + bytes([0, 0b00000001]) + struct.pack("<i", -1)
        line_z = struct.pack("<BII", 1, 1002, 2) + struct.pack("<6d", 1, 2, 0, 3, 4, 0)
        self.assertEqual(read_gpkg_line(header + line_z), [(1, 2), (3, 4)])
        multi = struct.pack("<BII", 1, 5, 1) + struct.pack("<BII", 1, 2, 2) + struct.pack("<4d", 1, 2, 3, 4)
        self.assertEqual(read_gpkg_line(header + multi), [(1, 2), (3, 4)])
        two = struct.pack("<BII", 1, 5, 2)
        with self.assertRaisesRegex(ReviewKitError, "single line"):
            read_gpkg_line(header + two)


if __name__ == "__main__":
    unittest.main()
