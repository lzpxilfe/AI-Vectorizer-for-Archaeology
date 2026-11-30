"""QGIS redraw kits for the public benchmark plan (no QGIS needed)."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest

from benchmarks.public_dataset import validate_public_dataset_plan
from benchmarks.review_kit import (
    LINE_TABLE,
    PROBLEM_TABLE,
    ReviewKitError,
    export_kit,
    gpkg_geometry,
    import_kit,
    read_gpkg_line,
    to_map,
)
from benchmarks.review_verdicts import derive, import_submissions
from tests.test_benchmark_review_verdicts import TEMPLATE_DIR, copy_plan, crop_record, current_hash


SHEET = "hold-03"
WHEN = datetime(2026, 11, 30, 1, 2, 3, tzinfo=timezone.utc)


def set_field(gpkg: Path, crop_id: str, **values) -> None:
    connection = sqlite3.connect(gpkg)
    try:
        for name, value in values.items():
            connection.execute(f"UPDATE {LINE_TABLE} SET {name} = ? WHERE crop_id = ?", (value, crop_id))
        connection.commit()
    finally:
        connection.close()


def line_of(gpkg: Path, crop_id: str) -> list:
    connection = sqlite3.connect(gpkg)
    try:
        (blob,) = connection.execute(f"SELECT geom FROM {LINE_TABLE} WHERE crop_id = ?", (crop_id,)).fetchone()
    finally:
        connection.close()
    return read_gpkg_line(blob)


def set_line(gpkg: Path, crop_id: str, points) -> None:
    set_field(gpkg, crop_id, geom=gpkg_geometry("LINESTRING", points))


class RedrawKitTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.plan = copy_plan(self.root / "plan")
        self.crop_ids = [f"{SHEET}-crop-{n:02d}" for n in range(1, 7)]

    def tearDown(self):
        self.folder.cleanup()

    def export(self, name="kits"):
        return export_kit(self.plan, SHEET, self.root / name, now=WHEN, qgis_project=False)

    def reject(self, crop_id):
        path = self.root / f"no-{crop_id}.json"
        path.write_text(json.dumps({
            "schema_version": "archaeotrace-review-verdicts/1",
            "dataset_id": json.loads(self.plan.read_text(encoding="utf-8"))["dataset_id"],
            "site_build": "test",
            "reviewer": {"name": "Kim A", "orcid": None, "public_name_consent": True},
            "submitted_at": "2026-12-01T09:00:00Z",
            "verdicts": [{"crop_id": crop_id, "line_sha256": current_hash(self.plan, crop_id), "verdict": "no",
                          "problems": [{"x": 200, "y": 210, "reason": "other_line"}]}],
        }), encoding="utf-8")
        import_submissions(self.plan, [path])

    def test_export_places_lines_and_reported_problems_in_sheet_pixels(self):
        self.reject(self.crop_ids[0])
        gpkg = self.export()
        kit = gpkg.parent
        self.assertEqual(sorted(p.name for p in (kit / "crops").glob("*.png")),
                         [f"{c}.png" for c in self.crop_ids])
        crop = crop_record(self.plan, self.crop_ids[0])
        reference = json.loads((self.plan.parent / crop["ordered_reference"]).read_text(encoding="utf-8"))
        self.assertEqual(line_of(gpkg, self.crop_ids[0]), [to_map(crop, p) for p in reference["paths"][0]["points"]])
        x0, y0 = crop["source_crop_xywh"][:2]
        self.assertEqual((kit / "crops" / f"{self.crop_ids[0]}.pgw").read_text().split(),
                         ["1", "0", "0", "-1", str(x0), str(-y0)])
        connection = sqlite3.connect(gpkg)
        try:
            self.assertEqual(connection.execute("PRAGMA application_id").fetchone()[0], 1196444487)
            problems = connection.execute(f"SELECT crop_id, reason, reported_by FROM {PROBLEM_TABLE}").fetchall()
            states = dict(connection.execute(f"SELECT crop_id, review_state FROM {LINE_TABLE}").fetchall())
        finally:
            connection.close()
        self.assertEqual(problems, [(self.crop_ids[0], "other_line", "Kim A")])
        self.assertEqual(states[self.crop_ids[0]], "redraw")
        self.assertEqual(states[self.crop_ids[1]], "needs_first")

    def test_kit_without_reported_problems_still_exports(self):
        gpkg = self.export()
        connection = sqlite3.connect(gpkg)
        try:
            self.assertEqual(connection.execute(f"SELECT count(*) FROM {PROBLEM_TABLE}").fetchone()[0], 0)
        finally:
            connection.close()

    def test_unchanged_kit_changes_nothing(self):
        before = self.plan.read_bytes()
        report = import_kit(self.plan, self.export(), now=WHEN)
        self.assertEqual(report.redrawn, ())
        self.assertEqual(self.plan.read_bytes(), before)

    def test_redrawn_line_updates_prompt_and_loses_its_verdicts(self):
        crop_id = self.crop_ids[1]
        self.reject(crop_id)
        gpkg = self.export()
        points = line_of(gpkg, crop_id)
        points[2] = (points[2][0] + 1.234, points[2][1])
        set_line(gpkg, crop_id, points)
        set_field(gpkg, crop_id, redraw_note="moved one vertex onto the ink")

        report = import_kit(self.plan, gpkg, now=WHEN)

        self.assertEqual(report.redrawn, (crop_id,))
        validate_public_dataset_plan(self.plan)
        crop = crop_record(self.plan, crop_id)
        reference = json.loads((self.plan.parent / crop["ordered_reference"]).read_text(encoding="utf-8"))
        line = reference["paths"][0]["points"]
        self.assertEqual(line[0], crop["prompt"]["start_xy"])
        self.assertEqual(line[-1], crop["prompt"]["end_xy"])
        self.assertAlmostEqual(line[2][0], round(points[2][0] - crop["source_crop_xywh"][0], 1))
        self.assertEqual(reference["metadata"]["revision_history"][-1]["note"], "moved one vertex onto the ink")
        self.assertEqual(crop["annotation"]["review_status"], "unreviewed")
        states = {item.crop_id: item.state for item in derive(self.plan)[1]}
        self.assertEqual(states[crop_id], "needs_first")
        original = json.loads((TEMPLATE_DIR / crop["ordered_reference"]).read_text(encoding="utf-8"))
        self.assertNotIn("revision_history", original["metadata"])

    def test_bad_kits_are_refused_without_changes(self):
        def delete(gpkg, crop_id):
            connection = sqlite3.connect(gpkg)
            connection.execute(f"DELETE FROM {LINE_TABLE} WHERE crop_id = ?", (crop_id,))
            connection.commit()
            connection.close()

        def duplicate(gpkg, crop_id):
            connection = sqlite3.connect(gpkg)
            connection.execute(f"INSERT INTO {LINE_TABLE} (geom, crop_id) SELECT geom, crop_id FROM {LINE_TABLE} "
                               "WHERE crop_id = ?", (crop_id,))
            connection.commit()
            connection.close()

        first = self.crop_ids[0]
        cases = {
            "outside the 512 x 512 crop": lambda g: set_line(g, first, [(p[0] - 600, p[1]) for p in line_of(g, first)]),
            "lost the lines": lambda g: delete(g, self.crop_ids[2]),
            "more than one line": lambda g: duplicate(g, first),
            "must be open": lambda g: set_line(g, first, [*line_of(g, first), line_of(g, first)[0]]),
            "two distinct vertices": lambda g: set_line(g, first, [line_of(g, first)[0]] * 2),
        }
        before = self.plan.read_bytes()
        for index, (message, mutate) in enumerate(cases.items()):
            with self.subTest(message):
                gpkg = self.export(f"bad{index}")
                mutate(gpkg)
                with self.assertRaisesRegex(ReviewKitError, message):
                    import_kit(self.plan, gpkg, now=WHEN)
                self.assertEqual(self.plan.read_bytes(), before)

    def test_stale_kit_is_refused(self):
        first = self.export("first")
        second = self.export("second")
        crop_id = self.crop_ids[0]
        set_line(first, crop_id, line_of(first, crop_id)[1:])
        import_kit(self.plan, first, now=WHEN)
        set_line(second, crop_id, line_of(second, crop_id)[:-1])
        with self.assertRaisesRegex(ReviewKitError, "export a new kit"):
            import_kit(self.plan, second, now=WHEN)

    def test_geometry_reader_accepts_iso_z_and_multi_part_lines(self):
        header = b"GP" + bytes([0, 0b00000001]) + struct.pack("<i", -1)
        line_z = struct.pack("<BII", 1, 1002, 2) + struct.pack("<6d", 1, 2, 0, 3, 4, 0)
        self.assertEqual(read_gpkg_line(header + line_z), [(1, 2), (3, 4)])
        multi = struct.pack("<BII", 1, 5, 1) + struct.pack("<BII", 1, 2, 2) + struct.pack("<4d", 1, 2, 3, 4)
        self.assertEqual(read_gpkg_line(header + multi), [(1, 2), (3, 4)])
        with self.assertRaisesRegex(ReviewKitError, "single line"):
            read_gpkg_line(header + struct.pack("<BII", 1, 5, 2))


if __name__ == "__main__":
    unittest.main()
