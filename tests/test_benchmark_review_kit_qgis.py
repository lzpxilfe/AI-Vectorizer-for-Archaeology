"""Real-QGIS check of the redraw kit: project, edit form, QGIS-written lines."""

import gc
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest


HAS_QGIS = importlib.util.find_spec("qgis") is not None
if not HAS_QGIS and os.environ.get("ARCHAEOTRACE_REQUIRE_QGIS") == "1":
    raise RuntimeError("QGIS bindings are required for this job")


@unittest.skipUnless(HAS_QGIS, "native QGIS unavailable")
class RedrawKitQgisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qgis.core import QgsApplication
        cls.owned = QgsApplication.instance() is None
        cls.application = QgsApplication.instance() or QgsApplication([], False)
        if cls.owned:
            cls.application.initQgis()

    @classmethod
    def tearDownClass(cls):
        gc.collect()
        if cls.owned:
            cls.application.exitQgis()

    def test_lines_edited_in_qgis_flow_back_into_the_plan(self):
        from qgis.core import QgsProject, QgsVectorLayer
        from benchmarks.review_kit import export_kit, import_kit
        from tests.test_benchmark_review_kit import SHEET, WHEN
        from tests.test_benchmark_review_verdicts import copy_plan, crop_record

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = copy_plan(root / "plan")
            gpkg = export_kit(plan, SHEET, root / "kits", now=WHEN, qgis_project=True)
            project_path = gpkg.with_suffix(".qgz")
            self.assertTrue(project_path.is_file())
            self.assertEqual(list((gpkg.parent / "crops").glob("*.aux.xml")), [])

            project = QgsProject()
            self.assertTrue(project.read(str(project_path)))
            layers = {layer.name(): layer for layer in project.mapLayers().values()}
            self.assertTrue(all(layer.isValid() for layer in layers.values()))
            self.assertEqual(len([n for n in layers if n.startswith(f"{SHEET}-crop-")]), 6)
            for name in ("original_lines", "prompt_points", "crop_footprints", "reported_problems", "kit_info"):
                self.assertTrue(layers[name].readOnly(), name)
            lines = layers["lines"]
            self.assertIsInstance(lines, QgsVectorLayer)
            self.assertEqual(lines.featureCount(), 6)
            form = lines.editFormConfig()
            editable = [f.name() for i, f in enumerate(lines.fields()) if not form.readOnly(i)]
            self.assertEqual(editable, ["redraw_note"])
            self.assertFalse(project.viewSettings().defaultViewExtent().isEmpty())

            crop_id = f"{SHEET}-crop-02"
            self.assertTrue(lines.startEditing())
            for feature in lines.getFeatures():
                if feature["crop_id"] == crop_id:
                    geometry = feature.geometry()
                    vertex = geometry.vertexAt(3)
                    self.assertTrue(geometry.moveVertex(vertex.x() + 1.37, vertex.y(), 3))
                    self.assertTrue(lines.changeGeometry(feature.id(), geometry))
                    lines.changeAttributeValue(feature.id(), lines.fields().indexOf("redraw_note"), "nudged")
            self.assertTrue(lines.commitChanges(), lines.commitErrors())
            project.clear()
            del lines, layers, project
            gc.collect()

            report = import_kit(plan, gpkg, now=WHEN)
            self.assertEqual(report.redrawn, (crop_id,))
            crop = crop_record(plan, crop_id)
            reference = json.loads((plan.parent / crop["ordered_reference"]).read_text(encoding="utf-8"))
            self.assertEqual(reference["paths"][0]["points"][0], crop["prompt"]["start_xy"])
            self.assertEqual(reference["metadata"]["revision_history"][-1]["note"], "nudged")


if __name__ == "__main__":
    unittest.main()
