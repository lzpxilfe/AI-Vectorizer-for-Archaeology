"""Real-QGIS check of the benchmark review kit: project, edit forms, QGIS-written lines."""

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
class ReviewKitQgisTests(unittest.TestCase):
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

    def test_reviewer_edits_in_qgis_flow_back_into_the_plan(self):
        from qgis.core import QgsProject, QgsVectorLayer
        from benchmarks.review_kit import export_kit, import_kit
        from tests.test_benchmark_review_kit import SHEET, WHEN, _copy_plan, _crop

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = _copy_plan(root / "plan")
            gpkg = export_kit(plan, SHEET, "review", root / "kits", now=WHEN, qgis_project=True)
            project_path = gpkg.with_suffix(".qgz")
            self.assertTrue(project_path.is_file())
            self.assertEqual(list((gpkg.parent / "crops").glob("*.aux.xml")), [])

            project = QgsProject()
            self.assertTrue(project.read(str(project_path)))
            layers = {layer.name(): layer for layer in project.mapLayers().values()}
            self.assertTrue(all(layer.isValid() for layer in layers.values()))
            self.assertEqual(len([n for n in layers if n.startswith(f"{SHEET}-crop-")]), 6)
            for name in ("original_lines", "prompt_points", "crop_footprints", "kit_info"):
                self.assertTrue(layers[name].readOnly(), name)
            lines = layers["review_lines"]
            self.assertIsInstance(lines, QgsVectorLayer)
            self.assertEqual(lines.featureCount(), 6)
            form = lines.editFormConfig()
            editable = [f.name() for i, f in enumerate(lines.fields()) if not form.readOnly(i)]
            self.assertEqual(editable, ["reviewer_id", "review_status", "review_note"])
            setup = lines.editorWidgetSetup(lines.fields().indexOf("review_status"))
            self.assertEqual(setup.type(), "ValueMap")
            self.assertFalse(project.viewSettings().defaultViewExtent().isEmpty())

            crop_id = f"{SHEET}-crop-02"
            self.assertTrue(lines.startEditing())
            for feature in lines.getFeatures():
                lines.changeAttributeValue(feature.id(), lines.fields().indexOf("reviewer_id"), "Reviewer A")
                lines.changeAttributeValue(feature.id(), lines.fields().indexOf("review_status"), "approved")
                if feature["crop_id"] == crop_id:
                    geometry = feature.geometry()
                    vertex = geometry.vertexAt(3)
                    self.assertTrue(geometry.moveVertex(vertex.x() + 1.37, vertex.y(), 3))
                    self.assertTrue(lines.changeGeometry(feature.id(), geometry))
            self.assertTrue(lines.commitChanges(), lines.commitErrors())
            project.clear()
            del lines, layers, project
            gc.collect()

            report = import_kit(plan, gpkg, now=WHEN)
            self.assertEqual(report.edited_geometry, (crop_id,))
            crop = _crop(plan, crop_id)
            reference = json.loads((plan.parent / crop["ordered_reference"]).read_text(encoding="utf-8"))
            self.assertEqual(crop["annotation"]["reviewer_id"], "Reviewer A")
            self.assertEqual(reference["paths"][0]["points"][0], crop["prompt"]["start_xy"])

            adjudication = export_kit(plan, SHEET, "adjudication", root / "kits", now=WHEN, qgis_project=True)
            project = QgsProject()
            self.assertTrue(project.read(str(adjudication.with_suffix(".qgz"))))
            lines = project.mapLayersByName("review_lines")[0]
            form = lines.editFormConfig()
            editable = [f.name() for i, f in enumerate(lines.fields()) if not form.readOnly(i)]
            self.assertEqual(editable, ["adjudicator_id", "adjudication_status", "adjudication_note"])
            project.clear()
            del lines, project
            gc.collect()


if __name__ == "__main__":
    unittest.main()
