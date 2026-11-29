"""QGIS review kits for the public 8-sheet / 48-crop benchmark plan.

A kit carries one sheet's six crops to a reviewer or an adjudicator, and
carries their decisions back into the plan. It is kept out of the plugin:
nothing here is imported by ArchaeoTrace itself.

Workflow (one sheet at a time)::

    python3 -m benchmarks.review_kit export PLAN SHEET review OUT_DIR
    #   reviewer edits the lines in QGIS, sets reviewer_id / review_status
    python3 -m benchmarks.review_kit import PLAN KIT.gpkg

    python3 -m benchmarks.review_kit export PLAN SHEET adjudication OUT_DIR
    #   a different person accepts or rejects each reviewed line
    python3 -m benchmarks.review_kit import PLAN KIT.gpkg

The GeoPackage is written and read with the standard library alone, so the
import step needs neither QGIS nor GDAL. Export also writes a QGIS project
next to it when the QGIS Python bindings are importable.

Map coordinates of a kit are the sheet's source-raster pixels with the y axis
flipped (``X = x0 + x``, ``Y = -(y0 + y)``), so neighbouring crops of a sheet
sit where they are on the sheet and a pixel centre falls on whole numbers,
as in the ``pixel_xy`` reference convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from .public_dataset import validate_public_dataset_plan


KIT_SCHEMA_VERSION = "archaeotrace-review-kit/1"
REVIEW_LOG_SCHEMA_VERSION = "archaeotrace-review-log/1"
STAGES = ("review", "adjudication")
REVIEW_STATUSES = ("unreviewed", "approved", "rejected")
ADJUDICATION_STATUSES = ("pending", "accepted", "rejected")
LINE_TABLE = "review_lines"
ORIGINAL_TABLE = "original_lines"
CROP_TABLE = "crop_footprints"
PROMPT_TABLE = "prompt_points"
INFO_TABLE = "kit_info"
UNDEFINED_SRS = -1
PREVIOUS_POINT_DISTANCE = 15.0
COORDINATE_DECIMALS = 1
DRAFT_STATUS = "draft_unreviewed"
ACCEPTED_STATUS = "adjudicated_accepted"
DRAFT_USE = "forbidden until independent review and adjudication"
ACCEPTED_USE = "allowed once every crop of the plan is independently accepted"


class ReviewKitError(ValueError):
    """Raised when a kit cannot be exported or imported safely."""


@dataclass(frozen=True)
class ImportReport:
    sheet_id: str
    stage: str
    changed_crops: tuple[str, ...]
    edited_geometry: tuple[str, ...]
    log_path: Path


# ---------------------------------------------------------------------------
# GeoPackage: the small subset this kit needs (points, lines and polygons in
# an undefined cartesian SRS, plus one attribute table).

_SRS_ROWS = (
    ("Undefined cartesian SRS", -1, "NONE", -1, "undefined",
     "undefined cartesian coordinate reference system"),
    ("Undefined geographic SRS", 0, "NONE", 0, "undefined",
     "undefined geographic coordinate reference system"),
    ("WGS 84 geodetic", 4326, "EPSG", 4326,
     'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
     'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,'
     'AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,'
     'AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]]',
     "longitude/latitude coordinates in decimal degrees on the WGS 84 spheroid"),
)
_WKB_TYPES = {"POINT": 1, "LINESTRING": 2, "POLYGON": 3}
_ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def _wkb(kind: str, coordinates: Any) -> bytes:
    head = struct.pack("<BI", 1, _WKB_TYPES[kind])
    if kind == "POINT":
        return head + struct.pack("<2d", *coordinates)
    if kind == "LINESTRING":
        flat = [value for point in coordinates for value in point]
        return head + struct.pack(f"<I{len(flat)}d", len(coordinates), *flat)
    body = struct.pack("<I", len(coordinates))
    for ring in coordinates:
        flat = [value for point in ring for value in point]
        body += struct.pack(f"<I{len(flat)}d", len(ring), *flat)
    return head + body


def _points_of(kind: str, coordinates: Any) -> list[Sequence[float]]:
    if kind == "POINT":
        return [coordinates]
    if kind == "LINESTRING":
        return list(coordinates)
    return [point for ring in coordinates for point in ring]


def gpkg_geometry(kind: str, coordinates: Any) -> bytes:
    """Encode a geometry as a GeoPackage blob with an XY envelope."""

    points = _points_of(kind, coordinates)
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    header = b"GP" + bytes([0, 0b00000011]) + struct.pack("<i", UNDEFINED_SRS)
    header += struct.pack("<4d", min(xs), max(xs), min(ys), max(ys))
    return header + _wkb(kind, coordinates)


def _read_wkb_line(blob: bytes, offset: int) -> tuple[list[tuple[float, float]], int]:
    order = "<" if blob[offset] == 1 else ">"
    (raw_type,) = struct.unpack_from(order + "I", blob, offset + 1)
    offset += 5
    code = raw_type & 0x0FFFFFFF
    dimensions, base = divmod(code, 1000)
    has_z = bool(raw_type & 0x80000000) or dimensions in (1, 3)
    has_m = bool(raw_type & 0x40000000) or dimensions in (2, 3)
    if raw_type & 0x20000000:
        offset += 4  # EWKB SRID
    width = 2 + int(has_z) + int(has_m)
    if base == 2:
        (count,) = struct.unpack_from(order + "I", blob, offset)
        offset += 4
        values = struct.unpack_from(order + f"{count * width}d", blob, offset)
        offset += 8 * count * width
        return [(values[i * width], values[i * width + 1]) for i in range(count)], offset
    if base == 5:
        (parts,) = struct.unpack_from(order + "I", blob, offset)
        if parts != 1:
            raise ReviewKitError("a reviewed line must be a single line, not a multi-part line")
        return _read_wkb_line(blob, offset + 4)
    raise ReviewKitError(f"a reviewed line must be a line geometry (WKB type {raw_type})")


def read_gpkg_line(blob: bytes | None) -> list[tuple[float, float]]:
    """Decode a GeoPackage line blob written by this module or by QGIS."""

    if blob is None:
        raise ReviewKitError("a reviewed line has no geometry")
    blob = bytes(blob)
    if blob[:2] != b"GP" or len(blob) < 8:
        raise ReviewKitError("a reviewed line is not a GeoPackage geometry")
    flags = blob[3]
    if flags & 0b00010000:
        raise ReviewKitError("a reviewed line is empty")
    envelope = (flags >> 1) & 0b111
    if envelope not in _ENVELOPE_BYTES:
        raise ReviewKitError("a reviewed line has an invalid GeoPackage envelope")
    points, _ = _read_wkb_line(blob, 8 + _ENVELOPE_BYTES[envelope])
    return points


def _create_gpkg(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA application_id = 1196444487")
    connection.execute("PRAGMA user_version = 10300")
    connection.executescript(
        """
        CREATE TABLE gpkg_spatial_ref_sys (
          srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY,
          organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
          definition TEXT NOT NULL, description TEXT);
        CREATE TABLE gpkg_contents (
          table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
          identifier TEXT UNIQUE, description TEXT DEFAULT '',
          last_change DATETIME NOT NULL, min_x DOUBLE, min_y DOUBLE,
          max_x DOUBLE, max_y DOUBLE, srs_id INTEGER,
          CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id)
            REFERENCES gpkg_spatial_ref_sys(srs_id));
        CREATE TABLE gpkg_geometry_columns (
          table_name TEXT NOT NULL, column_name TEXT NOT NULL,
          geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL,
          z TINYINT NOT NULL, m TINYINT NOT NULL,
          CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
          CONSTRAINT uk_gc_table_name UNIQUE (table_name),
          CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
          CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id));
        """
    )
    connection.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)", _SRS_ROWS)
    return connection


def _add_feature_table(
    connection: sqlite3.Connection,
    table: str,
    kind: str,
    columns: Sequence[tuple[str, str]],
    rows: Iterable[tuple[Any, Sequence[Any]]],
    description: str,
    stamp: str,
) -> None:
    column_sql = "".join(f", {name} {sql_type}" for name, sql_type in columns)
    connection.execute(
        f"CREATE TABLE {table} (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom {kind}{column_sql})"
    )
    xs: list[float] = []
    ys: list[float] = []
    placeholders = ", ".join("?" for _ in range(len(columns) + 1))
    names = ", ".join(["geom", *(name for name, _ in columns)])
    rows = list(rows)
    if not rows:
        raise ReviewKitError(f"{table} would be empty")
    for coordinates, values in rows:
        for point in _points_of(kind, coordinates):
            xs.append(float(point[0]))
            ys.append(float(point[1]))
        connection.execute(
            f"INSERT INTO {table} ({names}) VALUES ({placeholders})",
            (gpkg_geometry(kind, coordinates), *values),
        )
    connection.execute(
        "INSERT INTO gpkg_contents VALUES (?, 'features', ?, ?, ?, ?, ?, ?, ?, ?)",
        (table, table, description, stamp,
         min(xs), min(ys), max(xs), max(ys), UNDEFINED_SRS),
    )
    connection.execute(
        "INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', ?, ?, 0, 0)",
        (table, kind, UNDEFINED_SRS),
    )


def _add_info_table(connection: sqlite3.Connection, info: Mapping[str, str], stamp: str) -> None:
    connection.execute(
        f"CREATE TABLE {INFO_TABLE} (fid INTEGER PRIMARY KEY AUTOINCREMENT, "
        "key TEXT NOT NULL UNIQUE, value TEXT NOT NULL)"
    )
    connection.executemany(
        f"INSERT INTO {INFO_TABLE} (key, value) VALUES (?, ?)", sorted(info.items())
    )
    connection.execute(
        "INSERT INTO gpkg_contents (table_name, data_type, identifier, description, last_change) "
        "VALUES (?, 'attributes', ?, ?, ?)",
        (INFO_TABLE, INFO_TABLE, "Kit provenance; do not edit", stamp),
    )


# ---------------------------------------------------------------------------
# Plan helpers.


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReviewKitError(f"could not read {path}: {exc}") from exc


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    # Replace rather than rewrite in place, so hard-linked copies of the
    # checked-in tree are never modified through a shared inode.
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _sheet(plan: Mapping[str, Any], sheet_id: str) -> Mapping[str, Any]:
    for sheet in plan["sheets"]:
        if sheet["id"] == sheet_id:
            return sheet
    raise ReviewKitError(f"the plan has no sheet {sheet_id!r}")


def _staged_crops(sheet: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    crops = list(sheet["crops"])
    missing = [crop["id"] for crop in crops if crop["image"] is None or crop["ordered_reference"] is None]
    if missing:
        raise ReviewKitError(f"sheet {sheet['id']} has crops without a staged image or reference: {missing}")
    return crops


def _origin(crop: Mapping[str, Any]) -> tuple[int, int, int, int]:
    x0, y0, width, height = (int(value) for value in crop["source_crop_xywh"])
    return x0, y0, width, height


def to_map(crop: Mapping[str, Any], point: Sequence[float]) -> tuple[float, float]:
    x0, y0, _, _ = _origin(crop)
    return (x0 + float(point[0]), -(y0 + float(point[1])))


def to_pixel(crop: Mapping[str, Any], point: Sequence[float]) -> tuple[float, float]:
    x0, y0, _, _ = _origin(crop)
    return (float(point[0]) - x0, -float(point[1]) - y0)


def previous_point(points: Sequence[Sequence[float]], width: int, height: int) -> list[float]:
    """The point 15 px before the start, against the first segment, clamped."""

    (x0, y0) = points[0]
    for x1, y1 in points[1:]:
        dx, dy = x1 - x0, y1 - y0
        norm = math.hypot(dx, dy)
        if norm > 0:
            break
    else:  # pragma: no cover - callers reject zero-length lines first
        raise ReviewKitError("a line needs positive length")
    return [
        min(width - 1, max(0, round(x0 - dx / norm * PREVIOUS_POINT_DISTANCE))),
        min(height - 1, max(0, round(y0 - dy / norm * PREVIOUS_POINT_DISTANCE))),
    ]


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _crop_state(crop: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            "ordered_reference_sha256": crop["ordered_reference_sha256"],
            "annotation": crop["annotation"],
            "prompt": crop["prompt"],
        },
        sort_keys=True,
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# Export.


GUIDE_TEXT = {
    "review": """ArchaeoTrace public benchmark - review kit {sheet} ({split})
==========================================================

Open {project} in QGIS (3.22 or later). If the project file is missing, add
{gpkg} and the PNG files in crops/ yourself.

For each of the six magenta lines in the layer "review_lines":

1. Read target_description in the feature form. It says which printed line
   the reference must follow.
2. Compare the line with the printed ink at a close zoom. The dashed cyan
   layer "original_lines" keeps the draft for comparison and cannot be edited.
3. If the line leaves the ink, switch on editing and move, add or delete
   vertices with the Vertex Tool. Keep one line per crop; do not split it, do
   not delete the feature and do not draw a second one. The first vertex is
   the start and the last the end of the prompt.
4. Set reviewer_id (your name or ORCID), review_status (approved or
   rejected) and, if useful, review_note.
5. Save the edits and send back {gpkg} only.

"approved" means the line follows the described printed line, centred on the
ink, along its whole length. Where the line is hidden under a label, a straight
join across the label is acceptable. Use "rejected" if the described line
cannot be followed in this crop; explain why in review_note.

Do not tune or test any tracing method on these crops while reviewing.
""",
    "adjudication": """ArchaeoTrace public benchmark - adjudication kit {sheet} ({split})
================================================================

Open {project} in QGIS (3.22 or later). You must not be the reviewer of these
crops.

For each of the six lines in "review_lines":

1. Read target_description, reviewer_id, review_status and review_note.
2. Check the line against the printed ink. "original_lines" shows the
   earlier draft.
3. Set adjudicator_id (your name or ORCID), adjudication_status (accepted or
   rejected) and, if useful, adjudication_note.

Do not edit the geometry or the review fields. If a line needs a change,
reject it and say what is wrong; it goes back to review. A line can be
accepted only if the reviewer approved it.

Save and send back {gpkg} only.
""",
}


def export_kit(
    plan_path: str | Path,
    sheet_id: str,
    stage: str,
    out_dir: str | Path,
    *,
    now: datetime | None = None,
    qgis_project: bool | None = None,
) -> Path:
    """Write a review or adjudication kit for one sheet; return the GeoPackage path."""

    if stage not in STAGES:
        raise ReviewKitError(f"stage must be one of {STAGES}")
    plan_path = Path(plan_path).resolve()
    validate_public_dataset_plan(plan_path)
    root = plan_path.parent
    plan = _read_json(plan_path)
    sheet = _sheet(plan, sheet_id)
    crops = _staged_crops(sheet)
    if stage == "adjudication":
        waiting = [crop["id"] for crop in crops if crop["annotation"]["review_status"] == "unreviewed"]
        if waiting:
            raise ReviewKitError(f"these crops have not been reviewed yet: {waiting}")

    name = f"{sheet_id}-{stage}"
    kit_dir = Path(out_dir).resolve() / name
    if kit_dir.exists():
        raise ReviewKitError(f"{kit_dir} already exists")
    (kit_dir / "crops").mkdir(parents=True)
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    lines = []
    originals = []
    footprints = []
    prompts = []
    info = {
        "schema_version": KIT_SCHEMA_VERSION,
        "stage": stage,
        "sheet_id": sheet_id,
        "split": sheet["split"],
        "dataset_id": plan["dataset_id"],
        "exported_at": stamp,
        "coordinates": "X = x0 + x, Y = -(y0 + y) in source-raster pixels; pixel centres on whole numbers",
    }
    for crop in crops:
        crop_id = crop["id"]
        x0, y0, width, height = _origin(crop)
        reference = _read_json(root / crop["ordered_reference"])
        points = reference["paths"][0]["points"]
        geometry = [to_map(crop, p) for p in points]
        annotation = crop["annotation"]
        description = reference.get("metadata", {}).get("target_description") or crop.get("notes") or ""
        lines.append((geometry, (
            crop_id, crop["slot"], crop["difficulty_stratum"], description,
            annotation["reviewer_id"], annotation["review_status"], None,
            annotation["adjudicator_id"], annotation["adjudication_status"], None,
        )))
        originals.append((geometry, (crop_id,)))
        footprints.append(([[
            (x0 - 0.5, -(y0 - 0.5)), (x0 + width - 0.5, -(y0 - 0.5)),
            (x0 + width - 0.5, -(y0 + height - 0.5)), (x0 - 0.5, -(y0 + height - 0.5)),
            (x0 - 0.5, -(y0 - 0.5)),
        ]], (crop_id, crop["slot"], crop["difficulty_stratum"])))
        for role in ("start", "end", "previous"):
            value = crop["prompt"].get(f"{role}_xy")
            if value is not None:
                prompts.append((to_map(crop, value), (crop_id, role)))
        info[f"crop:{crop_id}"] = _crop_state(crop)
        image = root / crop["image"]
        shutil.copyfile(image, kit_dir / "crops" / f"{crop_id}.png")
        # World file: pixel size 1, y flipped, upper-left pixel centre at (x0, -y0).
        (kit_dir / "crops" / f"{crop_id}.pgw").write_text(
            f"1\n0\n0\n-1\n{x0}\n{-y0}\n", encoding="utf-8"
        )

    gpkg = kit_dir / f"{name}.gpkg"
    connection = _create_gpkg(gpkg)
    try:
        _add_feature_table(connection, CROP_TABLE, "POLYGON",
                           [("crop_id", "TEXT"), ("slot", "INTEGER"), ("stratum", "TEXT")],
                           footprints, "Crop outlines (read only)", stamp)
        _add_feature_table(connection, PROMPT_TABLE, "POINT",
                           [("crop_id", "TEXT"), ("role", "TEXT")],
                           prompts, "Prompt points at export (read only)", stamp)
        _add_feature_table(connection, ORIGINAL_TABLE, "LINESTRING",
                           [("crop_id", "TEXT")], originals, "Lines at export (read only)", stamp)
        _add_feature_table(connection, LINE_TABLE, "LINESTRING", [
            ("crop_id", "TEXT"), ("slot", "INTEGER"), ("stratum", "TEXT"),
            ("target_description", "TEXT"),
            ("reviewer_id", "TEXT"), ("review_status", "TEXT"), ("review_note", "TEXT"),
            ("adjudicator_id", "TEXT"), ("adjudication_status", "TEXT"),
            ("adjudication_note", "TEXT"),
        ], lines, f"Lines to {stage}", stamp)
        _add_info_table(connection, info, stamp)
        connection.commit()
    finally:
        connection.close()

    project = f"{name}.qgz"
    (kit_dir / "README.txt").write_text(
        GUIDE_TEXT[stage].format(sheet=sheet_id, split=sheet["split"], project=project, gpkg=gpkg.name),
        encoding="utf-8",
    )
    if qgis_project or (qgis_project is None and _qgis_available()):
        build_qgis_project(gpkg)
    return gpkg


def _qgis_enum(owner: Any, legacy: str, scoped: str, member: str) -> Any:
    """Return the scoped ``Qgis`` enum member, or the older class alias.

    The scoped enum is tried first: in recent QGIS some class aliases point at
    a different enum with the same member name (``OverPoint``).
    """

    from qgis.core import Qgis

    scope = getattr(Qgis, scoped, None)
    if scope is not None and hasattr(scope, member):
        return getattr(scope, member)
    return getattr(owner, legacy)


def _qgis_available() -> bool:
    try:
        import qgis.core  # noqa: F401
    except ImportError:
        return False
    return True


# ---------------------------------------------------------------------------
# QGIS project (optional; needs the QGIS Python bindings).


def build_qgis_project(gpkg_path: str | Path) -> Path:
    """Write ``<kit>.qgz`` beside a kit GeoPackage with styles and edit forms."""

    import gc

    from qgis.core import QgsApplication

    owned = QgsApplication.instance() is None
    application = QgsApplication.instance() or QgsApplication([], False)
    if owned:
        application.initQgis()
    try:
        return _write_qgis_project(Path(gpkg_path).resolve())
    finally:
        # Drop every layer and label object before QGIS shuts down.
        gc.collect()
        if owned:
            application.exitQgis()


def _write_qgis_project(gpkg_path: Path) -> Path:
    from qgis.core import (
        QgsCategorizedSymbolRenderer,
        QgsCoordinateReferenceSystem,
        QgsEditorWidgetSetup,
        QgsFillSymbol,
        QgsLineSymbol,
        QgsMarkerSymbol,
        QgsPalLayerSettings,
        QgsProject,
        QgsRasterLayer,
        QgsReferencedRectangle,
        QgsRectangle,
        QgsRendererCategory,
        QgsVectorLayer,
        QgsVectorLayerSimpleLabeling,
        QgsWkbTypes,
    )
    kit_dir = gpkg_path.parent
    connection = sqlite3.connect(gpkg_path)
    try:
        info = dict(connection.execute(f"SELECT key, value FROM {INFO_TABLE}"))
    finally:
        connection.close()
    stage = info["stage"]
    project = QgsProject()
    project.setFileName(str(kit_dir / f"{gpkg_path.stem}.qgz"))
    project.writeEntryBool("Paths", "/Absolute", False)
    project.setCrs(QgsCoordinateReferenceSystem())
    project.setTitle(f"ArchaeoTrace {stage} kit {info['sheet_id']}")

    root = project.layerTreeRoot()
    raster_group = root.addGroup("Crops")
    extent = None
    for image in sorted((kit_dir / "crops").glob("*.png")):
        layer = QgsRasterLayer(str(image), image.stem)
        if not layer.isValid():
            raise ReviewKitError(f"QGIS could not open {image}")
        layer.setCrs(QgsCoordinateReferenceSystem())
        project.addMapLayer(layer, False)
        raster_group.addLayer(layer)
        if extent is None:
            extent = QgsRectangle(layer.extent())
        else:
            extent.combineExtentWith(layer.extent())

    def vector(table: str, title: str) -> QgsVectorLayer:
        layer = QgsVectorLayer(f"{gpkg_path}|layername={table}", title, "ogr")
        if not layer.isValid():
            raise ReviewKitError(f"QGIS could not open {table} in {gpkg_path}")
        layer.setCrs(QgsCoordinateReferenceSystem())
        return layer

    footprints = vector(CROP_TABLE, CROP_TABLE)
    footprints.renderer().setSymbol(QgsFillSymbol.createSimple(
        {"color": "0,0,0,0", "outline_color": "255,140,0,255", "outline_width": "0.4"}))
    label = QgsPalLayerSettings()
    label.fieldName = "crop_id || ' - ' || stratum"
    label.isExpression = True
    # Put the crop name just above the crop's upper-left corner, not on the map.
    label.geometryGeneratorEnabled = True
    label.geometryGenerator = "make_point(x_min($geometry), y_max($geometry))"
    label.geometryGeneratorType = _qgis_enum(QgsWkbTypes, "PointGeometry", "GeometryType", "Point")
    label.placement = _qgis_enum(QgsPalLayerSettings, "OverPoint", "LabelPlacement", "OverPoint")
    label.quadOffset = _qgis_enum(
        QgsPalLayerSettings, "QuadrantAboveRight", "LabelQuadrantPosition", "AboveRight")
    text_format = label.format()
    buffer = text_format.buffer()
    buffer.setEnabled(True)
    text_format.setBuffer(buffer)
    label.setFormat(text_format)
    footprints.setLabeling(QgsVectorLayerSimpleLabeling(label))
    footprints.setLabelsEnabled(True)
    footprints.setReadOnly(True)

    originals = vector(ORIGINAL_TABLE, ORIGINAL_TABLE)
    originals.renderer().setSymbol(QgsLineSymbol.createSimple(
        {"line_color": "0,200,255,220", "line_width": "0.35", "line_style": "dash"}))
    originals.setReadOnly(True)

    prompts = vector(PROMPT_TABLE, PROMPT_TABLE)
    categories = []
    for role, colour in (("start", "0,170,0,255"), ("end", "220,0,0,255"), ("previous", "120,120,120,255")):
        symbol = QgsMarkerSymbol.createSimple({"name": "circle", "color": colour, "size": "2.4"})
        categories.append(QgsRendererCategory(role, symbol, role))
    prompts.setRenderer(QgsCategorizedSymbolRenderer("role", categories))
    prompts.setReadOnly(True)

    lines = vector(LINE_TABLE, LINE_TABLE)
    lines.renderer().setSymbol(QgsLineSymbol.createSimple(
        {"line_color": "255,0,255,230", "line_width": "0.5"}))
    value_maps = {
        "review_status": REVIEW_STATUSES,
        "adjudication_status": ADJUDICATION_STATUSES,
    }
    for field, values in value_maps.items():
        index = lines.fields().indexOf(field)
        lines.setEditorWidgetSetup(index, QgsEditorWidgetSetup(
            "ValueMap", {"map": [{value: value} for value in values]}))
    editable = {
        "review": {"reviewer_id", "review_status", "review_note"},
        "adjudication": {"adjudicator_id", "adjudication_status", "adjudication_note"},
    }[stage]
    form = lines.editFormConfig()
    for index, field in enumerate(lines.fields()):
        form.setReadOnly(index, field.name() not in editable)
    lines.setEditFormConfig(form)
    lines.setDisplayExpression("crop_id || ' - ' || stratum")

    for layer in (lines, prompts, originals, footprints):
        project.addMapLayer(layer, False)
    for position, layer in enumerate((lines, prompts, originals, footprints)):
        root.insertLayer(position, layer)
    info_layer = vector(INFO_TABLE, INFO_TABLE)
    info_layer.setReadOnly(True)
    project.addMapLayer(info_layer)

    if extent is not None:
        extent.grow(20)
        project.viewSettings().setDefaultViewExtent(
            QgsReferencedRectangle(extent, QgsCoordinateReferenceSystem()))
    if not project.write():
        raise ReviewKitError(f"QGIS could not write {project.fileName()}")
    written = Path(project.fileName())
    project.clear()
    # GDAL leaves statistics side files next to the PNGs; they are not
    # part of the kit.
    for side_file in (kit_dir / "crops").glob("*.aux.xml"):
        side_file.unlink()
    return written


# ---------------------------------------------------------------------------
# Import.


def _read_kit(gpkg: Path) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    if not gpkg.is_file():
        raise ReviewKitError(f"{gpkg} does not exist")
    try:
        connection = sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise ReviewKitError(f"could not open {gpkg}: {exc}") from exc
    try:
        try:
            info = dict(connection.execute(f"SELECT key, value FROM {INFO_TABLE}"))
            columns = [row[1] for row in connection.execute(f"PRAGMA table_info({LINE_TABLE})")]
            geometry_column = connection.execute(
                "SELECT column_name FROM gpkg_geometry_columns WHERE table_name = ?", (LINE_TABLE,)
            ).fetchone()
        except sqlite3.Error as exc:
            raise ReviewKitError(f"{gpkg.name} is not an ArchaeoTrace review kit: {exc}") from exc
        if info.get("schema_version") != KIT_SCHEMA_VERSION:
            raise ReviewKitError(f"{gpkg.name} is not a {KIT_SCHEMA_VERSION} kit")
        if geometry_column is None:
            raise ReviewKitError(f"{gpkg.name} has no {LINE_TABLE} geometry column")
        wanted = ["crop_id", "reviewer_id", "review_status", "review_note",
                  "adjudicator_id", "adjudication_status", "adjudication_note"]
        missing = [name for name in wanted if name not in columns]
        if missing:
            raise ReviewKitError(f"{LINE_TABLE} lost these fields: {missing}")
        select = ", ".join([f'"{geometry_column[0]}"', *wanted])
        features: dict[str, dict[str, Any]] = {}
        for row in connection.execute(f"SELECT {select} FROM {LINE_TABLE}"):
            values = dict(zip(wanted, row[1:]))
            crop_id = _clean_text(values["crop_id"])
            if crop_id is None:
                raise ReviewKitError(f"{LINE_TABLE} has a line without crop_id")
            if crop_id in features:
                raise ReviewKitError(f"{crop_id} has more than one line; keep exactly one")
            try:
                values["points"] = read_gpkg_line(row[0])
            except (ReviewKitError, struct.error) as exc:
                raise ReviewKitError(f"{crop_id}: {exc}") from exc
            features[crop_id] = values
    finally:
        connection.close()
    return info, features


def _pixel_line(crop: Mapping[str, Any], points: Sequence[Sequence[float]]) -> list[list[float]]:
    _, _, width, height = _origin(crop)
    cleaned: list[list[float]] = []
    for point in points:
        x, y = to_pixel(crop, point)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ReviewKitError(f"{crop['id']}: the line has a non-finite vertex")
        pixel = [round(x, COORDINATE_DECIMALS) + 0.0, round(y, COORDINATE_DECIMALS) + 0.0]
        if not (0.0 <= pixel[0] < width and 0.0 <= pixel[1] < height):
            raise ReviewKitError(
                f"{crop['id']}: vertex ({pixel[0]}, {pixel[1]}) lies outside the {width} x {height} crop"
            )
        if not cleaned or cleaned[-1] != pixel:
            cleaned.append(pixel)
    if len(cleaned) < 2:
        raise ReviewKitError(f"{crop['id']}: the line needs at least two distinct vertices")
    if cleaned[0] == cleaned[-1]:
        raise ReviewKitError(f"{crop['id']}: the line must be open; its start and end coincide")
    return cleaned


def import_kit(
    plan_path: str | Path,
    gpkg_path: str | Path,
    *,
    now: datetime | None = None,
) -> ImportReport:
    """Apply a returned kit to the plan, its references and the sheet's review log."""

    plan_path = Path(plan_path).resolve()
    gpkg = Path(gpkg_path).resolve()
    validate_public_dataset_plan(plan_path)
    root = plan_path.parent
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes.decode("utf-8"))
    info, features = _read_kit(gpkg)
    stage = info.get("stage")
    if stage not in STAGES:
        raise ReviewKitError(f"{gpkg.name} has an unknown stage {stage!r}")
    sheet = _sheet(plan, info.get("sheet_id", ""))
    crops = {crop["id"]: crop for crop in _staged_crops(sheet)}
    unknown = sorted(set(features) - set(crops))
    absent = sorted(set(crops) - set(features))
    if unknown:
        raise ReviewKitError(f"{gpkg.name} has lines for crops not in {sheet['id']}: {unknown}")
    if absent:
        raise ReviewKitError(f"{gpkg.name} lost the lines of {absent}; restore them before importing")
    stale = [crop_id for crop_id, crop in crops.items() if info.get(f"crop:{crop_id}") != _crop_state(crop)]
    if stale:
        raise ReviewKitError(
            f"the plan changed for {stale} after this kit was exported; export a new kit"
        )

    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    writes: dict[Path, bytes] = {}
    changed: list[str] = []
    edited: list[str] = []
    log_crops = []
    for crop_id in sorted(crops):
        crop = crops[crop_id]
        feature = features[crop_id]
        reference_path = root / crop["ordered_reference"]
        reference = _read_json(reference_path)
        current = [[float(x), float(y)] for x, y in reference["paths"][0]["points"]]
        new_points = _pixel_line(crop, feature["points"])
        geometry_changed = new_points != current
        annotation = dict(crop["annotation"])
        reviewer = _clean_text(feature["reviewer_id"])
        review_status = _clean_text(feature["review_status"]) or "unreviewed"
        adjudicator = _clean_text(feature["adjudicator_id"])
        adjudication_status = _clean_text(feature["adjudication_status"]) or "pending"
        history_entry: dict[str, Any] | None = None

        if stage == "review":
            if review_status not in REVIEW_STATUSES:
                raise ReviewKitError(f"{crop_id}: review_status must be one of {REVIEW_STATUSES}")
            if review_status == "unreviewed":
                if geometry_changed:
                    raise ReviewKitError(f"{crop_id}: the line was edited but review_status is still unreviewed")
                if reviewer is not None:
                    raise ReviewKitError(f"{crop_id}: reviewer_id is set but review_status is unreviewed")
                continue
            if reviewer is None:
                raise ReviewKitError(f"{crop_id}: reviewer_id is required for review_status {review_status}")
            if (
                not geometry_changed
                and reviewer == annotation["reviewer_id"]
                and review_status == annotation["review_status"]
            ):
                continue
            annotation = {
                "reviewer_id": reviewer,
                "review_status": review_status,
                "adjudicator_id": None,
                "adjudication_status": "pending",
            }
            history_entry = {"stage": "review", "by": reviewer, "on": stamp,
                             "status": review_status, "geometry_changed": geometry_changed}
            note = _clean_text(feature["review_note"])
            person, status = reviewer, review_status
        else:
            if geometry_changed:
                raise ReviewKitError(
                    f"{crop_id}: lines cannot be edited during adjudication; reject it and send it back to review"
                )
            if reviewer != annotation["reviewer_id"] or review_status != annotation["review_status"]:
                raise ReviewKitError(f"{crop_id}: the review fields are read-only during adjudication")
            if adjudication_status not in ADJUDICATION_STATUSES:
                raise ReviewKitError(
                    f"{crop_id}: adjudication_status must be one of {ADJUDICATION_STATUSES}"
                )
            if adjudication_status == "pending":
                if adjudicator is not None:
                    raise ReviewKitError(f"{crop_id}: adjudicator_id is set but adjudication_status is pending")
                continue
            if adjudicator is None:
                raise ReviewKitError(
                    f"{crop_id}: adjudicator_id is required for adjudication_status {adjudication_status}"
                )
            if adjudicator == reviewer:
                raise ReviewKitError(f"{crop_id}: the adjudicator must be a different person from the reviewer")
            if adjudication_status == "accepted" and review_status != "approved":
                raise ReviewKitError(f"{crop_id}: only a line the reviewer approved can be accepted")
            if (
                adjudicator == annotation["adjudicator_id"]
                and adjudication_status == annotation["adjudication_status"]
            ):
                continue
            annotation["adjudicator_id"] = adjudicator
            annotation["adjudication_status"] = adjudication_status
            history_entry = {"stage": "adjudication", "by": adjudicator, "on": stamp,
                             "status": adjudication_status, "geometry_changed": False}
            note = _clean_text(feature["adjudication_note"])
            person, status = adjudicator, adjudication_status

        if note is not None:
            history_entry["note"] = note
        accepted = annotation["review_status"] == "approved" and annotation["adjudication_status"] == "accepted"
        metadata = dict(reference.get("metadata") or {})
        metadata["annotation_status"] = ACCEPTED_STATUS if accepted else DRAFT_STATUS
        metadata["publication_use"] = ACCEPTED_USE if accepted else DRAFT_USE
        metadata["revision_history"] = [*metadata.get("revision_history", []), history_entry]
        reference["metadata"] = metadata
        reference["paths"][0]["points"] = new_points
        reference_bytes = _json_bytes(reference)
        writes[reference_path] = reference_bytes

        crop["annotation"] = annotation
        crop["ordered_reference_sha256"] = _sha256(reference_bytes)
        if geometry_changed:
            _, _, width, height = _origin(crop)
            prompt = dict(crop["prompt"])
            prompt["start_xy"] = new_points[0]
            prompt["end_xy"] = new_points[-1]
            if "previous_xy" in prompt:
                prompt["previous_xy"] = previous_point(new_points, width, height)
            crop["prompt"] = prompt
            edited.append(crop_id)
        changed.append(crop_id)
        log_crops.append({
            "crop_id": crop_id, "by": person, "status": status, "note": note,
            "geometry_changed": geometry_changed, "vertex_count": len(new_points),
            "ordered_reference_sha256": crop["ordered_reference_sha256"],
        })

    log_dir = root / "review-log"
    log_path = log_dir / f"{sheet['id']}.json"
    if not changed:
        return ImportReport(sheet["id"], stage, (), (), log_path)

    log = _read_json(log_path) if log_path.exists() else {
        "schema_version": REVIEW_LOG_SCHEMA_VERSION, "sheet_id": sheet["id"], "events": []}
    log["events"].append({
        "stage": stage, "imported_at": stamp, "kit": gpkg.name,
        "kit_sha256": _sha256(gpkg.read_bytes()), "exported_at": info.get("exported_at"),
        "crops": log_crops,
    })
    log_dir.mkdir(exist_ok=True)
    writes[plan_path] = _json_bytes(plan)
    writes[log_path] = _json_bytes(log)

    originals = {path: (path.read_bytes() if path.exists() else None) for path in writes}
    try:
        for path, data in writes.items():
            _atomic_write(path, data)
        validate_public_dataset_plan(plan_path)
        _verify_assets_if_possible(plan_path, sheet["id"])
    except Exception:
        for path, data in originals.items():
            if data is None:
                path.unlink(missing_ok=True)
            else:
                _atomic_write(path, data)
        raise
    return ImportReport(sheet["id"], stage, tuple(changed), tuple(edited), log_path)


def _verify_assets_if_possible(plan_path: Path, sheet_id: str) -> None:
    try:
        import PIL  # noqa: F401
    except ImportError:  # pragma: no cover - the structural check above still ran
        return
    from .public_assets import verify_public_dataset_assets

    verify_public_dataset_assets(plan_path, sheet_ids={sheet_id})


# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    usage = (
        "usage: python3 -m benchmarks.review_kit export PLAN SHEET {review,adjudication} OUT_DIR\n"
        "       python3 -m benchmarks.review_kit import PLAN KIT.gpkg\n"
        "       python3 -m benchmarks.review_kit project KIT.gpkg"
    )
    try:
        if len(args) == 5 and args[0] == "export":
            print(export_kit(args[1], args[2], args[3], args[4]))
        elif len(args) == 3 and args[0] == "import":
            report = import_kit(args[1], args[2])
            if not report.changed_crops:
                print(f"{report.sheet_id} {report.stage}: nothing to change")
            else:
                print(f"{report.sheet_id} {report.stage}: updated {', '.join(report.changed_crops)}")
                if report.edited_geometry:
                    print(f"  edited lines: {', '.join(report.edited_geometry)}")
                print(f"  log: {report.log_path}")
        elif len(args) == 2 and args[0] == "project":
            print(build_qgis_project(args[1]))
        else:
            print(usage, file=sys.stderr)
            return 2
    except (ReviewKitError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
