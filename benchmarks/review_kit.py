"""QGIS redraw kits for the public 8-sheet / 48-crop benchmark plan.

Reviewers only say yes or no to each line (see ``review_verdicts``). When a
line gets a no, someone redraws it; this kit is one way to do that in QGIS.
It carries one sheet's lines, crops and the problems reviewers marked, and
carries edited geometry back into the plan. A redrawn line has a new
geometry hash, so earlier verdicts no longer count and it goes back to
review. Nothing here is imported by ArchaeoTrace itself.

Workflow::

    python3 -m benchmarks.review_kit export PLAN SHEET OUT_DIR
    #   move, add or delete vertices of the lines to redraw, save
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
import json
import math
from pathlib import Path
import shutil
import sqlite3
import struct
import sys
from typing import Any, Iterable, Mapping, Sequence

from .public_dataset import validate_public_dataset_plan
from .review_verdicts import (
    apply as apply_verdicts,
    derive,
    json_bytes,
    previous_point,
    read_json,
    sha256_bytes,
    verify_assets_if_possible,
    write_all_or_nothing,
)


KIT_SCHEMA_VERSION = "archaeotrace-redraw-kit/1"
LINE_TABLE = "lines"
ORIGINAL_TABLE = "original_lines"
PROBLEM_TABLE = "reported_problems"
CROP_TABLE = "crop_footprints"
PROMPT_TABLE = "prompt_points"
INFO_TABLE = "kit_info"
UNDEFINED_SRS = -1
COORDINATE_DECIMALS = 1


class ReviewKitError(ValueError):
    """Raised when a kit cannot be exported or imported safely."""


@dataclass(frozen=True)
class ImportReport:
    sheet_id: str
    redrawn: tuple[str, ...]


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
    *,
    allow_empty: bool = False,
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
    if not rows and not allow_empty:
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
         min(xs, default=None), min(ys, default=None), max(xs, default=None), max(ys, default=None),
         UNDEFINED_SRS),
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


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _crop_state(crop: Mapping[str, Any]) -> str:
    return json.dumps(
        {"ordered_reference_sha256": crop["ordered_reference_sha256"], "prompt": crop["prompt"]},
        sort_keys=True,
    )


# ---------------------------------------------------------------------------
# Export.


GUIDE_TEXT = """ArchaeoTrace public benchmark - redraw kit {sheet} ({split})
==========================================================

Open {project} in QGIS (3.22 or later). If the project file is missing, add
{gpkg} and the PNG files in crops/ yourself.

Orange points in "reported_problems" are the places reviewers marked, with
their reason. The dashed cyan layer "original_lines" keeps each line as it
was and cannot be edited.

1. Read target_description in the feature form of the magenta line.
2. Switch on editing for "lines" and move, add or delete vertices with the
   Vertex Tool until the line follows the centre of the described ink. Keep
   one line per crop; do not split it, delete it or draw a second one. The
   first vertex is the start and the last the end.
3. Optionally explain the change in redraw_note, save, and return {gpkg}.

Edit only the lines that need it. An edited line loses its earlier verdicts
and is reviewed again by two people.
"""


def export_kit(
    plan_path: str | Path,
    sheet_id: str,
    out_dir: str | Path,
    *,
    now: datetime | None = None,
    qgis_project: bool | None = None,
) -> Path:
    """Write a redraw kit for one sheet; return the GeoPackage path."""

    plan_path = Path(plan_path).resolve()
    validate_public_dataset_plan(plan_path)
    root = plan_path.parent
    plan = read_json(plan_path)
    sheet = _sheet(plan, sheet_id)
    crops = _staged_crops(sheet)
    _, summary = derive(plan_path)
    reviews = {item.crop_id: item for item in summary}

    name = f"{sheet_id}-redraw"
    kit_dir = Path(out_dir).resolve() / name
    if kit_dir.exists():
        raise ReviewKitError(f"{kit_dir} already exists")
    (kit_dir / "crops").mkdir(parents=True)
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    lines = []
    originals = []
    footprints = []
    prompts = []
    problems = []
    info = {
        "schema_version": KIT_SCHEMA_VERSION,
        "sheet_id": sheet_id,
        "split": sheet["split"],
        "dataset_id": plan["dataset_id"],
        "exported_at": stamp,
        "coordinates": "X = x0 + x, Y = -(y0 + y) in source-raster pixels; pixel centres on whole numbers",
    }
    for crop in crops:
        crop_id = crop["id"]
        x0, y0, width, height = _origin(crop)
        reference = read_json(root / crop["ordered_reference"])
        points = reference["paths"][0]["points"]
        geometry = [to_map(crop, p) for p in points]
        description = (reference.get("metadata") or {}).get("target_description") or crop.get("notes") or ""
        review = reviews[crop_id]
        lines.append((geometry, (crop_id, crop["slot"], crop["difficulty_stratum"], description,
                                 review.state, None)))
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
        for problem in review.problems:
            problems.append((to_map(crop, (problem["x"], problem["y"])),
                             (crop_id, problem["reason"], problem["by"], problem.get("note"))))
        info[f"crop:{crop_id}"] = _crop_state(crop)
        shutil.copyfile(root / crop["image"], kit_dir / "crops" / f"{crop_id}.png")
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
        _add_feature_table(connection, PROBLEM_TABLE, "POINT",
                           [("crop_id", "TEXT"), ("reason", "TEXT"), ("reported_by", "TEXT"), ("note", "TEXT")],
                           problems, "Problems reviewers marked (read only)", stamp, allow_empty=True)
        _add_feature_table(connection, ORIGINAL_TABLE, "LINESTRING",
                           [("crop_id", "TEXT")], originals, "Lines at export (read only)", stamp)
        _add_feature_table(connection, LINE_TABLE, "LINESTRING", [
            ("crop_id", "TEXT"), ("slot", "INTEGER"), ("stratum", "TEXT"),
            ("target_description", "TEXT"), ("review_state", "TEXT"), ("redraw_note", "TEXT"),
        ], lines, "Lines to redraw", stamp)
        _add_info_table(connection, info, stamp)
        connection.commit()
    finally:
        connection.close()

    project = f"{name}.qgz"
    (kit_dir / "README.txt").write_text(
        GUIDE_TEXT.format(sheet=sheet_id, split=sheet["split"], project=project, gpkg=gpkg.name),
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
    project = QgsProject()
    project.setFileName(str(kit_dir / f"{gpkg_path.stem}.qgz"))
    project.writeEntryBool("Paths", "/Absolute", False)
    project.setCrs(QgsCoordinateReferenceSystem())
    project.setTitle(f"ArchaeoTrace redraw kit {info['sheet_id']}")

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

    problems = vector(PROBLEM_TABLE, PROBLEM_TABLE)
    problems.renderer().setSymbol(QgsMarkerSymbol.createSimple(
        {"name": "circle", "color": "232,89,12,230", "outline_color": "255,255,255,255", "size": "3.6"}))
    problem_label = QgsPalLayerSettings()
    problem_label.fieldName = "reason"
    problem_label.placement = _qgis_enum(QgsPalLayerSettings, "OverPoint", "LabelPlacement", "OverPoint")
    problem_label.quadOffset = _qgis_enum(
        QgsPalLayerSettings, "QuadrantAboveRight", "LabelQuadrantPosition", "AboveRight")
    problem_format = problem_label.format()
    problem_buffer = problem_format.buffer()
    problem_buffer.setEnabled(True)
    problem_format.setBuffer(problem_buffer)
    problem_label.setFormat(problem_format)
    problems.setLabeling(QgsVectorLayerSimpleLabeling(problem_label))
    problems.setLabelsEnabled(True)
    problems.setReadOnly(True)

    lines = vector(LINE_TABLE, LINE_TABLE)
    lines.renderer().setSymbol(QgsLineSymbol.createSimple(
        {"line_color": "255,0,255,230", "line_width": "0.5"}))
    form = lines.editFormConfig()
    for index, field in enumerate(lines.fields()):
        form.setReadOnly(index, field.name() != "redraw_note")
    lines.setEditFormConfig(form)
    lines.setDisplayExpression("crop_id || ' - ' || stratum")

    ordered = (problems, lines, prompts, originals, footprints)
    for layer in ordered:
        project.addMapLayer(layer, False)
    for position, layer in enumerate(ordered):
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
            raise ReviewKitError(f"{gpkg.name} is not an ArchaeoTrace redraw kit: {exc}") from exc
        if info.get("schema_version") != KIT_SCHEMA_VERSION:
            raise ReviewKitError(f"{gpkg.name} is not a {KIT_SCHEMA_VERSION} kit")
        if geometry_column is None:
            raise ReviewKitError(f"{gpkg.name} has no {LINE_TABLE} geometry column")
        wanted = ["crop_id", "redraw_note"]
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
    """Apply edited lines from a returned kit to the plan and its references."""

    plan_path = Path(plan_path).resolve()
    gpkg = Path(gpkg_path).resolve()
    validate_public_dataset_plan(plan_path)
    root = plan_path.parent
    plan = read_json(plan_path)
    info, features = _read_kit(gpkg)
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
        raise ReviewKitError(f"the plan changed for {stale} after this kit was exported; export a new kit")

    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    writes: dict[Path, bytes] = {}
    redrawn: list[str] = []
    for crop_id in sorted(crops):
        crop = crops[crop_id]
        reference_path = root / crop["ordered_reference"]
        reference = read_json(reference_path)
        current = [[float(x), float(y)] for x, y in reference["paths"][0]["points"]]
        new_points = _pixel_line(crop, features[crop_id]["points"])
        if new_points == current:
            continue
        entry: dict[str, Any] = {"redrawn_on": stamp, "vertex_count": len(new_points), "kit": gpkg.name}
        note = _clean_text(features[crop_id]["redraw_note"])
        if note is not None:
            entry["note"] = note
        metadata = dict(reference.get("metadata") or {})
        metadata["revision_history"] = [*metadata.get("revision_history", []), entry]
        reference["metadata"] = metadata
        reference["paths"][0]["points"] = new_points
        data = json_bytes(reference)
        writes[reference_path] = data
        crop["ordered_reference_sha256"] = sha256_bytes(data)
        _, _, width, height = _origin(crop)
        prompt = dict(crop["prompt"])
        prompt["start_xy"] = new_points[0]
        prompt["end_xy"] = new_points[-1]
        if "previous_xy" in prompt:
            prompt["previous_xy"] = previous_point(new_points, width, height)
        crop["prompt"] = prompt
        redrawn.append(crop_id)
    if not redrawn:
        return ImportReport(sheet["id"], ())
    writes[plan_path] = json_bytes(plan)

    def check():
        validate_public_dataset_plan(plan_path)
        verify_assets_if_possible(plan_path, [sheet["id"]])
        # Verdicts were bound to the old geometry; recompute the annotations.
        apply_verdicts(plan_path)

    write_all_or_nothing(writes, check)
    return ImportReport(sheet["id"], tuple(redrawn))


# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    usage = (
        "usage: python3 -m benchmarks.review_kit export PLAN SHEET OUT_DIR\n"
        "       python3 -m benchmarks.review_kit import PLAN KIT.gpkg\n"
        "       python3 -m benchmarks.review_kit project KIT.gpkg"
    )
    try:
        if len(args) == 4 and args[0] == "export":
            print(export_kit(args[1], args[2], args[3]))
        elif len(args) == 3 and args[0] == "import":
            report = import_kit(args[1], args[2])
            if report.redrawn:
                print(f"{report.sheet_id}: redrew {', '.join(report.redrawn)}; they need two new verdicts")
            else:
                print(f"{report.sheet_id}: no line changed")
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
