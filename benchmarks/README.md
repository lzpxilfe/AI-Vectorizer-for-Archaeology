# ArchaeoTrace contour benchmark

This directory contains a dependency-free evaluator plus optional isolated CPU
workers for the M1 model benchmark. The evaluator can score imported traces;
the worker path executes Canny/LSD, Ink Live-Wire, the pinned EfficientSAM-Ti
split ONNX adapter, or the conditional Ink-v2 recovery route. It calls the
same QGIS-independent trace kernels as `SmartTraceTool` and emits an
`archaeotrace-centerline/1` artifact.

That boundary matters: edge maps, region masks, and final ordered lines are not
interchangeable. Scoring begins only after every method crosses the shared
final-line boundary in [`ADAPTER_CONTRACT.md`](ADAPTER_CONTRACT.md).

## Evaluator smoke check

From the repository root:

```bash
python3 -m benchmarks validate benchmarks/data/synthetic-smoke/manifest.json
python3 -m benchmarks evaluate benchmarks/data/synthetic-smoke/manifest.json \
  --output work/benchmark-results
```

The evaluator writes an immutable run directory containing a strict JSON
report, a sample-level CSV, a method-summary CSV, and a commit file with all
three hashes. `benchmark_latest.json` is the single atomically replaced pointer
to the active run, so an interrupted write cannot mix report generations. It
needs only Python's standard library.

## Complex synthetic candidate smoke gate

Before connecting a new detector or segmentation model to QGIS, run the
deterministic complex Ink challenge. It calls the real legacy Ink and Ink v2
detector/Live-Wire APIs, rather than mocking an edge map. One 256×256 fixture
combines a coloured/faded thick contour, a scan break, and a contour segment
deliberately left blank for the `289` elevation label (not merely painted over
by glyphs), plus grid crossings, a nearby darker parallel contour, paper grain,
stains and speckles.

```bash
challenge_dir="$(mktemp -d)"
python3 -m benchmarks.complex_synthetic --output-dir "$challenge_dir"
```

The command produces `complex-trace-challenge.ppm` for visual inspection and
`result.json` with input/path hashes, endpoint preservation, target p95
distance, bidirectional 4px coverage, **numeric-label-gap** coverage, and
nearby-parallel switch fraction for `ink-livewire-v1` and `ink-livewire-v2`.
It is deliberately marked
`historical_map_evidence=false` and `publication_ranking_eligible=false`.

A candidate adapter must receive the same image and start/end prompt, must not
read the known reference, and must emit an ordered final path before it can be
compared using these fields. To score an already-produced local candidate path,
pass an array of `[x, y]` values (or `{"points_xy": [...]}`) explicitly:

```bash
candidate_dir="$(mktemp -d)"
python3 -m benchmarks.complex_synthetic --output-dir "$candidate_dir" \
  --candidate-path work/my-candidate-points.json
```

The strict smoke gate requires preserved endpoints, p95 ≤ 4px, both path→ref
and ref→path 4px coverage ≥ 0.92, label-gap coverage ≥ 0.85, and
parallel-switch fraction ≤ 0.03. The current Ink v2 baseline is intentionally
run and must pass this fixture. Its bridge is conservative: it activates only
when a non-neutral coloured anchor and two differently connected, directionally
aligned endpoints agree in colour; it adds continuous Live-Wire support only
and never edits `LineEvidence.centerline` or ORs a binary line. Gray/neutral
contours, an ambiguous anchor, a colour mismatch, or an oversized gap simply
keep the original Ink route. Passing the smoke gate only proves integration on
a controlled adversarial fixture; it is not a quality claim and cannot replace
the licensed 8-sheet / 48-crop historical-map holdout below.

## Neutral label-gap manual shadow

`manual-gap-product-parity-v2` uses the same evidence tangent sampler,
Hermite builder, and assist blend as the `G` / `Bridge label gap` action in
QGIS. The Ink control receives exactly the same endpoints and uses the
product's 320px window, 6px endpoint snap and five-point preview smoothing.
The old full-trace comparison is retained only as separate context.

```bash
manual_gap_dir="$(mktemp -d)"
python3 -m benchmarks.manual_gap_shadow --output-dir "$manual_gap_dir"
```

Twelve lossless fixtures cover brown/achromatic glyph-adjacent ink (four),
clear gaps (two), missing contours with glyphs and a remote parallel line (two),
and disconnected or forked outward support (four), including 90° rotations.
Fixed synthetic endpoint
prompts simulate user input; tangents are measured from Ink, not supplied from
the known reference. Original near-label prompts are preserved even when the
sampler refuses them. A refusal must retain the control's exact route/hash.
Clear-gap cases validate execution, but Ink already succeeds on them; they do
not establish a difficult-case accuracy improvement.

The contextual fallback fits only the nearest 8-connected outward stroke.
Separate fragments cannot combine their lengths, equally near components are
ambiguous, and sustained lateral splits reject a fork. The four new negative
fixtures retain the original difficult prompts while altering only the raster
outside the gap. See [the connectivity validation record](../docs/MANUAL_GAP_CONNECTIVITY_2026-09-13.md).

`result.json` records emitted paths, sampled directions, reference/prompt/
configuration/source hashes, dependency versions and the outcome of each
case. Rotated routes are scored in the canonical reference frame. The previous
0.67px manual-shadow result used hardcoded idealized tangents; it was a
geometry demonstration, not an end-to-end product score. No run in this suite
is historical-map evidence or a human usability study.

## DexiNed shadow experiment (rejected CPU candidate)

`benchmarks.dexined_shadow` is an explicit local experiment around the OpenCV
DexiNed ONNX artifact, not a plugin backend, dependency, model downloader, or
fallback. It accepts only the documented fixed revision and SHA-256, opens a
one-thread CPU-only ONNX Runtime session, and treats its final edge response as
continuous support to Ink v2. Ink's centerline and tangent field remain
authoritative; a DexiNed threshold is never ORed into a final line.

On 2026-09-07 this exact 47,235,563-byte SHA-256-pinned artifact was verified
and attempted with ONNX Runtime 1.29.0 on CPU. Session construction and shape
checks succeeded, but inference failed at `DequantizeLinear` because the
artifact's quantization block size is unsupported by that CPU path. The runner
writes a structured rejected result and exits 2; it does not try OpenCV DNN,
another provider, or another model. Therefore DexiNed is **not** a current
product candidate.

To repeat the negative result with a user-supplied local artifact (the command
does not download it):

```bash
uv run --with 'onnxruntime>=1.17,<2' python -m benchmarks.dexined_shadow \
  --model /path/to/edge_detection_dexined_2024sep.onnx \
  --output-dir "$(mktemp -d)"
```

The model's upstream license, fixed input/output shape, and source provenance
must be reviewed at the [OpenCV DexiNed model card](https://huggingface.co/opencv/edge_detection_dexined)
before anyone changes the pinned experiment. A different exported artifact is
a new candidate and needs its own identity, compatibility test, and scoring
record; it must not be treated as a transparent replacement.

## Isolated Canny/LSD product-path smoke check

The workers need NumPy, OpenCV, and scikit-image. A disposable environment
keeps benchmark dependencies separate from QGIS's Python:

```bash
python3 -m venv work/benchmark-runtime
work/benchmark-runtime/bin/python -m pip install \
  'opencv-python-headless>=4.8,<4.12' 'scikit-image>=0.21.0'

work/benchmark-runtime/bin/python -m benchmarks generate \
  benchmarks/data/runtime-template/manifest.json \
  --output work/runtime-smoke \
  --python-executable work/benchmark-runtime/bin/python

python3 -m benchmarks validate work/runtime-smoke/manifest.json
python3 -m benchmarks evaluate work/runtime-smoke/manifest.json \
  --output work/runtime-smoke-report --require-eligible
```

`runtime-template` contains schema-valid placeholders only so inputs can be
validated before generation. Do not evaluate the template as a measured run.
`generate` never edits it: verified inputs go to a private staging directory,
one fresh process runs per sample/method pair, and input/configuration/source
hashes, CPU state, repetition counts, and artifact metadata are checked against
the request. The finished manifest is reloaded and validated, then the dataset
is published with an atomic no-replace rename.

The current measured method ids describe the real hybrid implementations:

- `canny-adaptive-v1`: adaptive dark-line threshold + Gaussian/Canny + closing;
- `lsd-adaptive-v1`: OpenCV LSD + adaptive dark-line threshold + closing.

Both fix `edge_weight=0.5`, require scikit-image skeletonization, use one CPU
thread, and disable OpenCL. Dependency/backend failures and explicit fallbacks
remain structured execution records instead of becoming silent successes.

## Ink Live-Wire and conditional recovery methods

The registered comparison ids are deliberately separate contracts:

- `ink-livewire-v1` calls the legacy `EdgeDetector.detect_edges()` Ink path;
- `ink-livewire-v2` calls `detect_ink_evidence()`, consumes
  `LineEvidence.centerline`, and passes the full evidence object to bounded
  Live-Wire. It is the Smart Recovery **OFF** control;
- `efficientsam-ti-onnx-v1` remains the pure segmentation comparison;
- `ink-v2-effsam-recovery-v1` first builds the identical Ink-v2 champion. It
  runs the EfficientSAM encoder/decoder only when the product recovery gate
  marks that route low quality, then uses `build_corridor_cost_map()` and
  `arbitrate_routes()` to accept or reject the challenger.

Both Ink adapters freeze the 320-pixel Live-Wire window, 6-pixel target snap,
five-point endpoint-restored smoothing, and an explicit edge strength. Worker
request schema `archaeotrace-worker-request/2` adds optional `previous_xy` so
directional history can be measured. The worker still accepts schema v1
requests without that field, and their canonical prompt hashes remain byte-for-
byte compatible. Prompt hash provenance follows the carrying protocol rather
than field population: request /2 always hashes `archaeotrace-trace-prompt/2`,
even when `previous_xy` is omitted, while request /1 keeps prompt /1.

The hybrid recovery adapter derives its model prompt through the same
QGIS-free helper used by the plugin: anchor and target are the only positives,
with up to four clipped 10-pixel perpendicular negatives. `previous_xy` is
Live-Wire direction only, and `positive_xy`/`negative_xy` do not alter the
recovery model tensor. Runtime evidence and the centerline artifact bind the
SHA-256 of that actual derived tensor.

Recovery thresholds are not implied defaults. Every request contains all
`RecoveryConfig` fields in `recovery_thresholds`, the provisional policy id
`smart-recovery-gate-v1-provisional`, and the configuration SHA-256. Runtime
and artifact evidence separately record gate metrics/trigger, champion and
optional challenger route hashes, selected route, fallback or rejection
reason, and conditional segmentation evidence. An untriggered record is
invalid if it contains decoder evidence. These thresholds remain provisional
until calibration is completed on the public dataset below.

## Isolated EfficientSAM-Ti ONNX smoke check

EfficientSAM is a measured candidate, not the product default. Its official
encoder and decoder are not bundled. The `model fetch` command is the only
benchmark operation allowed to use the network; it downloads the immutable
upstream URLs into SHA-256 content-addressed objects and refuses redirects,
wrong lengths, wrong hashes, symlinks, and replacement of an existing object.
`status`, `verify`, and `generate` are offline-only.

```bash
python3 -m venv work/efficientsam-runtime
work/efficientsam-runtime/bin/python -m pip install \
  'onnxruntime>=1.17.0' 'opencv-python-headless>=4.8,<4.12' \
  'scikit-image>=0.21.0'

work/efficientsam-runtime/bin/python -m benchmarks model status \
  --model-cache work/model-cache
work/efficientsam-runtime/bin/python -m benchmarks model fetch \
  --model-cache work/model-cache
work/efficientsam-runtime/bin/python -m benchmarks model verify \
  --model-cache work/model-cache

work/efficientsam-runtime/bin/python -m benchmarks generate \
  benchmarks/data/efficientsam-runtime-template/manifest.json \
  --output work/efficientsam-runtime-smoke \
  --python-executable work/efficientsam-runtime/bin/python \
  --model-cache work/model-cache
python3 -m benchmarks evaluate \
  work/efficientsam-runtime-smoke/manifest.json \
  --output work/efficientsam-runtime-report --require-eligible
```

Generation re-hashes both model objects before creating staging and every
fresh worker reads verified bytes again before constructing ONNX Runtime
sessions. Both sessions must report only `CPUExecutionProvider`; intra-op and
inter-op threads are fixed to one with sequential execution and explicit
`ORT_ENABLE_ALL` graph optimization. These are read back independently from
the constructed encoder and decoder sessions rather than copied from the
requested settings. OpenCV's effective thread count and OpenCL state are also
read back before SAM mask postprocessing is allowed. The encoder is run once during per-image
preparation and reused across the warm-up and measured decoder/trace
repetitions. The EfficientSAM edge map is filled lazily by the first warm-up
and then reused. Runtime evidence records the bundle fingerprint, both artifact
hashes, upstream commit, provider lists, source hashes, versions, phase timing,
repeated output hashes, and peak RSS without recording the cache path in the
reproducibility identity.

Every generated artifact also binds the complete semantic prompt and the exact
float32 EfficientSAM point/label tensor ordering with separate SHA-256 values.
For every warm-up and measured prediction, runtime evidence records the three
predicted IoUs, selected maximum-IoU index, decoder time, and hashes of the IoU
tensor, selected logits, raw binary mask, and accepted postprocessed mask. The
artifact embeds the stable evidence from the first measured prediction; timing
is kept outside the artifact so repeated output hashes test model/result
determinism rather than clock equality. Private worker request/result files are
removed before publication, so an absolute local model-cache path cannot leak
into a generated dataset.

Latency is reported in three phases. `model_load_wall_ns` covers backend and
model construction. Per-image evidence covers decode, colour conversion, and
reusable setup such as the EfficientSAM encoder. The legacy
`wall_ns_samples`/`cpu_ns_samples` fields—and their clearer `prompt_*` report
aliases—cover only a warmed `predict(...)` call plus canonical centerline JSON
serialization. They exclude model/image setup, warm-up, artifact publication,
and file rehashing, so they are not full image-to-vector latency.

The prompt boundary is shared, but the implementations do different work
inside it: Canny/LSD recompute their edge and cost maps for every measured
prompt, while EfficientSAM reuses both its encoder embedding and the edge cache
filled during its first warm-up. When the worker supplies image-load and
warm-up evidence, reports also provide explicitly named image-first-prompt and
cold-worker-first-prompt estimates. Compare these phases separately; the
legacy `estimated_dataset_pass_ns` is retained for compatibility and means a
warm-prompt-only pass, with `estimated_warm_prompt_pass_ns` as its unambiguous
alias.

`efficientsam-runtime-template` is a 1024×1024 outlined-ellipse connectivity
fixture with start/end positive points and one explicit negative guide point.
It tests the real model-to-mask-to-centerline path only. Its score is not
historical-map accuracy evidence and cannot make the run publication-eligible.

## Canonical centerline artifact

Coordinates use source-image pixels, with origin at the top left and `(x, y)`
meaning `(column, row)`. Integer coordinates are pixel centers. Lines are
clipped to the declared canvas, rounded half-up, and rasterized with inclusive
one-pixel Bresenham segments without antialiasing.

```json
{
  "schema_version": "archaeotrace-centerline/1",
  "coordinate_space": "pixel_xy",
  "image_size": {"width": 512, "height": 512},
  "paths": [
    {
      "id": "target-contour",
      "closed": false,
      "points": [[12, 80], [31, 79], [54, 83]]
    }
  ]
}
```

Reference paths remain ordered so the evaluator can distinguish an endpoint
omission from an internal break. A prediction may contain multiple paths when
the trace is fragmented.

## Benchmark manifest guarantees

Schema `archaeotrace-contour-benchmark/1` requires:

- a fixed canvas of at most 1024 × 1024 pixels and a lossless PNG/PNM image
  whose dimensions match it;
- SHA-256 checksums for every image, reference, and successful prediction;
- dataset, sample, and method source/license metadata;
- the strata `map_type`, `print_state`, and `scan_quality`;
- start/end and optional point prompts in source-pixel coordinates;
- prompt SHA-256 evidence for generated results, plus exact point/label tensor
  and first-measured segmentation evidence for the EfficientSAM adapter;
- CPU device/provider type, actual backend, fallback/error status, timing
  repetitions, and peak-RSS fields for every method result;
- a structured CPU `provider_kind` with an exact provider name (`opencv` →
  `OpenCV CPU`, `onnxruntime` → `CPUExecutionProvider`, and so on);
- one warm-up, at least three matched wall/CPU/output-hash repetitions, and an
  explicit deterministic-output result;
- one shared Python/platform/CPU/thread fingerprint for every timing record;
- the same method set for every sample.

Absolute paths, parent-directory traversal, symlink escapes, checksum changes,
dimension mismatches, duplicate JSON keys, non-finite numbers, control
characters, and oversized inputs fail validation. Centerline and manifest JSON
is hashed from the same bounded bytes that are parsed; artifacts are rehashed
again immediately before scoring.

## Metrics

The primary score is macro `F1@3px`; JSON also records F1 at 1, 2, 3, and 5
pixels. The evaluator reports exact centerline Dice, bidirectional exact
Euclidean mean and nearest-rank p95 distances, connected components, endpoint
and branch zones, unmatched predicted and reference branch zones,
ordered-path coverage, fragments, and internal breaks. Reporting both sides
distinguishes a spurious junction from a junction the tracer failed to recover.

Both-empty traces score 1 for overlap but have null distance. A method failure
has null metrics and reduces completion rate and failure-adjusted macro F1.
JSON output never contains NaN or Infinity.

Schema v1 limits tolerances to 8 pixels, ordered rasterized path samples to
100,000 per artifact, and the whole manifest to 256 sample-method
evaluations. PNG files are checked through CRCs, complete chunks, bounded IDAT
decompression, and scanline filters; PNM headers and complete sample payloads
are also validated.

`eligible=true` means a result is complete, uses the requested backend, and
repeats deterministically under the manifest's shared local timing environment.
Imported data remains manifest-attested. The isolated generator instead copies
evidence emitted by the worker that performed the prediction: provider,
package/thread state, source-file and input/configuration hashes, timing, RSS,
and repeated output hashes. It also requires the published artifact to equal
the first measured output and to bind the same input, prompt, configuration,
backend, smoothing profile, and—in the SAM path—selected logits/masks/IoUs in
its metadata.

Neither 9×9 smoke fixture is an accuracy benchmark. They prove only that
validation, execution, tracing, and reporting are connected. Reports keep
`publication_ranking_eligible=false` until a licensed, stratified historical-map
dataset and review protocol exist.

## Public 8-sheet / 48-crop plan

[`data/public-8x6-template/dataset-plan.json`](data/public-8x6-template/dataset-plan.json)
is an incrementally materialized, rights-safe plan. It reserves eight
independent source sheets and six ordered-reference crops per sheet, split at
sheet level into four calibration and four frozen holdout sheets. Each split
contains two
`usgs_htmc` and two `korea_rights_cleared` sources. The eight fixed failure
strata each occur three times per split (six times overall): clean dark curve,
thick/scale variation, faded/broken line, coloured line, text/number crossing,
dense parallel lines, stain/fold/bleed, and straight/grid distractors.

Validate the structural template offline:

```bash
python3 -c "from benchmarks.public_dataset import validate_public_dataset_plan as v; print(v('benchmarks/data/public-8x6-template/dataset-plan.json'))"
```

The companion
[`public-dataset-plan-v1.schema.json`](schemas/public-dataset-plan-v1.schema.json)
documents the JSON shape. `validate_public_dataset_plan()` additionally checks
the distribution and leakage constraints JSON Schema cannot express. It never
downloads anything. All eight sheets are staged locally, each with its
rights/provenance snapshot, six exact lossless source crops, prompt-v2 records
and ordered-reference drafts hash-bound in the plan:

| Slot | Split | Source | Stored source raster |
| --- | --- | --- | --- |
| `cal-01` | calibration | USGS HTMC East Denver, Colorado, 1890, 1:125,000 | original GeoTIFF |
| `cal-02` | calibration | USGS HTMC Broad Brook, Connecticut, 1953, 1:24,000 (scan 330484) | original GeoTIFF |
| `cal-03` | calibration | AMS L751 Uijongbu 6627 III, 1951 (ANU `1885/195376`) | lossless PNG window |
| `cal-04` | calibration | AMS L751 Chip'o-ri 6628 II, 1951 (ANU `1885/195374`) | lossless PNG window |
| `hold-01` | holdout | USGS HTMC Thirteenth Lake, New York, 1898, 1:62,500 (scan 140006) | original GeoTIFF |
| `hold-02` | holdout | USGS HTMC Fort Bliss, Texas, 1945, 1:62,500 (scan 108210) | original GeoTIFF |
| `hold-03` | holdout | AMS L751 Yongdam 6621 I, 1951 (ANU `1885/195378`) | lossless PNG window |
| `hold-04` | holdout | AMS L751 Osan-ni 6625 III, 1951 (ANU `1885/195377`) | lossless PNG window |

The U.S. Army Map Service Korea 1:50,000 sheets come from the ANU Open
Research repository, whose item records state "Copyright Expired" and "Open
Access". Their original 300 dpi TIFFs are over 100 MB, so each stored source
raster is a lossless PNG window of the original containing all six crops. The
rights snapshot records the original's size, MD5 and SHA-256 and the window
rectangle, so the window can be rebuilt from the repository file. The USGS
GeoTIFFs are stored byte for byte; their snapshots record the object URL,
size, ETag and SHA-256.

The three USGS sheets after `cal-01` were chosen by a seeded procedure. The
filename constraints for each slot, taken from
[#6](https://github.com/lzpxilfe/AI-Vectorizer-for-Archaeology/issues/6), were
fixed in [`selection/usgs-constraints.json`](data/public-8x6-template/selection/usgs-constraints.json)
before any candidate was viewed. [`selection/select_usgs.py`](data/public-8x6-template/selection/select_usgs.py)
orders the matching objects of the public HTMC bucket by
`sha256(seed:slot:key)`; candidates were inspected in that order and the first
to pass the slot's visual check was taken.
[`selection/usgs-selection.json`](data/public-8x6-template/selection/usgs-selection.json)
lists every inspected candidate with its verdict and reason, and the bucket
listing used is kept as `selection/htmc-listing-2026-11-29.tsv.gz`, so the
order can be reproduced offline:

```bash
cd benchmarks/data/public-8x6-template/selection
python3 select_usgs.py order htmc-listing-2026-11-29.tsv.gz 4
```

Crop positions inside a selected sheet were chosen by eye so that each crop
holds a line of its assigned stratum; that step is not seeded.

All 48 drafts start from waypoints picked by eye on enlarged views of each
crop (the first hand-placed `cal-01` drafts were replaced the same way).
[`drafting/draft_references.py`](data/public-8x6-template/drafting/draft_references.py)
joins them with a minimum-cost path over a colour mask of the target ink, so
each line sits on the printed ink. Masks exist for brown, faint brown, olive,
brown over woodland tint, brown under a red overprint, blue, pale blue, thin
blue, double-line water, black line work, and any line darker than its local
background; black grid, black text and red overprint are never part of a
brown or blue mask. A double-line road is centred between its two casings.
Stretches hidden under labels are straight joins, and the
waypoints are kept in `drafting/waypoints.json`. No ArchaeoTrace tracing code
was run. Because the joins are minimum-cost paths, the drafts share an
assumption with Live-Wire style tracers, which is one more reason they need
independent review before any ranking. All reference drafts deliberately remain
`unreviewed`/`pending`, so the whole plan still reports `materialized=false`
and `publication_ranking_eligible=false`. Progress is tracked in
[#6](https://github.com/lzpxilfe/AI-Vectorizer-for-Archaeology/issues/6).

Lines are checked by people answering only yes or no
([guide](../docs/BENCHMARK_REVIEW.md)). `python3 -m benchmarks.review_verdicts
site PLAN OUT_DIR` builds a static bilingual page (deployed to GitHub Pages on
push) where a reviewer zooms into each line, answers, marks the place and
reason for a no, and downloads a JSON result file; no account or install is
needed. `python3 -m benchmarks.review_verdicts import PLAN FILE.json` stores
the file verbatim under `review/submissions/` and recomputes every annotation
from all stored files: a line is accepted when two different people said yes
to the same geometry (bound by a hash of its points) and nobody said no. A no
sends the line to be redrawn, either through `drafting/` or with the QGIS
redraw kit (`python3 -m benchmarks.review_kit export PLAN SHEET OUT_DIR`, then
`import PLAN KIT.gpkg`); a redrawn line starts again with no verdicts. Both
imports keep a change only if the plan validator and the affected sheets'
asset checks pass again, and need only the standard library.

With Pillow installed, verify that every staged PNG is pixel-for-pixel equal
to its declared source-raster rectangle and that each draft reference runs from
the recorded prompt start to end:

```bash
python3 -m benchmarks.public_assets benchmarks/data/public-8x6-template/dataset-plan.json
```

This pass is also offline. It is separate from the dependency-free structural
validator so a clean QGIS installation does not need a TIFF codec merely to
read the plan.

Before a materialized plan is accepted, every source must have an open/public-
domain rights status, publisher/date or sheet id, source and rights-statement
URLs, a locally captured rights-text snapshot and hash, a source-raster hash,
and a structured immutable `provenance_id` whose authority/namespace/value is
globally unique across both splits. Every crop must have source
`x,y,width,height`, the matching explicit `source_tile_origin_xy=[x,y]`, hashed
local image and exactly one open, in-bounds ordered reference, a bounded prompt
explicitly marked `schema_version=archaeotrace-trace-prompt/2`, and completed
approval from named, distinct reviewer and adjudicator identities.
Ink v2/Recovery worker evidence binds that origin together with the image hash
so an identical PNG cannot silently move to a different normalization tile.
Run both the asset verifier above and the structural validator with
`require_materialized=True` for that gate. Calibration can tune the provisional
recovery thresholds; the frozen holdout cannot be used for tuning.

Do not fill a source slot with rights-unclear material or the restricted-
distribution Library of Congress L851 collection. A public URL by itself is
not redistribution permission; retain the item-level rights evidence and its
local snapshot.

## Adding real cases

1. Use lossless, legally redistributable crops. Keep source URL and license per
   sample.
2. Annotate the target contour as an ordered final line, not a thick region
   mask.
3. Record prompts before running any method so every adapter receives the same
   user intent. `start_xy` and `end_xy` are always positive SAM points;
   `positive_xy` contains only additional guides and must not repeat them.
4. Split cases by map type, print condition, and scan quality before selecting
   models.
5. Generate predictions with `python3 -m benchmarks generate`; do not paste
   timing/provider values into a manifest by hand.
6. Add all file hashes to the manifest and run `validate` before evaluation.

PNG crops under `benchmarks/data/` are explicitly allowed by `.gitignore`; the
repository-wide PNG ignore remains in place for unrelated local images.
