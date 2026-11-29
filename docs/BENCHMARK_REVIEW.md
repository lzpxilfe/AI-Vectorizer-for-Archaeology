# Public benchmark review and adjudication

공개 벤치마크(8개 도엽 × 6개 crop)의 중심선 초안을 사람이 검수하고 판정하는 절차입니다.
English follows the Korean section.

## 한국어

### 왜 필요한가

48개 crop의 중심선은 모두 초안(`draft_unreviewed`)입니다. 두 사람이 따로 확인하기
전에는 어떤 추적 방법의 순위도 발표할 수 없습니다. 한 crop이 채택되려면 검수자가
`approved`로 승인하고, 검수자와 **다른** 판정자가 `accepted`로 채택해야 합니다.

### 역할

- 유지관리자: 도엽별 kit를 만들어 보내고, 돌려받은 kit를 plan에 반영해 commit합니다.
- 검수자: QGIS에서 선을 인쇄된 선에 맞추고 승인 또는 반려합니다.
- 판정자: 선은 고치지 않고 검수 결과를 채택 또는 반려합니다. 반려된 선은 다시 검수로
  돌아갑니다.

검수자와 판정자는 이름이나 ORCID로 기록되며, 공개 저장소의 review log에 남습니다.
동의한 사람만 참여시켜 주세요. 검수 중에는 이 crop으로 추적 방법을 조정하거나
시험하지 않습니다. 특히 `hold-*` 도엽은 동결된 holdout입니다.

### 검수자 작업 (도엽 하나에 20-40분)

1. 받은 폴더의 `<도엽>-review.qgz`를 QGIS 3.22 이상에서 엽니다.
2. `review_lines`의 분홍 선 6개를 하나씩 봅니다. 선을 클릭해 속성 창에서
   `target_description`(따라야 할 인쇄 선 설명)을 읽습니다.
3. 크게 확대해 선이 잉크 가운데를 따라가는지 확인합니다. 하늘색 점선
   `original_lines`는 처음 초안이며 고칠 수 없습니다. 초록 점은 시작, 빨강 점은 끝입니다.
4. 어긋난 곳이 있으면 편집을 켜고 Vertex Tool로 꼭짓점을 옮기거나 더하거나 지웁니다.
   crop마다 선 하나만 둡니다. 선을 나누거나 지우거나 새로 그리지 않습니다.
5. `reviewer_id`, `review_status`(`approved` 또는 `rejected`), 필요하면
   `review_note`를 적고 저장합니다.
6. `.gpkg` 파일 하나만 돌려보냅니다.

`approved`는 설명한 인쇄 선을 처음부터 끝까지 잉크 가운데로 따라간다는 뜻입니다.
글자에 가려진 구간은 글자를 가로지르는 직선이어도 됩니다. 설명한 선을 이 crop에서
따라갈 수 없으면 `rejected`로 두고 이유를 적습니다.

### 판정자 작업

`<도엽>-adjudication.qgz`를 엽니다. 선과 검수 필드는 고칠 수 없고
`adjudicator_id`, `adjudication_status`(`accepted` 또는 `rejected`),
`adjudication_note`만 적습니다. 검수자가 승인한 선만 채택할 수 있습니다.

### 유지관리자 명령

```bash
P=benchmarks/data/public-8x6-template/dataset-plan.json
python3 -m benchmarks.review_kit export $P hold-03 review OUT_DIR
python3 -m benchmarks.review_kit import $P returned/hold-03-review.gpkg
python3 -m benchmarks.review_kit export $P hold-03 adjudication OUT_DIR
python3 -m benchmarks.review_kit import $P returned/hold-03-adjudication.gpkg
```

QGIS Python이 있으면 export가 `.qgz` 프로젝트도 만듭니다. 없으면
`python3 -m benchmarks.review_kit project KIT.gpkg`를 QGIS Python으로 따로 실행합니다.
import는 표준 Python만으로 동작합니다.

import는 다음을 거부하고 plan을 바꾸지 않습니다: 빠지거나 겹친 선, crop 밖 꼭짓점,
닫힌 선, 상태 없이 고친 선, 이름 없는 승인, 판정 중 선·검수 필드 수정, 검수자와 같은
판정자, 승인되지 않은 선의 채택, 내보낸 뒤 plan이 바뀐 kit. 반영하면 중심선 JSON,
prompt 시작·끝(필요하면 `previous_xy`), 해시, `review-log/<도엽>.json`을 함께 갱신하고
plan 구조 검사와 해당 도엽의 픽셀·중심선 검사를 다시 통과해야만 저장합니다. 새 검수를
반영한 crop은 판정이 `pending`으로 돌아갑니다.

48개가 모두 채택되어도 `publication_ranking_eligible`은 따로 결정해 바꿔야 합니다.

## English

### Why

All 48 centerlines are drafts (`draft_unreviewed`). No ranking of tracing
methods may be published before two people have checked them. A crop is
accepted only when a reviewer marks it `approved` and a **different**
adjudicator marks it `accepted`.

### Roles

- Maintainer: exports one kit per sheet, imports the returned kit into the
  plan and commits the result.
- Reviewer: fits each line to the printed line in QGIS and approves or
  rejects it.
- Adjudicator: does not edit lines; accepts or rejects each reviewed line. A
  rejected line goes back to review.

Reviewers and adjudicators are recorded by name or ORCID in the public review
log; involve only people who agree to that. Do not tune or test a tracing
method on these crops while reviewing; the `hold-*` sheets are a frozen
holdout.

### Reviewer steps (20-40 minutes per sheet)

1. Open `<sheet>-review.qgz` in QGIS 3.22 or later.
2. Go through the six magenta lines in `review_lines`. Click one and read
   `target_description`, which names the printed line to follow.
3. Zoom in and check that the line runs along the centre of the ink. The
   dashed cyan `original_lines` layer keeps the first draft and cannot be
   edited. Green marks the start, red the end.
4. Where the line leaves the ink, switch on editing and move, add or delete
   vertices with the Vertex Tool. Keep one line per crop; do not split,
   delete or redraw it.
5. Fill in `reviewer_id`, `review_status` (`approved` or `rejected`) and,
   if useful, `review_note`, then save.
6. Send back the `.gpkg` file only.

`approved` means that the line follows the described printed line along the
centre of its ink from start to end. Where the line is hidden under a label, a
straight join across the label is acceptable. If the described line cannot be
followed in the crop, mark it `rejected` and say why.

### Adjudicator steps

Open `<sheet>-adjudication.qgz`. Lines and review fields are read-only; fill
in `adjudicator_id`, `adjudication_status` (`accepted` or `rejected`) and
`adjudication_note`. Only a line the reviewer approved can be accepted.

### Maintainer commands

See the Korean section for the commands. Export also writes the `.qgz`
project when the QGIS Python bindings are importable; otherwise run
`python3 -m benchmarks.review_kit project KIT.gpkg` with QGIS's Python.
Import needs only the standard library.

Import refuses, without changing the plan: missing or duplicate lines,
vertices outside the crop, closed lines, edited lines without a status,
approvals without a name, edits to lines or review fields during
adjudication, an adjudicator who is also the reviewer, acceptance of a line
that was not approved, and kits exported before the plan last changed. When
it applies a kit it updates the centerline JSON, the prompt start and end
(and `previous_xy`), the hashes and `review-log/<sheet>.json` together, and
writes them only if the plan validator and the pixel and centerline checks for
that sheet pass again. A crop with a new review goes back to `pending`
adjudication.

Even with all 48 crops accepted, `publication_ranking_eligible` stays a
separate, explicit decision.
