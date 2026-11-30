# Public benchmark line check

공개 벤치마크(8개 도엽 × 6개 crop)의 중심선 초안을 사람이 확인하는 절차입니다.
English follows the Korean section.

## 한국어

### 규칙

- 확인하는 사람은 선마다 **맞다 / 아니다** 하나만 답합니다. 선을 직접 고치지 않습니다.
- '맞다'의 기준은 세 가지입니다.
  1. **같은 선:** 설명한 선을 처음부터 끝까지 따라가고, 옆 선으로 넘어가지 않는다.
  2. **잉크 위:** 확대해도 잉크에서 눈에 띄게 벗어난 구간이 없다. 글자에 가려진
     곳은 직선으로 건너도 된다.
  3. **시작과 끝:** 초록 점에서 시작해 빨간 점에서 끝나며, 군더더기 꼬리나 끊긴 곳이
     없다.
- '아니다'이면 지도에서 문제 위치를 하나 이상 누르고 이유를 고릅니다(옆 선으로
  넘어감, 잉크에서 벗어남, 설명과 다른 선, 시작·끝이 잘못됨, 기타). '기타'는 메모가
  필요합니다.
- 두 사람이 서로의 답을 모른 채 따로 봅니다. **서로 다른 두 사람이 같은 선에 '맞다'라고
  하고 '아니다'가 하나도 없을 때만** 채택됩니다.
- '아니다'가 하나라도 있으면 선을 다시 그립니다. 다시 그린 선은 기하가 바뀌므로 이전
  답은 효력이 없어지고 처음부터 두 사람의 확인을 다시 받습니다.
- plan에는 첫째 확인자가 `reviewer_id`, 둘째 확인자가 `adjudicator_id`로 기록됩니다.
  논문에는 두 사람의 일치율을 보고할 수 있습니다.

확인한 사람의 이름(과 ORCID)은 공개 저장소에 남습니다. 확인 페이지에서 동의를 받은
경우에만 결과를 받습니다. 이 crop으로 추적 도구를 만들거나 조정하지 않도록 안내합니다.
특히 `hold-*` 도엽은 동결된 holdout입니다.

### 확인하는 사람

1. 받은 링크(웹 페이지)를 엽니다. GitHub 계정이나 설치가 필요 없습니다.
2. 이름을 적고 공개 기록에 동의한 뒤 시작합니다. ORCID는 선택입니다.
3. 선마다 확대해 보고 **맞다** 또는 **아니다**를 누릅니다. 단축키는 `Y`, `N`,
   선 숨기기 `L`, 이동 `←` `→`입니다.
4. 원하는 만큼 한 뒤 **결과 파일 받기**를 눌러 받은 JSON 파일을 부탁한 사람에게
   보냅니다. 중간에 보내고 나중에 더 보내도 됩니다. 진행 상황은 그 브라우저에만
   저장됩니다.

데스크톱이 가장 편합니다. 휴대폰으로도 확인과 위치 표시는 할 수 있습니다.

### 유지관리자

```bash
P=benchmarks/data/public-8x6-template/dataset-plan.json

# 확인 페이지 만들기 (main에 push하면 GitHub Pages로도 배포)
python3 -m benchmarks.review_verdicts site $P OUT_DIR

# 받은 결과 파일 반영 (그대로 review/submissions/에 보관)
python3 -m benchmarks.review_verdicts import $P archaeotrace-review-*.json

# 상태와 다시 그릴 선 목록
python3 -m benchmarks.review_verdicts status $P
```

import는 파일을 고치지 않고 내용 해시를 이름으로 `review/submissions/`에 그대로
저장한 뒤, 저장된 모든 결과로 plan의 annotation과 중심선 metadata를 다시 계산합니다.
같은 파일을 두 번 넣어도 바뀌는 것이 없습니다. 형식이 틀렸거나 동의가 없거나 crop 밖을
표시한 결과는 거부하고 아무것도 바꾸지 않습니다. 같은 사람(ORCID, 없으면 대소문자·공백을
무시한 이름)이 여러 번 답하면 가장 늦은 답만 셉니다. 저장 후 plan 검사와 바뀐 도엽의
픽셀·중심선 검사를 다시 통과해야만 반영됩니다.

이미 채택된 선과 다시 그려야 할 선은 확인 페이지에 나오지 않습니다. 페이지는 결과를
반영할 때마다 다시 만들어야 그 상태가 반영됩니다(Pages workflow가 push마다 다시
만듭니다).

**다시 그리기.** `status`가 보여 주는 문제 위치를 보고 `drafting/waypoints.json`의
waypoint를 고쳐 `drafting/draft_references.py`로 다시 만들거나, QGIS에서 직접 고칩니다.

```bash
python3 -m benchmarks.review_kit export $P cal-02 OUT_DIR   # 선, crop, 표시된 문제 위치
python3 -m benchmarks.review_kit import $P OUT_DIR/cal-02-redraw/cal-02-redraw.gpkg
```

QGIS kit은 선의 꼭짓점과 `redraw_note`만 고칠 수 있게 열립니다. import는 바뀐 선의
중심선 JSON, prompt 시작·끝·`previous_xy`, 해시를 함께 갱신하고 고친 이력을 남깁니다.
QGIS Python이 있으면 export가 `.qgz` 프로젝트도 만들고, import는 표준 Python만으로
동작합니다.

48개가 모두 채택되어도 `publication_ranking_eligible`은 따로 결정해 바꿉니다.

## English

### Rules

- A reviewer answers **yes** or **no** for each line and does not edit it.
- A yes needs three things:
  1. **Same line:** it follows the described line from start to end and never
     jumps to a neighbouring line.
  2. **On the ink:** zoomed in, no stretch clearly leaves the ink. A straight
     join across a label that hides the line is fine.
  3. **Start and end:** it starts at the green dot and ends at the red dot,
     with no stray tail and no break.
- For a no, the reviewer marks one or more places on the map and picks a
  reason for each (jumps to another line, leaves the ink, not the described
  line, wrong start or end, other). "Other" needs a note.
- Two people answer independently, without seeing each other's answers. A
  line is accepted **only when two different people said yes to the same
  geometry and nobody said no.**
- Any no sends the line to be redrawn. A redrawn line has a new geometry, so
  earlier answers no longer count and it needs two new yes answers.
- In the plan the first person is recorded as `reviewer_id` and the second
  as `adjudicator_id`. The paper can report the agreement between them.

Reviewers' names (and ORCIDs) are recorded in the public repository; the page
asks for consent before a result can be produced. Reviewers are asked not to
use the crops to build or tune tracing tools; the `hold-*` sheets are a frozen
holdout.

### Reviewers

1. Open the link (a web page). No GitHub account or installation is needed.
2. Enter your name, agree to the public record and start. ORCID is optional.
3. Zoom into each line and press **Yes** or **No**. Keys: `Y`, `N`, `L` to
   hide the line, `←` `→` to move.
4. Do as many as you like, press **Download result file** and send the JSON
   file to the person who asked you. A partial file now and a fuller one later
   is fine. Progress is kept in that browser only.

A desktop browser is easiest; answering and marking also work on a phone.

### Maintainer

See the commands in the Korean section. Import stores each result file
verbatim under `review/submissions/`, named by its content hash, and
recomputes every plan annotation and centerline status from all stored
files, so importing the same file twice changes nothing. Files with a wrong
format, no consent or marks outside the crop are refused and change nothing.
When the same person (ORCID, or else the name ignoring case and spacing)
answers more than once, only the latest answer counts. Changes are kept only
if the plan validator and the asset checks for the affected sheets pass again.

Accepted lines and lines waiting to be redrawn are left off the review page;
rebuild the page after importing (the Pages workflow does so on every push).

**Redrawing.** Use the marks listed by `status`, then either adjust the
waypoints in `drafting/waypoints.json` and rebuild with
`drafting/draft_references.py`, or edit the line in QGIS with the redraw kit.
The kit opens with only the line vertices and `redraw_note` editable. Import
updates the centerline JSON, the prompt start, end and `previous_xy`, and the
hashes together, and records the change. Export also writes the `.qgz` project
when QGIS's Python is available; import needs only the standard library.

Even with all 48 crops accepted, `publication_ranking_eligible` stays a
separate, explicit decision.
