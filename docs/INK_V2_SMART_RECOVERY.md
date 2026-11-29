# Ink Centerline v2와 Smart Recovery

이 문서는 2026-09-09 공개한 experimental `0.1.6`의 차세대 추적 경로를 설명합니다. QGIS
저장소에 2026-08-26 공개된 experimental `0.1.5` artifact와 Ink v1 기준선은
그대로 보존합니다. 현재 후보 ZIP은
[`RELEASE_READINESS_0.1.6.md`](RELEASE_READINESS_0.1.6.md), 공식 0.1.5와 과거
repository-local 후보는 [`RELEASE_READINESS_0.1.5.md`](RELEASE_READINESS_0.1.5.md)에서
분리합니다. 새 정확도
수치나 다른 서비스보다
우수하다는 주장은 공개 실지도 holdout이 완성되고 사전 정의된 gate를 통과하기 전에는
하지 않습니다.

## 설계 원칙

Ink Centerline은 항상 첫 번째 경로인 **champion**입니다. EfficientSAM-Ti는 Ink가
약하다고 판단된 구간에서만 의미 영역을 제안하는 **challenger provider**입니다.
SAM의 mask를 선으로 바로 저장하거나 Ink와 이진 OR하지 않습니다.

```text
Ink v2 evidence → bounded Live-Wire champion
                         │
                         ├─ confident → Ink 유지
                         │
                         └─ low confidence 또는 명시적 Retry
                              → EfficientSAM corridor
                              → continuous Ink+corridor cost
                              → challenger
                              → 안전 arbiter
                                   ├─ accept → Enhanced
                                   └─ reject/error/cancel → Ink fallback
```

Smart Recovery는 기본적으로 꺼져 있습니다. 모델 설치와 기능 활성화는 서로 다른
명시적 사용자 동작이며, 추적 중에는 네트워크를 사용하지 않습니다.

## Ink v2 evidence

`core/line_evidence.py`의 `LineEvidence`는 QGIS와 분리된 불변 NumPy 계약입니다.

- `center_score`: `[0, 1]` 범위의 연속 guide score. 보정된 확률이 아닙니다.
- `centerline`: 기존 snap과 미리보기에 사용할 한 픽셀 이진 중심선
- `tangent_x`, `tangent_y`, `coherence`: Live-Wire 방향 비용
- `scale_px`: 각 위치에서 가장 강한 black top-hat scale

`EdgeDetector.detect_ink_evidence()`는 9·15·31px black top-hat, 명도와 RGB 채널
증거, source-grid 기준 고정 tile과 halo 정규화를 결합합니다. 기존
`detect_edges(method="ink")`는 `0.1.5` 회귀 비교를 위해 변경하지 않았습니다.

필터와 tile 단위는 cache pixel이 아니라 source pixel입니다. UI는 보이는 범위가
걸친 128px tile core를 먼저 완성한 뒤, 16px response halo와 31px 필터의 15px
반경을 합친 31px source context를 읽습니다. 각 tile은 이 raw-response halo만으로
threshold·호환 중심선·방향장을 독립 계산하므로, 완전한 core는 겹치는 cache
read에서도 같은 배열을 냅니다.

현재 이 계약을 제품에서 활성화하는 입력은 고정 dtype 범위를 가진 native integer
raster입니다. block별 min/max stretch가 필요한 float raster와, halo 포함 범위가
1000×1000px을 넘어 native-resolution cache를 만들 수 없는 축척에서는 두 좌표계를
섞어 근사하지 않습니다. UI가 구체적인 `Ink fallback` 사유를 표시하고 기존 Ink v1을
유지합니다. 지원되는 integer raster에서는 충분히 확대하면 v2가 source-grid에서
다시 활성화됩니다. Recovery 입력은 추가로 native `Byte` raster만 허용합니다.
`UInt16` 등 더 넓은 정수형에서는 범위 전체를 8-bit로 축소해 실제 0–255 잉크를
검게 뭉개는 대신 Ink v2 champion만 유지하고 구체적인 fallback 사유를 표시합니다.

v1 fallback은 이 확장 block을 재사용하지 않습니다. UI가 0.1.5와 같은 visible
extent·resampling·8-bit 변환을 별도로 읽어 task에 보관하고, v2가 성공했을 때만
확장 cache를 게시합니다. v2 비활성·오류·취소에서는 visible v1 image, mask,
transform을 그대로 게시하므로 넓어진 문맥이 기준선 결과를 바꾸지 않습니다.

Live-Wire의 `evidence=None`은 기존 계산을 그대로 사용합니다. evidence가 있으면
연속 중심 score와 미리 계산된 축 방향을 직접 사용합니다. 이 경로에서는 거리 변환,
명암 정규화, Gaussian/Sobel과 구조 텐서를 다시 계산하지 않습니다. 기존 320px 제한
창, 진행 방향 bias, endpoint snap, 최대 우회율과 0–100% geometry blend는 유지됩니다.

### Colored contour continuity bridge (Unreleased)

등고선의 일부가 `289` 같은 표고 숫자 아래에서 **실제로 인쇄되지 않은** 경우,
검은 글자와 가까운 평행선이 빈 구간보다 싸게 평가될 수 있습니다. Ink v2 Live-Wire는
이 경우에만 anchor-bound virtual support를 후보로 만듭니다. anchor가 비중성 RGB 색을
가져야 하고, anchor가 속한 centerline component의 endpoint와 다른 component endpoint가
같은 색·축 방향을 보이며 12–96 source pixel 사이여야 합니다. 많은 후보 endpoint가
있는 교차부는 모호하므로 자동으로 포기합니다.

선택되면 두 endpoint의 제한된 tangent를 이용한 작은 Hermite bridge를 **Live-Wire 비용
창 내부에만** 연속 score로 추가합니다. `LineEvidence` 배열, detector의 binary
`centerline`, 저장될 vector line, 0.1.5 `evidence=None` 경로는 전혀 바꾸지 않습니다.
따라서 preview와 확정은 같은 tree를 쓰고, grayscale/neutral contour·색 불일치·oversized
gap은 이전 Ink route를 그대로 사용합니다. 이는 문자 인식, model download, telemetry,
또는 mask OR가 아닙니다.

### Manual neutral-contour bridge (Unreleased)

검은·갈색 등고선은 색만으로 같은 선의 양끝을 판정할 수 없으므로 자동 bridge를 만들지
않습니다. 대신 사용자는 공백 전 anchor를 확정하고 반대편 선 위에 커서를 둔 뒤
`G`를 누릅니다 (`⤴ 라벨 공백 연결`, 실험적). 제품과 benchmark는 같은
`sample_manual_gap_tangent()`를 먼저 사용합니다. 반경 3 source pixel 원 안에서 score와
coherence가 충분한 가까운 중심선을 우선하고, 비슷한 거리의 방향이 35° 이상 충돌하면
거부합니다. 이 단계가 숫자 획 때문에 실패하면 `sample_manual_gap_bridge_tangents()`가
두 명시적 endpoint에서 **공백 반대편**만 향하는 12px one-sided 중심선 지지를 검사합니다.
가장 가까운 8-connected 중심선 하나만 사용합니다. 끊어진 조각의 길이는 합치지 않고,
다른 component가 최근접 거리 + 1px 이내에 있으면 거부합니다. 한 component 안에서도
연속된 두 1px 진행 구간에서 가로 폭이 2.5px를 넘으면 지속적인 분기로 보고 거부합니다.
공백 안의 숫자 쪽은 탐색하지 않고, 양쪽 모두 가까운 지지, 4px 이상 span, 80% 이상의
주축 집중도와 45° 이내의 chord 정렬을 만족할 때만 fallback 방향을 사용합니다. 따라서
평행선만 있거나 지지가 퍼지면 여전히 거부합니다. 3–128px의 Hermite 곡선에 현재 보조
강도를 적용하며, 1.25배 우회 제한과 cache 경계를 검사합니다.

이 preview는 green segment일 뿐입니다. 사용자가 같은 반대편 endpoint를 다시 클릭해야
일반 anchor처럼 edit buffer 후보에 들어갑니다. 끝점 허용 오차는 화면 2px와 원본 2px
둘 다 만족해야 합니다. 커서 이동 중에도 유지되며 `Esc` 또는 다른 위치 클릭으로
취소합니다. proposal은 cache generation, 확정 anchor와 표시된 전체 경로에 결속됩니다.
늦은 Live-Wire 결과는 tree만 보관하고 proposal을 덮어쓰지 않으며, proposal을 확인하는
동안에는 Smart Recovery 재시도를 시작하지 않습니다. 기존 Ink evidence를 읽으며 추가
model·OCR·network 호출은 없습니다.

이전 `manual_gap_shadow`의 0.67px 결과는 고정 tangent를 넣은 기하 테스트였습니다.
현재 benchmark는 실제 evidence에서 방향을 추정하고 동일 endpoint 구간끼리 비교합니다.
기존의 글자에 붙은 prompt는 방향 충돌로 거부될 수 있으며, 이때 Ink 원래 경로와 hash가
동일한지 검사합니다. 합성 테스트 통과는 고지도 holdout이나 사용자 작업 속도 검증을
대체하지 않습니다.

## Manual Avoid Guidance (Unreleased)

Ink 경로가 문자·기호·오염 얼룩을 따라가려 할 때, 추적 중 `Alt`를 누른 채 두 번
클릭해 사각형을 지정할 수 있습니다. 주황색 outline은 현재 선에만 존재하는
session-only 선택이며, `Alt+Backspace`로 마지막 선택을, `Alt+Shift+Backspace`로
모든 선택을 지웁니다.

`core/trace_guidance.py`의 `TraceGuidance`는 `LineEvidence`와 별개의 immutable
NumPy 계약입니다. `avoidance_score`는 `[0,1]` 범위의 **soft cost**이고 hard mask가
아닙니다. Live-Wire는 이 영역을 통과할 수 있으나, Ink 지지가 비슷한 우회로가 있을
때 그것을 선호합니다. 이 선택은 raster CRS로만 잠시 보관되고 현재 cache의 픽셀
격자로 다시 투영되므로 pan/zoom에 따라 stale array를 재사용하지 않습니다.

Manual Avoid Guidance는 0% assist, Freehand, SAM-backed Auto Path를 변경하지 않습니다.
Smart Recovery를 사용하면 같은 immutable guidance crop을 corridor cost map에도 더해
challenger가 사용자의 회피 선택을 무시하지 않게 합니다. 이 비용은 Live-Wire와 마찬가지로
finite soft prior일 뿐 hard barrier가 아니며, model mask를 선으로 저장하거나 Ink와 OR하지
않습니다. 따라서 Recovery 오류·취소·arbiter 거부에서는 기존 Ink champion이 그대로 남습니다.

이 추상화는 향후 PP-OCR 같은 text detector의 optional local output도 같은 soft
prior로 평가할 수 있게 만들지만, 이번 변경은 OCR model·자동 다운로드·원격 추론·
사용자 지도 수집을 추가하지 않습니다. 그런 provider는 별도 pin/라이선스/benchmark
gate와 parallel-line failure 검증을 통과한 뒤에만 연결합니다.

## Recovery gate와 안전 arbiter

`core/smart_recovery.py`는 모델이나 QGIS를 import하지 않는 정책 계층입니다.

- gate 입력: 경로의 하위 10% Ink 지지도, 평균 지지도, 가장 긴 저지지도 run,
  coherence, detour ratio, branch density와 endpoint error
- corridor 결합: 강한 Ink는 mask 밖에서도 낮은 비용을 유지하고, 약한 구간에서만
  mask 바깥 비용을 높임
- arbiter: endpoint, 탐색 범위, detour, 강한 Ink 보존율, 경로 간 p95 거리와 실제
  약한 구간 개선을 모두 검사

현재 정책 ID는 `smart-recovery-gate-v1-provisional`입니다. 모든 임계값은 canonical
JSON SHA-256과 함께 benchmark evidence에 기록됩니다. 24개 calibration crop에서
임계값을 고정하고 24개 locked holdout을 실행하기 전까지는 provisional 표시를
제거하지 않습니다.

EfficientSAM 제품 adapter는 content-addressed encoder/decoder를 매번 크기와 SHA-256으로
검증한 뒤 CPU ONNX Runtime으로만 엽니다. 41MB bundle hashing과 ONNX session 생성도
취소·generation 검사를 갖춘 별도 `QgsTask`에서 수행하므로 checkbox나 trace 시작이
UI thread를 막지 않습니다. 준비 중에는 Ink만 즉시 시작하며, 현재 task에 검증된
engine이 도착한 뒤에만 Recovery를 활성화합니다. 모델 없음, 손상, dependency 부재,
NaN·shape 오류, task 취소 또는 stale cache에서는 challenger를 채택하지 않습니다.
손상된 regular content-addressed object는 사용자가 `Repair Recovery Model`을 누른
경우에만 격리·재검증하고, 다운로드 실패나 취소에서는 미완료 파일의 손상본을 복원합니다.
이미 hash 검증·게시된 replacement는 다른 process가 사용할 수 있으므로 되돌리지 않고,
미완료 object만 원래 손상본으로 복원합니다. symlink·directory 같은 unsafe cache
object와 Windows junction/reparse point에는 repair나 download를 실행하지 않습니다.

## Benchmark 계약

비교 ID는 다음처럼 분리합니다.

- `ink-livewire-v1`: 동결된 `0.1.5` Ink/Live-Wire 기준선
- `ink-livewire-v2`: 같은 prompt에서 `LineEvidence`를 사용하는 경로
- `efficientsam-ti-onnx-v1`: 기존 독립 EfficientSAM 기록 보존
- `ink-v2-effsam-recovery-v1`: gate, corridor와 arbiter까지 포함한 제품 경로

prompt schema v2의 선택 필드 `previous_xy`는 이전 확정점에서 `start_xy`로 들어오는
방향만 나타냅니다. SAM positive prompt에는 포함하지 않습니다. v1 요청과 기존 prompt
hash는 계속 읽고 검증할 수 있습니다. `previous_xy`를 생략한 새 worker request /2도
prompt evidence /2로 hash하며, request /1만 기존 prompt evidence /1 hash를 유지합니다.
공개 materialized crop은 prompt의 `schema_version`을 명시적으로 /2로 기록합니다.

실제 crop은 `source_tile_origin_xy`를 명시합니다. Ink v2와 Recovery worker는 이를
`detect_ink_evidence(..., tile_origin=...)`에 전달하고 crop image SHA-256과 함께 별도의
`source_grid_input_sha256`으로 묶습니다. `generated://` synthetic sample만 `[0,0]`을
기본값으로 쓸 수 있으며, Ink v1의 기존 input·prompt·configuration hash에는 이 필드를
추가하지 않습니다.

실지도 자료 자체는 권리를 확인하지 않은 채 저장소에 넣지 않습니다. 공개 dataset
validator는 8개 독립 도엽, 도엽당 6개 crop, 4/4 calibration/holdout 도엽 분리,
8개 난이도 층, 원본·crop·권리 snapshot hash와 이중 주석 검수를 요구합니다. USGS
퍼블릭 도메인 4개와 항목별 재배포 권리가 명확한 한국·한반도 지도 4개가 모두
준비되기 전에는 `publication_ranking_eligible`을 `false`로 유지합니다.
현재 8개 도엽 모두에 공식 권리 근거, 원본 raster, 6개 무손실 PNG 및
prompt-v2·ordered-reference 초안을 실제로 저장했습니다. USGS HTMC 4개(East Denver CO
1890, Broad Brook CT 1953, Thirteenth Lake NY 1898, Fort Bliss TX 1945)는 원본 GeoTIFF를
그대로 두고, ANU 저장소의 미 육군 지도국 한국 1:50,000(L751, 1951) 4개(의정부 6627
III, Chip'o-ri 6628 II, Yongdam 6621 I, Osan-ni 6625 III)는 원본 TIFF가 커서 6개 crop을
담은 무손실 PNG 창과 원본 해시를 기록했습니다. USGS 도엽 선정은 미리 고정한 조건과
seed 순서로 재현할 수 있습니다(`selection/`). PNG는
선언한 원본 raster 좌표와 픽셀 단위로 동일함을
`python3 -m benchmarks.public_assets .../dataset-plan.json`으로 오프라인 검증합니다.
다만 중심선은 독립 검수 전의 `draft_unreviewed` 자료이므로 dataset 전체
`materialized`와 publication gate는 계속 false입니다.
권리 범위가 제한된 Library of Congress L851 자료와 권리 근거가 불명확한 자료는
source slot에 넣지 않습니다.

## 사전 고정 승격 기준

아래 값은 실제 결과를 본 뒤 바꾸는 목표치가 아니라 locked holdout 전에 적용할
승격 gate입니다.

- Ink v2: holdout 전부 완료, fallback·비결정 결과 0건, failure-adjusted macro
  F1@3px가 v1보다 `+0.02` 이상, 각 난이도 층 저하 `0.01` 이하, 잘못된 평행선 선택
  증가 0건, p95 거리와 break 수 악화 각각 5% 이하, warm cursor traceback p95
  `16ms` 이하, background 계산 중 QGIS input stall 0건
- Smart Recovery: 전체 macro F1@3px가 Ink v2 이상, 사전에 판정한 저신뢰 subset은
  `+0.03` 이상, 새 catastrophic branch switch 0건, 12개 어려운 crop의 반복 QGIS
  추적에서 anchor+undo 중앙값 20% 이상 감소, 모든 오류·취소에서 byte-identical Ink
  champion 유지
- 배포 검증: clean QGIS profile의 model 없음·정상 설치·손상 model, 지원 QGIS CI
  matrix와 ZIP import를 모두 확인

실제 원본·권리 manifest·독립 주석과 위 결과가 모두 준비되기 전에는 ranking이나
stable 기본 승격을 하지 않습니다.

## 현재 의도적으로 남은 경계

- LSD, HED, MobileSAM, SAM과 Legacy Canny 코드는 삭제하지 않고 Advanced/Legacy에서
  기존 index 0–5를 유지합니다.
- 사용자 trace나 지도를 수집하는 telemetry, continual learning과 원격 inference는
  없습니다.
- 커스텀 학습 모델, SAM 3.1과 EdgeTAM은 이번 구현 범위가 아닙니다.
- 실제 48-crop 데이터와 holdout 통과 결과가 없으므로 Ink v2나 Recovery를 새로운
  안정 기본값 또는 성능 우위로 홍보하지 않습니다.
