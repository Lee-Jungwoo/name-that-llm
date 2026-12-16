# v24-H1 결과: autopilot(R98′) 관문 ⑥ · 고정 사본 빌드 · 관문 ① 고침 → 다시 켬 (12-16 23:02 KST)

design 커밋 `b45b604`(결과 전). 고친 파일: `tools/workflow/pub_measured_watch.py` · `tools/workflow/pub_measured_watch.sh`.

## 고친 것
- **빌드 = make_h4 꼴 고정 사본**: ipynb = `pull -m` 바이트 그대로(옛: metadata.kaggle을 H8 5키로 바꿔 다시 씀), kernel-metadata = 원본 `pull -m`에서 id · title · code_file · is_private만 바꾸고 id_no 뺌, `docker_image` 원본 값 + `docker_image_pinning_type: original`, dataset · kernel 출처 = 원본 **채점 런** mount 판(`owner/slug/N`), model 출처는 원래 판 포함.
- **채점 런 찾기**: 웹 `bestSubmissionScore.kernelSessionUrl`의 scriptVersionId(best 판) · `submission.sourceScriptVersionId`(현재 판) → `GetKernelViewModel{kernelVersionId}` → 이미지 digest · dataSources. dataset 판 = 판 하나면 확정, 여럿이면 런 시각 이전 마지막 판 + id 순서 구간 검사(구간 밖이면 '판 불확실' FAIL). kernel 판 = kernelVersion id 조회로 확정. 런 정보는 판 폴더 `run_env.json`.
- **관문 ⑥(새)**: 사본 docker_image digest = 원본 런 digest · pinning original · dataset/kernel/model 출처 집합과 판 = 런 mount. 어긋나거나 못 읽으면 FAIL(제출 없음, 까닭 로그). 원본 docker_image 없으면 통과 + '이미지 고정 없음(원본 최신)' 표기. **push 뒤 제출 전 덧검사**: 우리 커널 `pull -m` digest ≠ 원본 런 digest면 제출 안 함 + S1 status.
- **관문 ①**: 'V27 바이트 같은 모듈 ≥ 35개' → **'den42pin 또는 V27과 바이트 같은 %%writefile 모듈 비율 ≥ 0.50'**(design 3장: R100 뒤 재현 보증은 ⑥이 맡고, ①은 재현이 관찰된 계열 울타리. 받아 둔 0.743 ~ 0.744 판 25개 중 22개 ≥ 0.80, 0.50 아래 2개 = piloli rune-fork 0.49 · pablodiegoo v30 0.40). 넓히는 고침이므로 **자동 제출 UTC 하루 1칸 · 문턱 우리 최고 + 0.001(= 0.745) 그대로**.
- ⑤ 이미 낸 사본에 `ntl-v23-h4-kalv5pin` · `ntl-v23-h4-den42pin` 더함. 알림은 기존 경로(S1 dispatch ctx_e33261833b1a로 status, 12-15 rc=0 확인됨) 그대로.
- `.sh` 상한 UNTIL 기본값 = **2026-12-23 15:00 KST**(다음 주간 리셋). S1 멈춤 = `kill $(cat out/v22/autopilot/watch.pid)`.

## 자가 시험 (`pub_measured_watch.py selftest`, 로그 `logs/selftest.log`) — design 5장 (iii)(iv)
- (iii-a) dennis6886 v42 pull + 런 383139218로 만든 kernel-metadata = v23-H4 `kernel_den42pin/kernel-metadata.json` (id · title · code_file 같은 slug로 비교) **PASS**(다른 키 0).
- (iii-b) ⑥ **PASS**: "런 383139218 v42 COMPLETE · 이미지 2757e0c7d1(31481) 원본 pin ORIGINAL · dataset 13/13 판 고정(추정 1) · kernel 1/1 · model 20 · lightningv08/ntl-olmo2-native24-final-inference-assets 추정(런 시각 이전 마지막 v34; id 구간 후보 [34, 33])" — v23-H4 수작업 판(v34)과 같음.
- (iv-a) 고정 뗀 꼴(pinning 없음 · dataset 판 없음) ⑥ **FAIL(기대대로)**. (iv-b) 다른 이미지(fc720c15…) ⑥ **FAIL(기대대로)**.
- ① dennis v42: den42pin과 바이트 같은 모듈 35/35 = 1.00 PASS.
- 전체 gates() 한 번(`logs/gates_den42.log`, 쓰기 없음): ① PASS · ② PASS(출처 34, 새 공개 0) · ③ PASS(빌드 ipynb = pull 바이트) · ④ PASS · ⑤ **FAIL 채점 경로 같음 ['den42pin']**(이미 낸 판, 맞음) · ⑥ PASS.

## dry-run (`tick --dry-run`, 12-16 23:00 KST = 14:00Z, 로그 `logs/dryrun.log` · watch.log)
- 감시 목록: 웹 187개 · 후보 106 → 조회 30(기억 id 20 · PUB_WATCH 2 · 상위 근처 11 · 48h 점수 없음 73) · 목록 최고 0.744(ztyz11/ntl-probe5 · zhk567/ntl-0-744-public-fork · sanpier/…).
- **우리 최고 0.744 (COMPLETE 59953643 0.744) · 문턱 0.745** — COMPLETE LB에서 읽음, design 4장 값과 같음.
- **걸린 판(≥ 0.745) 0** → 관문 ①~⑥은 걸린 판 없어 dry-run에서 돌지 않음(자가 시험으로 대신, 위). 오늘(UTC 12-16) 우리 제출 **2**(v23-H4 둘), autopilot 자동 제출 칸(submit_days)은 12-16 비어 있음.
- 실패 기준 (i)~(v) 해당 없음 → 다시 켬.

## 다시 켬
- `nohup setsid bash tools/workflow/pub_measured_watch.sh` **pid 883229**(23:02:07 START, POLL 300 s, 상한 2026-12-23 15:00 KST).
- 첫 실제 회차 23:03:29: 30개 커널 · 우리 최고 0.744 · 문턱 0.745 · 걸린 판 0 · 오늘(UTC) 우리 제출 2. inflight 없음.

## 남은 것 · 주의
- dataset 판이 여럿인 출처는 '추정'(런 시각 이전 마지막 판 + id 구간)으로 고정됨; 구간 안 후보가 여럿이면 최신을 고름(olmo2는 v34 = v23-H4 확인값). 작성자가 옛 판을 일부러 고정한 판이면 틀릴 수 있음(추정).
- 오늘 UTC 남은 Kaggle 제출 3; autopilot은 자기 칸(하루 1)만 셈.
- EXPERIMENTS.md · hypotheses_v24.md 표 줄은 S1 몫(이 세션은 자기 파일만 커밋).

## 삭제함
- 없음(체크포인트 · 캐시 없음).
