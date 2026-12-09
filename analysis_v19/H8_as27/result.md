# v19-H8 A-slim + 27B 탄력 예산 (AS27·AS27w) 결과

- design 커밋: **e243c78**(장부·설계, 결과 전), 덧붙임 9장(c = 0.83)과 커널은 **e535332**(커밋 실행 전).
- 장부 한 줄(R43, `logs/ledger.log`): **S10 6.7h(V1 payload 설명 글) 가정에서 "27B 4,000행 0.76h + V1 20%"는 9h 안에 들지 않음**. c 0.83이면 0.76 + 1.63 = 2.39h이고 남은 시간은 2.10h(0.29h 모자람), c 1.0이면 2.58h. → 여백 작은 순으로 자른 탄력 판(6.7h에서 약 2,070행 = V1 밖 65%, V1 20.0%). S10이 7.0h면 약 390행, 5.2h면 V1 밖 3,200행 전부.
- 고른 빼기: **① pack(V1_COST 행 비용 ×0.83)만.** ②(train 패스 미리 세기)와 ③(GSQ 빼기)는 안 함. native가 7.0h 마감에 묶이면 줄어든 시간이 native fold로만 가고 27B로 옮겨지지 않습니다. ②는 GSQ 4.5h 절벽 위험도 있습니다. 6.7h에서 ②로 더 얻는 행은 여백 50 ~ 80% 분위입니다(design 1.3).
- c: H7 탐침 결과(`판정 입력: s=1.5092 … 제안=ApackDc 그대로`)를 design 4장 규칙에 넣어 0.83으로 정함.

## 빌드·점검
- `logs/make_as27.log` **== MAKE AS27 PASS (37/37) ==**: ApackD(실행된 바이트 sha 763ad9b4…와 같음) 대비 바뀐 셀은 AS27 29·30·31, AS27w 29·30·31·37. 셀 29는 원문 + `as27_plan`뿐. 31은 V1_COST 줄만(행 비용 0.009728·0.016176). AS27 ↔ AS27w는 `D_W` 한 줄. 메타는 id·title·code_file만 다름. 입력 48, docker_image 없음. GLM 장착 이름은 fix_glm_names 규칙대로. expq.validate 오류 0.
- `logs/test_as27.log` 두 커널 모두 **PASS**:
  - `as27_plan` = ledger 숫자(6.7h 예산 1,469.1 s·약 2,069행, 7.0h 389.1 s, 5.2h 3,200행).
  - 바닥 800글 빼기·여백 오름차순, V1 자기 규칙이 need 시간으로 바닥 800글을 고름.
  - 빌드한 셀 30·37을 CPU에서 실행: 적용 길에서 바닥 6행을 뺀 24행만 채점하고 OUT = 손 계산. 시간 없음(8.4h)이면 27B를 안 돌리고 A 그대로. 27B exit 3이면 A 그대로. FAST_COMMIT은 CHECK OK, 점검 실패면 예외.

## 커밋 실행 (expq, FAST_COMMIT 짧은 길)
### AS27 (몫 0.15) — **DONE**
- job `v19_h8_as27_commit`: 22:43:45 submit → push `blkbeansoymilk/ntl-v19-h8-as27` **v1** → done(5분 18초).
- 로그(`out/v19/H8/kernel_out_AS27/ntl-v19-h8-as27.log`) 그대로:
  - `inputs checked: 36 absent: [] | models missing: []`, pool `rows: [245586]`
  - `== D27B CHECK OK ==`, `D27 record {"floor": 0.2, "row_c": 0.83, "rc": null, "npz": false, "check_rc": 0, "selftest": {"ok": true, "swapped": 46}`
  - `== D CHECK OK ==`, `== H6 KERNEL DONE ==`, Traceback 0
- 출력 d_blend.py에 `def as27_plan` 1개, submission.parquet 3행 × [id, model].
- 27B·V1(`--pack`, c 0.83)은 채점 실행에서만 돎. 채점 실행 로그는 볼 수 없으므로 행 수·V1 덮개는 확인할 수 없음.

### AS27w (몫 0.30) — **DONE (새 슬러그 as27w2)**
- job `v19_h8_as27w_commit`: 22:49 push `ntl-v19-h8-as27w` v1 → Kaggle QUEUED 60분(23:49). expq Kaggle 칸 2개가 이 QUEUED 커널과 다른 워커의 `ntl-v20-t-probe2`로 차 있어, 새 슬러그가 나란히 들어갈 수 없었음. 그래서 Dv20pp 선례대로 expq cancel + `kaggle kernels delete`(23:51, 돌지 않음).
- 같은 바이트(ipynb sha256 f5508c62…, 메타는 id·title·code_file만 다름) **`blkbeansoymilk/ntl-v19-h8-as27w2` v1**: job `v19_h8_as27w2_commit` 23:50 submit → 23:51 push → RUNNING → **done 23:57**(5분 18초).
- 로그(`out/v19/H8/kernel_out_AS27w2/ntl-v19-h8-as27w2.log`) 그대로:
  - `inputs checked: 36 absent: [] | models missing: []`, pool `rows: [245586]`
  - `== D27B CHECK OK ==`, `D27 record {"floor": 0.2, "row_c": 0.83, "rc": null, "npz": false, "check_rc": 0, "selftest": {"ok": true, "swapped": 46}`
  - `== D CHECK OK ==`, `== H6 KERNEL DONE ==`, Traceback 0
- 출력 d_blend.py에 `as27_plan` 1개, submission 3행.

## 제출 제안 (S1 결정)
- 조건(결과 전): D″ − Av20c ≥ −0.002이고 A′ − Av20c > −0.004일 때 **AS27**을 12-10 UTC 하루 몫(09:00 KST 뒤, LB 셋을 본 뒤)으로. **AS27w**는 D″ − Av20c > 0일 때만 같은 UTC 하루에 나란히.
- D″ − Av20c ≤ −0.004면 둘 다 내지 않음(27B 블렌드 계열 닫음).
- 판정 띠: 기준 max(A′, Av20c) 대비 Δ ≥ +0.005 채택 후보, ≤ −0.004 닫음, 그 사이 차이 없음.

## LB (S1 제출 뒤 채움)
- 기준: (대기) / AS27: (대기) / AS27w: (대기) / Δ: (대기)

## 삭제함
- Kaggle QUEUED 커널 `blkbeansoymilk/ntl-v19-h8-as27w` v1(23:51, 돌지 않음; 바이트는 `kernel_AS27w/`에 남음). 그 밖에는 없음(체크포인트·캐시를 만들지 않음. 커밋 산출물 `out/v19/H8/kernel_out_AS27*` 약 0.3MB는 남김).
