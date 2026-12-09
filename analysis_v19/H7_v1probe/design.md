# v19-H7 V1 `--pack` 속도 실측 탐침 — 설계 (결과 전)

- 세션: T1 실험 v19-H7 (task_c1b75c27b626, dispatch ctx_3ad22645fe50). 상위 S1(ctx_e33261833b1a).
- 근거: v19-H6 design 2.1·3절(`analysis_v19/H6_apackd/design.md`), v19-H5 design 2절, Kaggle 토론 765688(저자 첫 segment 시험 약 1,280 vs 900 행/초 = 약 1.4배).
- 외부 가중치: **A′와 같은 GLM 조각과 segrun 입력만**(공개 GGUF 조각 `jinghengwu/ntl-flash-iq3xxs-segs`·`ntl-glm53-iq3xxs-segs-a`·`-b`, 바이너리 `estopadilla/ntl-glm-prefix-ab`의 `ntl-bin/`; 12-09 14:2x 사용자 완전 허용). 학습 없음. 우도만 잼.

## 1. 가설 한 줄
2×T4에서 V1 `ntl-segrun`을 `--pack`으로 돌리면 행 처리가 seq-batch 8보다 **1.047배 넘게** 빨라서, ApackDc(V1_COST 행 비용 ×0.83, 약 984글)가 GLM-5.3 예산을 넘지 않는다.

## 2. 바꾸는 요소 하나
- V1 단계의 `--pack` 있음/없음 하나. 나머지는 A′ V1 단계와 같음: V1 payload(sha 8e955eb2…, `run_pipeline.py` 그대로), `ntl-segrun` sha a9e071e1…, `--seq-batch 8 --state-dtype auto --threads 4`, 2 GPU면 `--split-mid`, `--ubatch-div 1`, `ll_model.json`의 prefix(사용자 턴 템플릿)·`max_text_tokens 160`.
- 다른 점(탐침이라서): stage(`prefix_variant_stage.py`)를 거치지 않고 `run_pipeline.py`를 바로 부름. `--shrink-min` 없음(글을 줄이지 않고 전부 잼). `--budget-s`는 커널 마감 가드(1.90h)까지 남은 시간.
- 재는 틀(`probe_run.py`): `run_pipeline.run`을 감싸 `ntl-segrun` 호출마다 **올리기(시작 → "context ready")**와 **계산(나머지)**을 따로 적음. 1초마다 `nvidia-smi`로 GPU 메모리·사용률을 적음(사용률 > 5% 표본 몫으로 계산 시간을 한 번 더 셈).

## 3. 데이터·예산
- 글: 대회 `train.csv`에서 **무작위 N = 200글**(`np.random.default_rng(0).choice(2699, 200, replace=False)`, 순서 그대로). 길이 분포: train 전체 계획 행/글(`min(len×0.1938×1.05, 160) + 30`) 평균 153.9 = H5·H6 셈의 test 가정 154; GLM 두 클래스 평균 154.4(V1이 고르는 GLM 질량 위쪽 글도 같은 높이). 이 표본은 계획 행 29,656(글당 148.3).
- 순서: **GLM-5.3 없음 → GLM-5.3 pack → Flash 없음 → Flash pack**(넘침 판정을 가르는 GLM-5.3 짝을 먼저). 각 판이 끝나면 상태 파일 지움.
- 쿼터 셈(glm689 상수: 고정 Flash 638.4 s, GLM-5.3 1,325.7 s; 행 0.01172·0.019489 s):
  - 고정 1,964 s × 2판 = 3,928 s(1.09h)
  - 행: 없음 29,656 × 0.0312 = 926 s, pack은 같거나 빠름 → ≤ 926 s, 합 ≤ 1,852 s
  - 준비(입력 확인·tokenize·바이너리 복사) 약 300 s → **합 약 6,080 s = 1.69h**(최악, pack 1.0배). pack 1.4배면 약 1.62h.
  - N = 240이면 1.79h, 고정 비용이 +20%면 1.9h를 넘어 N = 200으로 정함. 가드: 커널 시작 1.90h 뒤에는 새 판을 시작하지 않고(남은 시간 < 300 s면 건너뜀) 각 판의 `--budget-s` = 가드까지 남은 시간 → **쿼터 ≤ 2.0h**.
- CPU: 빌드·점검·결과 셈 1분 안(직접).

## 4. 재는 것 (커널 `summary.json`)
- 모델·판마다: 전체 시간, tokenize 시간, segment별 올리기·계산 초, **고정 비용** = 전체 − Σ계산, **행당 초** = Σ계산 / 실제 행(토큰), 실제 행/계획 행, GPU별 최대 메모리(MiB), seq-batch 줄임 여부.
- **비율** s_모델 = 행당 초(없음) / 행당 초(pack). 합친 비율 s = (r_f,없음 + r_g,없음) / (r_f,pack + r_g,pack)(H6 design 3절의 s와 같은 뜻).
- **두 판의 우도 차**: 같은 글·같은 토큰인지 확인 뒤, 토큰별 log p 차 |Δ|가 1e-3·1e-2·0.1·0.5를 넘는 토큰 수·글 수, 최대 |Δ|, 엔트로피도 같게; 글 특징(`lp_mean`, `fdg`) 최대 차. 기대(토론): 없음 판은 글 약 2.6%·토큰 약 0.35%가 깨짐, pack은 0.

## 5. ApackDc 넘침 판정 (결과 전 고정)
- 모의(결과 뒤 `analyze_v1probe.py`, CPU): ApackDc 계획 그대로 — left 6,480 s(H6 design 3절 가정: S10 6.7h, 27B 0.25h, V1 마감 8.8h, 예비 180 s), 글당 계획 154행, `fits = 1.1 × (고정 + 0.83 × 행 비용 × 누적 행) ≤ left` → n(약 984글) → Flash 실제 → GLM-5.3 다시 계획(`glm53_shrunk`, 0.83 계수) → GLM-5.3 실제. 실제 시간 = 측정 고정 + segment별 (올리기 + 계산 × 행/탐침 행), 실제 행 = 계획 행 × (탐침 실제/계획 비). `run_pipeline.py`의 넘침 투영(segment마다 평균 × (남은 + 1) > 남은 예산이면 exit 3)도 그대로 흉내 냄.
- 주 입력: **(가) 상대 셈** — H6 design 3절 식에 측정 s를 넣음: 실제 V1 = 1,964 + 984 × 4.81 / s, 여유 % = (6,480 − 실제) / 6,480. 손익 분기 s = 1.047. **(나) 절대 셈** — 위 모의에 탐침 고정·행당 초를 그대로(노드 차이가 섞임, 보조).
- **제안 띠**(주 입력 (가), (나)가 넘침이면 한 칸 내림):
  - 여유 ≥ **5%**(s ≥ 약 1.13) 그리고 (나)도 투영 exit 3 없음 → **ApackDc 그대로**.
  - 0 ≤ 여유 < 5%(1.047 ≤ s < 약 1.13), 또는 (가)는 ≥ 5%인데 (나)가 넘침 → **계수 조정**: 여유 5%가 되는 행 비용 계수 c\*(0.01 단위 올림)와 그때 글 수를 적음.
  - 여유 < 0(s < 1.047) → **ApackDc 내지 말 것**. 추가로 s < 1/1.1 ≈ 0.91이면 A′·ApackD도 넘칠 수 있다고 적음(그들은 0.83 계수 없이 10% 여유뿐).
- 무효 조건: GLM-5.3 짝 중 하나라도 끝나지 않으면(가드·OOM·exit 3) 판정 없음(미결), 쓴 쿼터와 원인만 보고. pack 점수에 inf·NaN이 있거나 토큰이 다르면 "pack 점수 이상"으로 적고 내지 말 것 쪽.
- 이 실험은 OOF·LB 변화가 없는 시간 측정이라 `ntl_eval.py` 입력이 없음. "판정 입력" 줄은 `analyze_v1probe.py`가 `판정 입력: s=… 여유(가)=…% (나)=… 제안=…` 꼴로 냄. 판정은 S1.
- R18 기준 구성(v19: H9 0.3 / V17H1 0.7 + clean3 X, LB 0.659)은 바뀌지 않음(제출 커널 선택용 측정).

## 6. 실행
- 빌드 `make_v1probe.py` → `logs/make_v1probe.log`(점검: payload sha·바이너리 sha가 A′ 셀 30과 같음, 입력 ≤ 50이고 A′ 입력의 부분집합, docker_image 없음, 비공개, expq.validate 오류 없음).
- expq `kaggle_kernel` 실제 커밋 실행(FAST_COMMIT 아님), job `v19_h7_v1probe`, done `== H7 PROBE DONE ==`, fail `H7 PROBE FAIL`, timeout 2.6h. QUEUED 20분이면 같은 바이트 새 슬러그(`ntl-v19-h7-v1probe2`)로 나란히, 먼저 도는 쪽만 남기고 다른 쪽은 지움.
- 끝나면: `result.md`, `EXPERIMENTS.md` "실험 19-H7", 탐침 출력의 점수 npz·상태·캐시 삭제(요약 json·로그는 남김).

## 7. 파일
- `make_v1probe.py`, `probe_run.py`(커널에 넣는 재는 틀), `analyze_v1probe.py`(결과 뒤 모의), `kernel_v1probe/`, `req/v1probe.json`, `logs/`.
