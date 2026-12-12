# v21-H11 design: S10 시간 미리 짓기 — 카드 3 "train 패스 미리 계산" 빌드 + 카드 2 "GSQ 시간 가드" 장부 (결과 전)

- 날짜: 2026-12-12 23:0x KST. T1 v21-H11 (task task_d7f1cd856560, dispatch ctx_a11a4c5d140a). 상위 S1(22:5x 지시). 근거 카드: `analysis_v21/H4_ideas/result.md` 2장 표 2 · 3행.
- 비교 기준(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 노트북 sha `ce234b4f…`(H8 make_av734pf P1과 같은 확인).
- 범위: **빌드와 CPU 점검까지만.** push · 제출은 하지 않습니다(H8 V1 prefetch P0 결과 뒤 S1이 정함, R50). CPU 2코어 이하(`nice -n 10`), GPU 0, 01:30까지.
- 외부 가중치: 새것 없음(A가 이미 쓰는 `dhruvtibarewal/nlm-l24-adapters-v5`(MIT) · `nlm-l24-adapters`, Qwen3-8B/14B-Base(Apache 2.0)를 같은 코드로 읽기만 함).

## 1. 카드 3: train 패스 미리 계산
- **가설 한 줄**: Av734p20의 S10에서 q14v5 · q8v5 gauss 머리는 마지막 어댑터(전체 학습 `q14v5` · `q8v5`)로 train 2,699행을 한 번 더 읽고(`l24_predict(..., train_texts=...)` → Ztr), CPU에서 `gauss.fit`(prm)을 맞춥니다. 이 둘은 test와 무관합니다. 따라서 미리 세어 입력으로 넣으면 S10이 줄고, 그 시간이 V1 창으로 갑니다.
- **바꾸는 요소 하나**: `run_l24` gauss 가지에서 train 패스 + fit 대신, 미리 센 prm을 읽습니다(`--gauss_pre`). 나머지 바이트는 같습니다.
- 기대 이득(장부 출처 v19-H8 ledger ②): S10 −0.297h(속도 a) / −0.148h(속도 b) + gauss.fit CPU 시간(K2에서 잼). H4 1.5 곡선에 넣은 LB 효과는 `ledger_h11.py`로 냅니다.

### 1.1 infer.py 고침 (Av734p20 셀 24 `%%writefile infer.py`에서 아래만 바꿈 — `patch_infer.py`가 문자열 치환 + 횟수 assert로 만듦)
- 새 인자 3개. 기본값은 모두 빈 값이고, **셋 다 비어 있으면 실행 경로가 원판과 같습니다.**
  - `--gauss_pre DIR`: DIR/`trpre_manifest.json`과 `prm_<name>.npz`를 읽습니다. manifest 키가 이 런과 같을 때만 미리 센 prm을 씁니다. 키는 spec(path 끝 두 칸 · 어댑터 이름 순서 · keep · layers · max_len · bs · dp · eos_id · no_final_norm), train.csv sha256, `l24_predict` · `featurize` 소스 sha, gauss.py sha, gauss cfg, torch · transformers 판입니다. 다르거나 파일이 없으면 `GAUSS PRE MISMATCH/MISSING` 줄을 찍고 **원래 길(live)** 로 갑니다. 예외는 내지 않습니다.
  - `--gauss_dump DIR`(K1용): 원래 길로 센 Ztr(float32 .npy), prm(npz + json), manifest를 저장합니다.
  - `--gauss_check DIR`(K2용): 원래 길(live)로 세고, DIR의 미리 센 것과 비교해 `check_<name>.json`을 남깁니다. 블렌드에는 live 값을 씁니다.
- `l24_predict`에 `want_zte=False` 인자를 더합니다. train 패스 없이도 마지막 어댑터의 test 특징(Zte)을 돌려받기 위해서입니다. 어댑터 6개를 같은 순서로 얹고 빼는 일(fp16 반올림 잔차)은 그대로입니다. 그래서 test 쪽 특징은 바이트까지 같습니다.
- gauss 시험 assert(`_ga.scores(Ztr_g[[0, 1]], …)`)는 manifest에 저장한 Ztr 앞 두 행(anchor)으로 그대로 돕니다.

### 1.2 커널 (빌드만, push 안 함)
- **K1 `ntl-v21-h11-trpre`**: T4×2. 입력은 대회 + `nlm-l24-adapters` · `-v5` + Qwen3-8B/14B-Base(A와 같은 model_sources 문자열)입니다. Av734p20 셀 12(pipe.py) · 13(gauss.py)은 바이트 그대로, 셀 24는 고친 infer.py를 씁니다. 실행: MODELS = 셀 27의 q14v5 · q8v5 두 dict(바이트 같음), 인자는 셀 27과 같고 `--gauss_dump /kaggle/working/trpre`를 더합니다. test는 visible 3행입니다(train 패스는 test와 무관). 예상 GPU 약 0.3h(추정: train 패스 a 0.297h + 올리기).
- **K2 `ntl-v21-h11-trchk`**: K1과 같은 바이트 + `--gauss_check <K1 출력 마운트>`(kernel_sources = K1). 출력은 일치 점검 JSON과 단계별 시간(train featurize s, gauss.fit s)입니다. 예상 GPU 약 0.3h.
- **데이터셋 `blkbeansoymilk/ntl-v21-h11-trpre-ds`**(비공개): K1 출력 중 `trpre_manifest.json` · `prm_q14v5.npz` · `prm_q8v5.npz`만 담습니다(약 0.1GB, Ztr는 넣지 않음). `make_ds.py`가 K1 출력에서 그 파일만 받아 sha를 맞추고 `dataset-metadata.json`을 씁니다.
- **Av734tp**(채점 판, 빌드만): Av734p20에서 셀 24(고친 infer.py)와 셀 27(cmd에 `--gauss_pre TRPRE` 한 쌍 + TRPRE 찾기 한 줄)만 바꾸고, dataset_sources에 위 데이터셋 하나를 더합니다. `--base pf`면 H8 Av734pf 위에 같은 고침을 얹습니다(S1 선택).

### 1.3 판정 (결과 전 고정; K2 결과에만 씀, 고치지 않음 R55)
- **PASS = 셋 모두**: (a) 두 판독기 모두 max |Ztr_pre − Ztr_live| ≤ **1e-3**. (b) gauss 출력 argmax 일치 ≥ **0.999**: train 2,699행을 가짜 test로, 프롬프트 묶음 그대로, T1 = Tg = 3.0. `scores(Ztr_live, prm_pre)` 대 `scores(Ztr_live, prm_live)`와 `scores(Ztr_pre, prm_pre)` 대 `scores(Ztr_live, prm_live)` 둘 다 봄. (c) K2 visible 3행에서 pre 길과 live 길의 `<name>_gauss` · plain · twin 출력 argmax가 같음.
- FAIL → 카드 3을 닫습니다. (a)만 어기고 (b) ≥ 0.9999이면 "결정 요청"으로 올립니다(문턱은 바꾸지 않음).
- 보고(판정 밖): train featurize 실측 초 · gauss.fit 초 = 실제 아끼는 시간. 이것을 `ledger_h11.py`에 넣어 V1 덮개를 다시 적습니다.
- 남는 위험: 채점 런의 docker 이미지(torch · transformers 판)가 K1과 다르면 manifest 키가 달라져 live 길로 갑니다. 그러면 이득은 0이고 손해도 0입니다. 판이 같지만 GPU 수치가 다른 경우는 (a) · (b)가 가립니다.

### 1.4 CPU 점검 (`test_h11.py`, 결과 전 기준)
1. 고친 infer.py가 컴파일됨. 원판과의 diff가 1.1에 적은 곳뿐임(줄 수 · 위치를 표로).
2. `gauss.fit` → prm 저장 → 읽기 왕복: 무작위 Z(300 × 64, 프롬프트 20)에서 `scores` 출력이 **바이트 같음**.
3. manifest 키 함수: 같은 입력이면 같은 키, spec 칸 하나 · train sha · torch 판이 바뀌면 다른 키.
4. 고친 run_l24 gauss 가지를 가짜 `l24_predict`로 CPU에서 돌림: (i) pre 없음 → live 길, (ii) pre 맞음 → pre 길 + live와 출력 같음, (iii) manifest 다름 → live 길 + MISMATCH 줄, (iv) dump · check 길 파일 꼴.
5. 노트북 빌드 점검(H8 make_av734pf 틀): 바뀐 셀 · 줄 목록, 메타 차이, docker_image 없음, 비공개, expq.validate 오류 0(요청서 파일만, 제출 안 함).

## 2. 카드 2: GSQ 시간 가드 장부 (CPU, `ledger_h11.py`)
- Av734p20 셀 27에는 `--gsq_deadline`이 없습니다(infer.py: GSQ 시작 때 `time.time() > gsq_deadline`이면 `GSQ SKIPPED`). 고침은 cmd에 `'--gsq_deadline', str(NB_T0 + X*3600)` 한 쌍입니다.
- 모형: S10(nominal 6.7h, v1_stage 설명 글) = 판독기 · 블렌드 끝(GSQ 시작) t_g + GSQ g + native n. 느린 노드는 S10 전체 × s로 둡니다. V1 창 = 8.8h − S10(s), V1 글 = v19-H8 `v1_texts` 식(c 1.0), 실효 덮개는 H4 `v1_regime.py` 읽기 C 비율로 봅니다. LB는 H4 1.5 A 근사 곡선 보간입니다.
- 가정 폭: g ∈ {0.5, 0.75, 1.0}h, n ∈ {0.8, 1.6}h(v19-H8 속도 b · a), 카드 3 있음 / 없음.
- **문턱 고르는 규칙(결과 전)**: X = "GSQ를 돌리면 계획 V1 덮개가 20 % 아래로 가는 가장 작은 s"에서의 GSQ 시작 시각 t_g(s*). s = 1(지금 노드)에서는 t_g < X − 0.25h 여유가 있어야 합니다(여유가 없으면 그 가정 조합은 "가드가 nominal 런을 바꿈 → 내지 않음"으로 표시). 표: 가정 조합별 X, s*, s별 덮개(가드 없음 / 있음), BA 대리 Δ.
- H8 P0가 노드 속도(Flash MB/s · 멈춤)를 내면 s 분포만 바꿔 다시 돌립니다(문턱 규칙은 그대로).
- R47 경계: 빠른 노드에서는 바이트가 같고, 느린 노드에서만 몫 0.0325 칸이 빠집니다. S1이 판단합니다(H4 카드 2 R73 줄 그대로).
