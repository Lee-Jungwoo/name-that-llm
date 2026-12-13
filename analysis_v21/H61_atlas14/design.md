# v21-H61 ATLAS 14B Gemini 융합 Kaggle P0 — design (결과 전)

- **R75 첫 줄**: 실행 중 판 v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734)에 ATLAS 14B 단계는 **없습니다**(무게 0 · 바꾼 행 0). 켜는 스위치가 아니라 새 칸입니다. ATLAS 8B GC(H49)도 A에 안 들어갔습니다(R74로 단독 탐침 안 냄).
- 가설 한 줄: siddhantrajhans ATLAS 14B(`atl14_stage1`)의 Gemini source 5 ~ 8 우도를 저자 규칙(z-점수 + W)으로 Cq 위 Gemini 열에 더하면, Cq 남은 손실 가운데 가장 큰 Gemini 무리 안 손실(0.063, H54)이 줄어 18-way BA가 오릅니다.
- 바꾸는 요소 하나: Gemini 무리 안 결정에 ATLAS **14B** Gemini 특징을 더함(8B는 H24에서 −0.0011 FAIL, 저자도 Gemini에는 14B만 씀).
- 근거: `out/orchestration/research/R3_external_data_20261213-1310.md` R3d-01(이 카드) · R3d-11(PASS 뒤 다음 판). 저자 CV 0.7402 → 0.7554(세 가족 합; Gemini 몫은 알 수 없음).
- 비교 기준 줄: "v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734)". 대리 바탕은 **R78 A 눈금 Cq** = Bn + 1.2 · q38r4[낮은 확신 25 %](`analysis_v21/H54_cqerr/cq_base.py`, BA 0.7302).

## 1. 외부 자료 (R76 CPU 확인 끝)
| 자료 | 올린 사람 | 라이선스 | 판 · sha256 | 확인 |
|---|---|---|---|---|
| Kaggle `siddhantrajhans/name-that-llm-pipeline-weights` `atl14_stage1.safetensors` | Siddhant Rajhans | Apache-2.0 | 12-12 07:40Z, 619,064,368 B, `8e4237faf9d82263…09c1e8` | 서버로 받아 머리 대조(아래) |
| `siddhantrajhans/name-that-llm-pipeline-code` `atlas_member2.py` | 같음 | Apache-2.0 | `e34e8fcc3025e6d0…` | 원본 그대로 돌림(sha 고정) |
| 같음 `atl_ref16_14g.npz`(관문 16행, gpt 5 · claude 5 · gemini 4열) | 같음 | Apache-2.0 | `72c0f1fc97f09eea…` | 16 id = train 순서 행과 맞음(rows_h61.py assert) |
| 같음 `atl_fusion_avg14g_s1set4_t4.json`(gemini sources 5 ~ 8, topk 2, mean · scale · W) | 같음 | Apache-2.0 | `20aa87a5150b1c3c…` | 참고 팔(저자 고정 W)만 |
| 모델 `qwen-lm/qwen-3/Transformers/14b-base/1` | Qwen | Apache-2.0 | 판 1 | A가 이미 붙임(H49 입력 목록) |

R76 머리 표(서버 CPU, safetensors 메타만): 텐서 321개 = control `[18, 1, 5120]` F32 1개 + 층 0 ~ 39 × {q, k, v, o}_proj × {a, b}. a `[16, 5120]`, b: q · o `[18, 5120, 16]`, k · v `[18, 1024, 16]`. → Qwen3-14B(hidden 5120, 40층, kv 8 × 128 = 1024, untied head)와 맞음, source 18개, LoRA r 16(스크립트 기본 rank 16 · alpha 32). 라벨 순서: 저자 LABELS의 5 ~ 8(gemini-3.1-pro-preview, 3.6, 3.7, 3.8)은 `ntl_eval.LABELS` 5 ~ 8과 같은 순서(GPT · Claude는 다름 — 관문은 저자 열 그대로 비교하므로 무관).

## 2. 14B fp16이 2×T4에 들어가는가 (추정)
- Qwen3-14B 층 하나 ≈ 330.3M(어텐션 62.9M + MLP 267.4M) × 40 = 13.21B → fp16 26.4 GB. lm_head 151,936 × 5,120 = 0.78B → 1.56 GB. 입력 임베딩(1.56 GB)은 `--emb_cpu`로 CPU.
- 저자 `build()`가 바이트로 나눔: GPU당 목표 (26.4 + 1.56) / 2 ≈ 14.0 GB = 13.0 GiB, + LoRA fp32 약 0.29 GiB, + 활성(bs 8 × 512 토큰: hidden 42 MB, MLP 143 MB, logits 조각 lchunk 16 → 78 MB) → GPU당 약 13.5 GiB(추정) / T4 15,360 MiB(쓸 수 있는 ≈ 14.6 GiB). 빠듯하지만 들어감. 저자 run_cell.py가 같은 인자(`--emb_cpu --bs 8 --lchunk 16`)로 Kaggle 2×T4에서 14B를 돌림.
- OOM이면: 커널이 rc ≠ 0 · 'H61 P0 FAIL scorer'로 끝남 → 고침 판은 `--bs 4`(바꾸는 것 하나) 한 번.

## 3. 행 · 일 (`rows_h61.py` → `ids_h61.json`)
- 관문 16행 × (Gemini 4 + GPT 5 + Claude 5 source) = 224 통과.
- Gemini 행 = **Cq top-2에 Gemini 라벨 608행**(참 Gemini 600행 중 598행 포함), Cq 확신(1 · 2위 차) 낮은 것 먼저; 뒤에 top-3에만 있는 16행(측정 고리, 판정 밖). 624 × 4 = 2,496 통과.
- 시간(추정): 8B는 T4 1장 0.171 s/통과(H24 i). 14B 2×T4는 약 0.35 s/통과 → 2,720 × 0.35 ≈ 16분 + 적재(≈ 30 GB 읽기) 3 ~ 6분 + sha · CSV 1분 ≈ **25분**. 커널 가드 3,300 s(55분)에 점수기 죽임, 점수기 자체 `--budget` = 가드 − 지난 시간 − 240 s. 못 다 하면 NaN 행은 미결.
- 승인: Kaggle GPU ≤ 1.2h(이 판 최대 0.92h), 서버 CPU ≤ 1h(dry-run · 판정 약 0.2h), 제출 0.

## 4. 관문 (atl_ref16_14g, 결과 전)
- 행 중심화(그 가족 source 평균 뺌) max|Δ|를 커널이 계산(ref 세 job이 끝나는 즉시, 15 s마다 봄).
- **PASS**: GPT · Claude 중심화 < 0.01(적재 확인, 저자 assert 그대로) ∧ Gemini 중심화 < 0.01.
- **AUTHOR_TOL**: GPT · Claude < 0.01 ∧ 0.01 ≤ Gemini < 0.05(저자 run_cell.py의 Gemini assert가 0.05) → 점수는 계속 내고, 판정은 "PASS(관문 AUTHOR_TOL)"로 적어 S1이 정함.
- **FAIL**: 그 밖 → 점수기 죽이고 'H61 P0 FAIL gate'. 카드 멈춤.

## 5. 판정 (`judge_h61.py`, R78 Cq 바탕, 결과 전 고정)
- 특징 = 14B Gemini source LL 4개를 행 중심화(저자 'centred on the 4 Gemini sources'). 저자 규칙을 B0 바깥 5 fold로 다시 맞춤: StandardScaler(= z-점수) + LogisticRegression C 1.0(= W), 학습 = fold ≠ k의 고른 행 중 참 Gemini 행, 더함 = log p − 행 평균을 fold k 고른 행의 Gemini 4열에, w = 안쪽 4 fold OOF로 fold ≠ k BA 최고(격자 0 ~ 2 / 0.1, 같으면 작은 w). (= H24 atlas_gem.py fuse, 바탕만 Cq.)
- **PASS** = Δ(18-way 가중 BA, Cq 대비) ≥ max(+0.006, 2 SD) ∧ 95 % 구간(프롬프트 묶음 paired bootstrap, `judge_h20.paired`) 아래 끝 > 0 ∧ Gemini 고침 > 1.5 × 망침 (∧ 관문 PASS). **묶음** 0 < Δ < 문턱. **FAIL** Δ ≤ 0. 608행 중 점수 빈 행이 있으면 **미결**.
- +0.006 근거: 시험 배치 비용(아래 장부)의 V1 덮개 손실 + R74 잡음 0.002 × 2(추정, H54와 같은 문턱).
- 참고(판정 밖): (a) 저자 고정 json(mean · scale · W)에 w만 nested, (b) Gemini 라벨 섞음 대조, (c) Gemini 행 18-way BA 전 · 후.
- selftest(`logs/selftest_judge.log`, 결과 전): 무작위 특징 Δ −0.0004 [−0.0019, +0.0007] FAIL, 정답 누설(+0.05) Δ +0.0152 [+0.0085, +0.0215] PASS · 섞음 +0.0000.

## 6. R43 시간 장부 (배치하면, 추정)
- 시험 약 4,000행 × 608 / 2,699 ≈ 900행 × 4 = 3,600 통과 + 관문 224 → 0.35 s면 약 22분 + 14B 적재 3 ~ 6분 ≈ **0.45h**. H49 장부(ATLAS 8B 0.85h + 올리기 → V1 덮개 0.276 → 0.21, −0.0022)에 비례하면 V1 손실 약 −0.0011(추정). 실측 s/통과 · 적재 시간을 이 P0 로그로 고쳐 결과에 적음. V1 덮개 20 % 아래로 가는 판은 내지 않음.
- 8B와 14B를 한 판에 같이 올리지 않음(H49 B안 위가 아니라 Cq 위 단독 칸).

## 7. R73 grep (hypotheses_v21 `4ab8d96`, v20 `0332a12`)
- ATLAS 관련 닫힌 줄: v21-H31(8B ATLAS 켜기, 키 없음 FAIL) · H48(8B Gemini source −0.0011 FAIL, GLM류 FAIL) · H49(8B GC 눈금 맞추면 작음) · R2C-03/03d(8B Claude 이어 학습 FAIL). Gemini 무리 안: v20-H20 class LM FAIL, H54 K2 중간층 FAIL, H22 DeBERTa 닫음. **14B Gemini 특징 · 저자 14B 전용 규칙은 닫힌 줄 없음.**

## 8. R80 CPU dry-run (push 전, `dryrun_h61.py`, 로그 `logs/r80_dryrun.log`)
- 가짜 /kaggle에 진짜 train.csv · 진짜 siddhant 코드 바이트 · 진짜 atl14(sha 대조)와 작은 무작위 Qwen3(hidden 64, 4층, untied, 진짜 Qwen3 토크나이저) → 노트북 셀 그대로 실행. 바꾼 줄만: /kaggle 뿌리, EXPECT_CFG(작은 cfg), NGPU_MIN 0, STATE_RUN(같은 열쇠 이름의 작은 상태), SCRIPT_RUN(`.pin_memory()` 뺀 사본 — CPU torch엔 고정 메모리 없음; 사본에서 'bf16' → float32), ARGS에 `--dtype bf16 --max_len 48`(이 ARM 서버는 fp16 · bf16 GEMM이 없어 64통과에 3분 넘음 — 속도만), sleep 1. 앞 두 시도(v21_h61_dryrun · dryrun2)는 이 느림 때문에 취소(로그 `logs/r80_dryrun.log` · `r80_dryrun2.log`).
- 두 길: gatefail(진짜 참조 → 관문 FAIL → 죽임 길) · pass(관문 허용치 1e9 → 624행 끝까지 → `judge_h61.read_kernel`).

## 9. 산출물 · 커널
- 커널 `blkbeansoymilk/ntl-v21-h61-atlas14g`(`kernel_p0/`, `make_h61.py`), 입력 = 대회 + siddhant code · weights + 14b-base(4개), ipynb `metadata.kaggle` 손 노트북 블록만, docker 고정 없음, `machine_shape NvidiaTeslaT4`(2×T4).
- 출력 `/kaggle/working/h61/{ref_gemini,ref_gpt,ref_claude,gem}.npy, summary.json, notebook.log, atlas.log}`. 끝 표시 `== H61 P0 DONE`, 실패 `H61 P0 FAIL`.
- 결과 → `result.md`, `EXPERIMENTS.md` "실험 21-H61". 삭제 대상: `out/v21/H61/dl/atl14_stage1.safetensors`(619 MB, 판정 뒤; Kaggle에서 다시 받을 수 있음), 스크래치 dry-run 폴더.
