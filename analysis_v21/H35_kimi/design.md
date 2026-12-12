# v21-H35 design: Kimi-K3 INT3 층 스트리밍 우도 단계 — R76 · R43 · Kaggle P0 (결과 전)

- **R75**: Av734p20에는 Kimi 단계가 없습니다(무게 0, 바뀐 행 0; 노트북 안 `kimi` 문자열은 라벨 목록 셋뿐). 켜져 있는지 볼 레버가 아니라 새 단계 카드입니다.
- **R73 grep**(`kimi` in hypotheses_v20 · v21 · git log): v20 0건. v19-H4 Kimi-K3 우도(Q1 GGUF) 닫음 38c9d42 · 44126d1. v21-H13 gpt-5.5↔kimi 짝 태그 LM FAIL(바뀐 행 0, 3a8968a). v21-H28 가족 대리 LM(Kimi-K3 대리 = 작은 열린 모델, 4f952a3) 진행 중. **같은 칸 · 같은 길(Kimi-K3 원 모델 INT3 + user prefix + GLM 기준 빼기 + L69 probe)은 닫힌 적 없음.** v19-H4와 다른 점은 3장 표.
- **R76**: CPU로 저장소 94조각 머리를 대조 → **PASS**(2장, `logs/r76_check.log`).
- **R43**: A 혼자 위에서는 모든 판이 V1 덮개 20 % 아래(4장). **빌드는 v21-H36(GLM int4 V1)이 시간을 비울 때만** 설계합니다.
- 세션: T1 v21-H35(task_6863b9eb70a3, dispatch ctx_9404120280c9). 상위 S1(ctx_e33261833b1a). 근거 카드: `out/orchestration/research/R1_kaggle_public_20261213-0520.md` ① · ⑥, `R1_kaggle_public_agy_20261213-0520.md` R1-02, `R3_external_data_agy_20261213-0519.md` R3-02.
- 기준(R18): **v21 = Av734p20**(`ntl-v20-h19-av734p20` v1, LB 0.734). P0 비교 기준 = A 근사 OOF **A_w**(v20-H7 L24 세 칸 B0 정직 OOF, 무게 3/2/1, 18-way BA 0.6428). A 전체 OOF는 없습니다.

## 1. 가설 · 바꾸는 요소 · 예산

- **가설 한 줄**: A_w top-3에 kimi-k3가 든 train 행을 Kimi-K3 INT3(원 모델, routed expert만 3비트)로 user prefix 뒤에서 읽고, GLM-5.3 int4 우도를 기준으로 빼서 kimi 열에 offset으로 더하면 kimi 재현율(A_w 0.493)이 올라 18-way BA가 +0.005 이상 오른다.
- **바꾸는 요소 하나**: A_w 위 kimi 열 offset(siddhant d9i 융합 꼴: 특징 4열 [Kimi mean, Kimi tail(t ≥ 16), GLM mean, GLM tail], 표준화, W는 kimi 열만, lam 0.003, 절편 없음). W는 공개 값을 쓰지 않고 A_w 위에서 nested로 다시 맞춥니다.
- **데이터**: train 584행 = 후보 547행(A_w top-3에 kimi, A_w 확신 차가 작은 순) + 후보 밖 진짜 kimi 37행(AUC 참고용). 커널에는 id만 들어가고 라벨은 안 들어갑니다.
- **GLM 기준**: 공개 `pb_train_int4_d9.parquet`(siddhant, GLM-5.3 int4 user prefix, train 2,699행)의 `glm53:lp_mean`과 `n_tok · lp_mean · lp_head32`로 낸 32토큰 뒤 평균. 후보 행 평균 −2.627(sd 0.575)로 공개 융합 파일의 GLM mean −2.609(scale 0.561)와 맞습니다. 32토큰 뒤 평균 −2.416 대 공개 tail(t ≥ 16) −2.434(차이는 정의 차이, 기록만).
- **예산**: Kaggle T4×2 커널 1개, 예상 kimi_stage 한 패스 1,800 ~ 2,400 s + 준비 약 5분 ≈ **35 ~ 45분**(가드 4,500 s, 승인 1.5h 안). 서버 CPU: R76 · 장부 · 판정 각 1분 안(`nice -n 10`). 받기: 코드 12MB + 저장소 머리 · 작은 파일 23MB + probe 1.2MB + 메타 = **73MB**(승인 2GB 안). 제출 0.

## 2. R76 표 — 저장소 머리 ↔ `kimi_reader.py` (CPU, 가중치 본문 0바이트, `r76_fetch_headers.py` · `r76_check.py`)

| 항목 | 저장소(andy2709/kimi-k3-int3-t4, 8 instance) | 로더가 기대하는 것 | 결과 |
|---|---|---|---|
| A1 조각 | `model-000NN-of-00094.safetensors` 94개(p0 14 · p1–p6 각 13 · p7 2), 겹침 없음 | `/kaggle/input/**/model-*-of-00094.safetensors` 글롭 | OK |
| A2 색인 | 머리 열쇠 3,180 = `model.safetensors.index.json` 3,180, 파일 배정 같음 | 머리 JSON으로 위치 계산(`Store`) | OK |
| A3 열쇠 형(v21-H2 교훈) | F32 506 · BF16 2,122 · **I32 368** · F16 184 | `DT = {BF16, F16, F32, I32}` | OK(모르는 형 0) |
| A4 config | `text_config`: L 93, H 7,168, V 163,840, E 896, topk 16, mi 3,072, 공유 2, first_dense 1, KDA 69층 · MLA 24층, `use_full_rank_gate` True | `Cfg`가 읽는 열쇠 17 + linear_attn 4 | OK |
| A5 이름 | `language_model.model.layers.{i}.…` 34개 이름 모두 있음, emb · norm · lm_head · output_attn_res 있음; 층 종류(KDA/MLA, dense/MoE)가 config와 맞음 | `W[pre + '…']`, `PFX + …` | OK(첫 실행은 `g_a_proj` · `g_b_proj` 없음으로 FAIL — 이 둘은 `use_full_rank_gate` False일 때만 읽히고 이 config는 True라 `g_proj`를 읽음. 코드 일치 고침(R55), `logs/r76_check_run1.log` 남김) |
| A6 INT3 꼴 | 92 MoE층 모두 6텐서; 층 1 w13 I32 [896, 224, 9216] · scale F16 [896, 28, 6144] · zero I32 [896, 28, 768], w2 [896, 192, 5376] · [896, 24, 3584] · [896, 24, 448] | `unpack_int3`(E, K/16, N/64, 8, 4, 3 워드) · `dequant`(G = K/128, zero 4비트 8개/워드), K · N = 3,584 · 6,144 / 3,072 · 3,584 | OK |
| A7 특수 토큰 | tokenizer_config: [BOS] 163584 · [EOS] 163585 · `<|end_of_msg|>` 163586 · `<|open|>` 163587 · `<|close|>` 163588 · `<|sep|>` 163589, `tiktoken.model` 있음 | `kimi_reader.SPECIAL` 같은 값, `kimi_prefix.txt` 특수 토큰 9개 모두 그 안 | OK |
| A8 크기 · 판 | 텐서 1.189 TB(MoE층 12.94 GB, 층 0 2.34 GB, 비층 5.59 GB) → 1,800 s 한 패스 = 660 MB/s 읽기 | — | OK |

- 판 기록: p0–p6 판 1, **p7 판 2**(kaggle models get, 12-13 05:3x). manifest.json sha256 앞 16자: p0 6ce61fcdf88187fb · p1 c440cb60f82fd86e · p2 d4eb9e3b3cd996fb · p3 ee950e2ac0d1317d · p4 e4b38e489f0f6a1e · p5 56a2830fb6ad97ea · p6 deb07444588388c8 · p7 903694bcfee29a8f.
- 코드 바이트(커널이 sha256으로 확인): `kimi_reader.py` 3814c355…, `kimi_stage.py` d78539af…, `kimi_prefix.txt` 5f7d2da7….
- CPU에서 못 본 것: 토크나이저 BPE 자체(서버 .venv에 tiktoken · regex 없음) → 커널이 같은 `Tok`으로 셈. GPU 계산 정확성은 공개 저자 기록(GGUF와 상관 0.93)만 있음.

## 3. v19-H4(닫음 44126d1)와 숫자로 다른 점

| 항목 | v19-H4 (12-09) | v21-H35 (지금) |
|---|---|---|
| 가중치 | UD-Q1_0 GGUF 466 GB, 4층 조각 23개 | INT3 routed expert + 나머지 원본, safetensors 1.189 TB, 94조각(8 instance) |
| 로더 | llama.cpp `kimi-k3` arch 따로 빌드(2,338 s) 또는 출처 모를 이진; `NTL_STATE_WIDTH` 손대기 | 순수 PyTorch 층 스트림(`kimi_reader.py`, Apache-2.0), 빌드 0, R76 PASS |
| 시간 | 글당 10.80 s + 고정 1,594 s(teddy 직선) → A′ 남는 0.37h 안 **0글** | 한 패스(토큰 ≤ 140k ≈ 900글) 1,800 ~ 2,400 s, 글당 추가 약 1 s(공개 설정) → 500 ~ 800글이 한 패스 |
| user prefix | 없음(빈 템플릿 · 접두사 셋 실험에서 무효) | Kimi 채팅 틀 + "Write a single paragraph of about 150 words, with no title or headings." |
| 기준 모델 | Qwen3-8B · Llama-8B(작은 열린 모델) | GLM-5.3 int4(라벨 모델, 같은 user prefix) |
| Kimi 자기 AUC | 날것 0.53 ~ 0.56, 기준 차 넣어 0.818, 후보 쌍 안 0.811 | 공개 기록: 날것 0.56, GLM 빼면 0.885 ~ 0.901, INT3 어려운 행 0.920(우리 대리로 P0에서 잼) |
| 결정 규칙 | SK 고정 + 강한 반대만 뒤집기 → nested +0.0004(고침 2 / 망침 1), 상한 +0.0059 | top-3 후보 행 kimi 열 offset 융합(L-BFGS, lam 0.003) |
| 입력 수 | A′ 47 + 4 = **51**(한도 50 넘음) | A 48 + 8 instance + 코드 1 = **57** → 빌드 때 안 쓰는 입력 ≥ 7개 빼야 함(R1: 약 29개 미사용, kirilltym 판 25) |
| 저장 접근 | 카드에 적힌 두 저장 **403** | 공개(머리 94개 받음) |

## 4. R43 시간 장부 (`ledger_h35.py`, `logs/ledger.log`)

근거: V1 창 2.10h → 계획 987글(0.247), 1.80h → 782글(v21-H4 1.6) → 창 1h당 683글. 덮개 → BA Δ는 v21-H4 1.5 (나) A 근사 + SK 열. Kimi 후보 = A top-3에 kimi(A_w 20.3 % → 시험 811글, 공개 카드 11 % → 440글).

| 판(패스 1,800 s) | 들어가는 시간 | V1 창 | 덮개 | 덮개 Δ | R43 |
|---|---|---|---|---|---|
| L1 Kimi 전체 + GLM 기준 따로(glm_stage) | 0.95 ~ 1.15h | 0.95 ~ 1.15h | 0.049 ~ 0.085 | −0.024 ~ −0.035 | 안 됨 |
| L2 Kimi 전체, GLM 기준 없음 | 0.66 ~ 0.76h | 1.34 ~ 1.44h | 0.117 ~ 0.135 | −0.012 ~ −0.016 | 안 됨 |
| L3 L69 probe만(층 0 ~ 69) | 0.41h | 1.69h | 0.177 | −0.006 | 안 됨 |
| (패스 2,400 s면) L1 · L2 · L3 | 1.12 ~ 1.32 · 0.82 ~ 0.93 · 0.54h | | 0.021 ~ 0.056 · 0.089 ~ 0.106 · 0.155 | −0.018 ~ −0.042 | 안 됨 |

- **V1 덮개 20 %를 지키며 V1에서 뺄 수 있는 시간은 0.274h = 985 s**로 Kimi 한 패스(1,800 s)보다 짧습니다. 그래서 **A 혼자 위의 어떤 Kimi 판도 R43(덮개 ≥ 20 %)를 못 지킵니다.** 기대 이득(공개 +0.005 ~ +0.012)보다 덮개 손실(−0.012 ~ −0.035)이 큽니다.
- **L4(빌드 조건)**: v21-H36(GLM-5.3 int4 층 스트림으로 V1 바꾸기)이 덮개 ≥ 0.247을 지키며 X h를 비우면, Kimi 한 패스 0.76h(+ 2,400 s 패스면 0.93h) + 후보 행을 H36 GLM 패스에 더한 몫 약 0.23h ≤ X일 때만 덮개 손실 0입니다. X는 H36 결과로 정합니다.
- 그래서 이 P0는 "H36이 시간을 비웠을 때 쓸 신호가 있는가"를 잽니다. P0 PASS이고 H36이 X ≥ 1.0h를 보이면 빌드 설계(Av734p20 사본 + H36 + Kimi 셀, 입력 ≤ 50)를 S1에 올립니다(빌드는 S1 승인 뒤).

## 5. P0 (Kaggle T4×2, 커널 `blkbeansoymilk/ntl-v21-h35-p0`)

- 노트북 한 셀(`nb_h35.py` → `make_h35.py`): ipynb `metadata.kaggle`은 trimmed 꼴(accelerator nvidiaTeslaT4 · isInternetEnabled false · language python · sourceType notebook · isGpuEnabled true만). 입력 10개: 대회 1 + 모델 8 instance + `siddhantrajhans/name-that-llm-pipeline-code` 1. docker 고정 없음.
- 커널 안: 코드 3파일 sha256 확인 → 94조각 확인 → `Tok`으로 토큰 수를 세어 한 패스(≤ 138,000토큰)에 맞게 뒤쪽(낮은 순위) 행을 자름 → `kimi_stage.py texts.tsv out.tsv --prefix kimi_prefix.txt --max_tokens 512 --pool_layers 69 --full_rows N --budget 4200` → `out.tsv`(행마다 토큰 log p · 기대 log p · 분산) · `pooled.npz`(층 69 풀링 7,168차원) · `summary.json`. 가드 4,500 s에서 kimi_stage를 끔.
- 끝 표시 `== H35 P0 DONE`(읽은 행 ≥ 95 %), 실패 `H35 P0 FAIL`.

## 6. 판정 (`judge_h35.py`, 이 커밋에 고정)

- **(1) kimi AUC**: 후보 행(A_w top-3에 kimi, 읽은 행)에서 F1 4열 표준화 → 로지스틱(C 1.0, kimi 대 나머지)을 B0 5 fold 교차 맞춤한 점수의 AUC.
- **(2) nested 18-way Δ**: fold j 후보 행에 A_w + (X·w) e_kimi, w는 fold ≠ j 후보 행에서 평균 CE + 0.003‖w‖² 최소화(표준화도 그 행으로). 2,699행 BA − A_w BA(`ntl_eval.wba`), 95 % 구간 · 고침 · 망침 · f · 2SD는 v20-H20 `paired`(prompt 묶음 bootstrap 2,000).
- **PASS = AUC ≥ 0.90 ∧ Δ ≥ +0.005**(S1 문턱 그대로). **FAIL(닫음) = Δ ≤ 0 ∨ AUC < 0.80.** 그 사이 = 묶음(신호는 있으나 문턱 아래, 다시 돌리지 않음).
- **장부 관문(따로)**: 실측 kimi_stage 시간 ≤ 2,400 s ∧ 읽은 행 ≥ 95 %. 신호 PASS여도 장부 FAIL이면 빌드 설계를 하지 않고 숫자만 올립니다.
- 참고 팔(판정 밖, 같은 로그에 적음): F2 = F1 + 모멘트 5열(Kimi dz_mean · fdg · ent_mean, GLM z_mean · ent_mean), K = Kimi 2열만(기준 없음), PH = F1 + 정직 L69 probe 점수(fold 안 표준화 → PCA 32 → LR C 0.1), PP = 공개 `kprobe_d9_69_c01.npz` w 0.1(공개 probe는 train 전체로 맞춘 것이라 **in-sample 낙관**, 라벨 순서 알파벳 → 우리 순서로 바꿈).
- selftest(`logs/selftest.log`, 결과 전): 무작위 Kimi 특징 Δ +0.0004 · AUC 0.662(GLM 기준 열만으로도 0.66) → FAIL, 라벨 누설 Kimi 특징 Δ **+0.0089** · AUC 1.000 → PASS, 행 빠짐 → 장부 FAIL. **누설 특징의 Δ +0.0089가 이 융합 꼴의 사실상 상한**입니다(A_w가 후보 안 kimi 113행 중 이미 맞힌 행이 많음). 문턱 +0.005는 그 56 %라 엄격합니다(v19-H4 상한 +0.0059와 같은 크기).
- 대리의 한계(추정): A 최종 확률은 A_w보다 셉니다(LB 0.734 대 A_w BA 0.643). A에서 top-3 후보는 더 적고(공개 11 %) 고칠 행도 다를 수 있습니다.

## 7. 외부 자료 (slug · 올린 이 · 라이선스 · 판)

| slug | 올린 이 | 라이선스 | 판 · 날짜 | 쓰는 곳 |
|---|---|---|---|---|
| `andy2709/kimi-k3-int3-t4`(Models, PyTorch, int3-t4-p0 ~ p7) | NguyenThanhNhan(LB 2위 0.838) | Kimi K3 License(Moonshot AI, 설명 · 각 instance LICENSE; 내부 사용 조건 없음) | p0–p6 판 1, p7 판 2, 11-25; 원 모델 moonshotai/Kimi-K3 1f5d44f794 | 커널 입력 8 |
| `siddhantrajhans/name-that-llm-pipeline-code` | siddhantrajhans | Apache-2.0 | 12-12 07:38(데이터셋 id 14301848), 파일 sha256 위 | `kimi_reader.py` · `kimi_stage.py` · `kimi_prefix.txt`(커널), `pb_train_int4_d9.parquet` · `kint3_fusion_d9i_top3_kp69.json`(서버 판정) |
| `siddhantrajhans/name-that-llm-pipeline-weights` 중 `kprobe_d9_69_c01.npz`만 | siddhantrajhans | Apache-2.0 | 12-12 07:40, 1.2MB | 참고 팔 PP(서버) |
| (B안 ③ 장부만, 이 P0에는 안 씀) `rameshln/ntl-glm53-flash-int4-store`(Models, PyTorch, int4-g64-p1 ~ p3; R3 agy 0651 R3b-01 · R1 2차 ③) | Ramesh Arvind(rameshln) | MIT | p1–p3 판 1, 합 184.4 GB(55.8 + 64.3 + 64.3, kaggle models get 12-13 07:1x) | 장부 10장 |
| (B안 ④ 장부만) `naotaka1128/ntl-moonlight-16b-a3b` | naotaka1128(ML_Bear) | MIT | 12-10, `moonshotai/Moonlight-16B-A3B-Instruct@4e735b07` 사본 32GB(R1 2차 카드 값) | 장부 10장 |

- 남의 가중치(Kimi INT3)는 사용자 12-09 14:2x 해제 범위입니다. train 글 외부 전송 없음(커널은 Kaggle 안에서 대회 train.csv를 읽음). 키 출력 · 커밋 없음.

## 8. 파일 · 삭제

- 코드: `r76_fetch_headers.py`, `r76_check.py`, `ledger_h35.py`, `nb_h35.py`, `make_h35.py`, `judge_h35.py`, `kernel_p0/`, `ids.json`(584 id 순서), `req/p0.json`. 로그: `logs/`.
- 받은 것: `out/v21/H35/ext/`(73MB, 코드 · 머리 · probe). 커널 출력: `out/v21/H35/kernel_out_p0/`.
- 삭제(판정 입력 뒤): `out/v21/H35/selftest/`(smoke). `out/v21/H35/ext/kimi_meta/*/headers/`는 R76 근거라 남김. 커널 출력(out.tsv · pooled.npz)은 남김(빌드 때 W 맞춤 재료). 체크포인트 · 캐시는 만들지 않음.

## 9. 덧붙임 1 (결과 전, 12-13 06:3x; S1 06:2x "H36 결과 — INT4 V1이 약 0.54h 남김, R43 장부에 'INT4 V1 + Kimi' 합친 판을 B안으로", R74)

P0 커널은 아직 대기(expq queued)입니다. 아래 문턱은 어떤 결과도 보기 전에 정했습니다.

### 9.1 B안 장부 (`ledger_h35.py` 덧붙인 절, `logs/ledger.log`)
근거: v21-H36 result 3장 — INT4 V1 1.564h(5,630 s) · 덮개 0.3272(1,326글) · 남는 약 0.54h(1,930 s), GLM INT4 한 패스 1,450 s, Flash IQ3 512토큰 글당 약 2.46 s. Kimi 몫이 남는 시간을 넘으면 Flash 덮개를 줄여 냅니다.

| B판 (패스 1,800 s) | 후보 440글 | 후보 811글 |
|---|---|---|
| B1 Kimi 전체 + GLM 기준(H36 GLM 패스에 후보 행 더함) | 2,840 s → 덮개 0.235 OK | 3,615 s → 0.156 **안 됨** |
| B1′ 같음, GLM 둘째 패스 | 3,810 s → 0.136 안 됨 | 4,181 s → 0.099 안 됨 |
| B2 L69 probe만 | 1,475 s → 0.327 OK(덮개 손실 0) | 같음 |
| B3 Kimi 전체, GLM 기준 없음 | 2,360 s → 0.284 OK | 2,731 s → 0.246 OK |

- 패스가 2,400 s면 B1은 둘 다 안 됨(0.174 · 0.095), B3는 440글만 OK(0.223), B2는 OK(0.327).
- 그래서 B안의 실제 후보는 **B1(후보를 top-3 대신 더 좁게, 약 440글 이하로) · B2 · B3**이고, 어느 것을 짓느냐는 P0 팔 F1 · PO · K의 크기로 고릅니다.
- 입력: H36 판 53 + Kimi 8 = 61 → 죽은 입력 ≥ 11개 빼야 함.

### 9.2 합친 대리 (R74, `judge_h35.py`에 `combined()` 더함)
- 바탕: v21-H36 `out/v21/H36/p0_logits.npz`(같은 B0 fold · LABELS 확인). base0 = `iq3_A_at_0.243`(BA 0.6861, A 꼴 V1), H36 단독 = `int4_at_c`(0.6931).
- H35 단독 = base0 + Kimi F1 offset(nested), **합친 = int4_at_c + Kimi F1 offset(nested)**, 모두 base0 대비 Δ. 후보 = 그 바탕의 top-3에 kimi ∧ 우리가 읽은 행(읽은 행은 A_w 기준으로 골라 base0 후보 632행 중 506행만 덮음 → 합친 대리는 조금 보수적).
- **PASS_B = 합친 Δ ≥ max(H36 단독 Δ, H35 단독 Δ) + 2 SD(합친 paired) ∧ 95 % 아래 > 0.** 이 하나만 B안 판정에 씁니다(R74).
- 참고(판정 밖): B1 = `int4_at_0.243` + F1, B3 = `int4_at_c` + Kimi 2열만, B2 = `int4_at_c` + 정직 probe 한 열. A_w 위 참고 팔에 PO(정직 probe 한 열만)도 더함.
- selftest(다시 돌림, `logs/selftest.log`): 무작위 합친 Δ +0.0085 < 문턱 0.0145 → FAIL, 누설 합친 Δ +0.0260 ≥ 문턱 0.0260 → PASS. 주 판정(F1 · 문턱 0.90 / +0.005)은 바꾸지 않았습니다.

## 10. 덧붙임 2 (결과 전, 12-13 07:0x; S1 06:5x "R1 2차 ③ Flash INT4 · ④ Moonlight를 장부 · B안에")

P0 커널은 아직 대기(expq queued; 앞의 H30 · H31 커널이 Kaggle 쪽 QUEUED)입니다. 근거: `out/orchestration/research/R1_kaggle_public_20261213-0650.md` 카드 ③ · ④. 숫자는 카드 추정이며 우리 실측이 아닙니다.

- ③ Flash도 INT4 스트림(`rameshln/ntl-glm53-flash-int4-store`, 3조각 172GB, MIT): H36 V1 5,630 s 중 Flash IQ3 4,035 s → 600 ~ 800 s. 남는 시간 1,930 s → **5,165 ~ 5,365 s**(덮개 0.3272 그대로).
- ④ Moonlight-16B-A3B(`naotaka1128/ntl-moonlight-16b-a3b`, `moonshotai/Moonlight-16B-A3B-Instruct@4e735b07` 사본, MIT): NF4 한 장, 올리기 약 200 s + 행당 0.2 s. GLM 기준 대신 Kimi 기준(M: 후보 행만, M-all: 4,000행 전부, 후보 고르기에도).

| 판 (패스 1,800 s) | 후보 440 · 덮개(H36 / +③) | 후보 811 · 덮개(H36 / +③) |
|---|---|---|
| B1 Kimi + GLM 기준(GLM 패스에 더함) | 0.235 / 0.327 | 0.156 안 됨 / 0.327 |
| B1′ Kimi + GLM 둘째 패스 | 0.136 안 됨 / 0.327 | 0.099 안 됨 / 0.327 |
| M Kimi + Moonlight(후보만) | 0.254 / 0.327 | 0.209 / 0.327 |
| M-all Kimi + Moonlight 4,000행 | 0.182 안 됨 / 0.327 | 0.144 안 됨 / 0.327 |

- 패스 2,400 s면 H36만으로는 모두 안 됨(0.038 ~ 0.193), **+③이면 모두 0.327**(`logs/ledger.log`).
- 읽기: **③이 있으면 Kimi 단계는 느린 노드에서도 V1 덮개를 깎지 않습니다.** ③이 없으면 B1은 후보 ≤ 440글 · 빠른 패스일 때만, M(Moonlight 후보만)은 패스 1,800 s일 때만 들어갑니다.
- 입력 수: H36 53 + Kimi 8 + ③ 2(+3 − 1) + ④ 1 = 64 → 죽은 입력 ≥ 14개 빼야 50.
- ④의 신호는 이 P0에 없습니다(train Moonlight 특징이 따로 필요, 카드 ④ P0). 이 P0의 `out.tsv`는 그 카드에서 AUC(Kimi − Moonlight) 대 AUC(Kimi − GLM) 비교 재료로 남깁니다. 판정 문턱은 바꾸지 않았습니다.

## 11. 덧붙임 3 (결과 전, 12-13 07:2x; S1 "B안을 'GLM+Flash INT4 + Kimi (+ q38r)'로", R1 agy 0652 R1B-01)

- 가정(추정, 카드 값): GLM-5.3 · Flash 둘 다 INT4면 V1 2.10h → **0.60h(2,160 s)**, 덮개 0.3272 유지 → 남는 **5,400 s**. q38r 늦은 칸(v21-H37) = 올리기 + 1,000행 상한 0.44h(1,584 s)로 셈.
- **B안 최종 꼴 = Av734p20 + GLM · Flash INT4 V1 + Kimi B1(후보 행 GLM 기준을 GLM INT4 패스에 더함) + q38r.** 패스 1,800 s: 후보 440글 4,424 s · 811글 5,199 s → 덮개 0.327 그대로. 패스 2,400 s: 5,024 s(0.327) · 5,799 s(**0.267**, OK). 안 되는 것은 "GLM 둘째 패스 + 811글 + 느린 패스 + q38r"(0.181) 하나(`logs/ledger.log` 셋째 표).
- 입력: Av734p20 48 + GLM INT4 6 + Flash INT4 3 + siddhant 코드 1 + Kimi 8 − IQ3 조각 3 + q38r(H37 몫) → 60 안팎 → 죽은 입력 ≥ 10 ~ 14개 빼야 함(R1: 약 29개 미사용).
- 이 꼴의 시간 셈은 모두 카드 · 공개 설정 값입니다. Kimi 한 패스는 이 P0 실측(장부 관문 ≤ 2,400 s)으로, V1 0.60h는 R1B-01 P0로 확인해야 합니다. 판정 문턱은 바꾸지 않았습니다.
