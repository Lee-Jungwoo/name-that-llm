# v21-H31 design: 꺼진 ATLAS 단계 켜기 (R2 K3 + agy R2-05 겹침) — 결과 전 커밋

- T1 v21-H31 (task task_b9b8416b695f, dispatch ctx_903c597092bc). S1 12-13 05:2x. 카드 `out/orchestration/research/R2_papers_20261213-0517.md` K3, 겹침 `R2_papers_agy_20261213-0516.md` R2-05(S1 05:3x 메일).
- 기준(R18): v21 = Av734p20(`blkbeansoymilk/ntl-v20-h19-av734p20` v1, LB 0.734), 사본 `analysis_v20/H19_av734/kernel_Av734p20/`.

## 0. R73 · R75 · R76 (첫머리)

- **R73**: `grep -n -i atlas analysis_v18~v21/hypotheses_v*.md` → v21-H31 이 줄 하나뿐(닫힌 길 없음). EXPERIMENTS 7532행 "V46 → V51 … comp_stack · atlas 빠짐"(공개 저자 쪽 기록)뿐. grep 시점 HEAD `4f0e439`.
- **R75 (실행 중 무게 · 바뀐 행)**: **무게 0, 바뀐 행 0.**
  - `infer.py`(셀 24) `--atlas_mode` 기본 `off`, `--atlas_member_w` · `--atlas_w` 기본 0. 셀 27 cmd에 `--atlas_*` 인자 없음. 우리 A 계열 사본 전부(analysis_v18 ~ v21 kernel_* 안 atlas 코드가 든 ipynb 48개)에서 cmd에 `--atlas_mode`를 넘기는 곳은 0곳입니다(`add_argument`뿐).
  - 채점 런 로그는 볼 수 없습니다. 볼 수 있는 커밋 로그(`out/v20/H19/kernel_out_Av734p20/*.log`, FAST_COMMIT)의 atlas 줄은 `Writing atlas_infer.py` 하나뿐입니다.
  - **더해서, 스위치만 켜도 0행입니다(코드 읽기, P0 (1)에서 로그로 확인):** `atlas_infer.Scorer.__init__`은 `meta['config']`를 읽는데, 붙은 묶음의 `atlas_bundle.json` 열쇠는 `labels · training_config · completed_steps · data_sha256 · method_reference · implementation · readout · files`입니다(`config` 없음). → `KeyError('config')` → `infer.py`의 `except`가 `ATLAS SKIPPED`를 찍고 `write(P, 'final blend')`가 같은 P를 다시 씁니다.
  - 그래서 R75 규칙("무게 0 · 바뀐 행 0이면 카드를 짓지 않음")에 걸립니다. 이 카드는 "꺼진 단계를 켜는" 카드라 스위치가 꺼진 것이 전제입니다. 그래서 **'켜면 실제로 도는가 · 시간이 되는가'만 P0로 재고**, 판 짓기(사본 한 줄)는 P0 PASS 뒤로 미룹니다.
- **R76 (외부 형식, 서버 CPU, 12-13 05:2x)**: 데이터셋 `josephadamski91/ntl-atlas-qwen3-8b-v1`(최신 판, 파일 목록 · JSON · `adapters.safetensors` 머리를 받아 대조, 받은 파일은 scratch에서 지움).

| 항목 | 묶음(데이터셋) | `atlas_infer.py`(Av734p20 셀 14)가 기대하는 것 | 맞음? |
|---|---|---|---|
| 위치 | `atlas_adapter/atlas_adapter/atlas_bundle.json` 등 | `glob('**/atlas_bundle.json')` 아님, `--atlas_dir` 직접 | 경로 인자 필요 |
| 설정 열쇠 | `training_config`(rank 16, alpha 32, max_length 512, dropout 0.05) | `meta['config']['rank' · 'alpha' · 'max_length']` | **아니오 → KeyError** |
| 라벨 | 18개, 알파벳 순(`claude-fable-5` … `qwen3.8-max`) | `scorer.labels.index(l)`로 맞춤 | 예 |
| 텐서 | 289개: 36층 × {q,k,v,o}_proj × {a (16, 4096), b (18, out, 16)} F32 + `control` (18, 1, 4096) F32 | `SourceLinear` a (rank, in) · b (src, out, rank), `control` (src, 1, hid) | 예(이름 `base.model.layers.N.self_attn.X.a/b`, 모양 · dtype 같음) |
| sha256 | `adapters.safetensors` 29e9b32e…06106 = 묶음 `files` 값 | — | 예 |
| 보정 파일 | **없음**(`atlas_head.json`, `atlas_head_meanlp.json` 둘 다 없음) | `head` 모드: `self.head['std' · 'a' · 'b']`, `lite` 모드: `self.lite['slope' · 'b']` | **아니오 → lite · head는 고쳐도 TypeError. `mix`(원 prod 읽기)만 보정 없이 돎** |
| 베이스 | Qwen/Qwen3-8B-Base rev 49e3418f…, fp16 고정 | `--atlas_base` = A의 `B8`(`qwen-lm/qwen-3/Transformers/8b-base/1`) | 같은 모델(추정, Kaggle 판 sha는 안 봄) |
| 학습 자료 | **"Exact official 2699-row training file only", 5 epoch, 110 step** | — | **공식 train 전 행 in-sample** |

- **외부 가중치 칸**: `josephadamski91/ntl-atlas-qwen3-8b-v1`(Joseph Adamski, 가중치 CC BY-SA 4.0 · 코드 Apache 2.0, 최신 판 파일 2026-10-20, adapters sha256 `29e9b32e09679ae4e3b2cdf0729c7011ecee730fdb0f20982593af0b40806106`) + 베이스 `qwen-lm/qwen-3/Transformers/8b-base/1`(Apache 2.0). P0 대조 행: `blkbeansoymilk/ntl-open-pool-v20`(우리 비공개 사본, crtproduction Open Pool Kaggle 판 20, CC BY-SA 4.0).

## 1. 공개 저자가 ATLAS를 끈 까닭 (찾은 것)

| 출처 | 내용 |
|---|---|
| `josephadamski91/teach-the-model-10-atlas` · `apex-v4-10-atlas` (어댑터 저자) | 10% 확률 섞기(`P = 0.9 P + 0.1 P_atlas`)로 LB +0.002(0.549 → 0.551, 0.556 → 0.558), +0.003 ~ +0.004(0.563, 0.569), **+0.007(0.600 → 0.607)**. test 전체를 18 출처로 다 읽음(`batch_size=1`) |
| `omerfarukmerey/0-663-0-660-v31-atlas-20` | V31(0.660) + ATLAS 20%(top-2 마진 < 0.3 행만) = **0.663**, 30% = 0.663, **0.651 판 + 20% = 0.652(+0.001)**. "ATLAS runs to its deadline": 남은 몇 시간을 ATLAS에 주고도 마진 행을 다 못 읽어 짧은 글부터 읽음 |
| 우리 A 계열(`infer.py` 셀 24) | 위 V31 계보의 `atlas_mode mix`에 `lite · head` 모드를 더한 코드가 남았으나, cmd에서 인자가 빠졌고(v18 A부터) 보정 파일 · `config` 열쇠가 붙은 묶음과 맞지 않음 |
| EXPERIMENTS 7532 | V46 → V51에서 comp_stack · atlas 빠짐(공개 저자 기록) |

- 정리(추정): 끈 까닭은 **시간**입니다. 18 출처 × 8B 전체 읽기는 test 4,000행에 몇 시간이 들고, 0.68 위 계보는 그 시간을 27B 판독기 · GLM V1 우도에 썼습니다. 점수 쪽 근거는 **바탕이 셀수록 이득이 줄어듦**(0.600에서 +0.007, 0.651에서 +0.001)입니다. 토론 글은 Kaggle CLI로 볼 수 없어 읽지 못했습니다.

## 2. R2-05(agy) 겹침 정리 (S1 05:3x)

- R2-05 (b) "셀 13 `atlas_infer` 켜기"는 이 카드와 같은 줄입니다. **겹치는 P0 = ATLAS 8B 18 출처 읽기의 T4×2 시간 · 형식 탐침 하나**로 합칩니다(이 P0의 (2) · (3)이 R2-05 (ii) 새 어댑터 학습 카드의 추론 시간 장부로도 쓰입니다).
- 다른 것: R2-05 (a) `clm_member` lp에 `exp(-gap/t)` 집계 = R2 K12와 같은 CPU 카드(학습 0)라 여기서 하지 않습니다. R2-05 (ii) Gemini · Claude 전용 새 `SourceLinear` 학습은 바꾸는 요소가 "새 가중치"라 다른 카드입니다.
- 참고(새 카드 거리, 판정 밖): `siddhantrajhans/name-that-llm-pipeline-weights`(Apache 2.0, H29가 받은 `out/v21/H29/ext/sidd/`)에 **Open Pool로 학습한 ATLAS 8B · 14B 무리 융합**(GPT · Claude · Gemini)이 있고, 그 저자 CV(0.730 스택 위) 0.7302 → 0.7387(8B) · 0.7421(8B + 14B)을 적었습니다. 공식 글을 안 본 가중치라 정직 대리가 됩니다. R2-05 (ii)를 우리가 학습하기 전에 먼저 볼 것(R34 "공개 가중치 먼저").

## 3. 브리프와 다른 점 (결과 전)

- 브리프의 "train 2,699행 대리 P0(A 근사 위 18-way 쌓기 Δ)"는 **할 수 없습니다.** 어댑터가 그 2,699행 전부로 5 epoch 학습됐습니다(묶음 `data_policy`). train 행 Δ는 in-sample이라 부풀고, 정직한 fold 판이 없습니다.
- 대신: (a) 켜면 도는지와 시간(R43 문턱 ①)을 먼저 재고, (b) 학습에 없던 Open Pool 행 180개에서 단독 18-way BA(정직)와 train 180행(in-sample 참고)을 함께 잽니다. 정직한 18-way 쌓기 Δ는 A 근사가 같은 풀 행에 있어야 해서 L24 세 칸 읽기가 따로 들고(추정 Kaggle 약 1h), 승인 범위(1.2h)를 넘으므로 문턱 ① · ② PASS 때만 결정 요청으로 올립니다.

## 4. P0 (Kaggle T4×2, 결과 전 문턱)

- 커널 `blkbeansoymilk/ntl-v21-h31-atlasp0`(`kernel_atlasp0/`, `make_h31.py`, 노트북 sha `ca15d716…`). 입력: 대회, `qwen-lm/qwen-3/Transformers/8b-base/1`, ATLAS 묶음, `blkbeansoymilk/ntl-open-pool-v20`. 메타는 trimmed 꼴.
- 셀 1 · 2 = Av734p20 셀 12(`pipe.py`) · 14(`atlas_infer.py`) **바이트 그대로**(sha `9d6cd28f…` · `a93fac55…`).
- 셀 3:
  1. **R75 로그**: 고치지 않은 `atlas_infer.Scorer`를 묶음에 그대로 걸어 예외를 찍음(기대: `KeyError('config')`).
  2. 고친 사본(`cfg = meta.get('config') or meta['training_config']` 한 줄)으로 읽기. **full 18 출처**(`Scorer.run`, A 기본 bs 4 · chunk 3 · workers 2, 5열 = mean_lp + prod T 1 · 2 · 4 · 8) on E 180 + T 180행, 마감 시작 + 50분.
  3. **lite top-6**(`run_candidates`, full의 mean_lp top-6 후보) on E 180행, 마감 + 62분. 같은 후보에서 lite mean_lp와 full mean_lp가 같아야 함(코드 일치, max|Δ| 보고만).
- 행(`make_h31.py`, RandomState(0)): E = 풀 판 20에서 `flag_kb_proxy_after_ruling` · `flag_train_prompt_regen` · `flag_near_train_prompt` 아님, `max_cos_train` < 0.3, ystsuji 출처 뺌(R52), train 글과 같은 글 뺌, 단어 수 train 5–95 %(44 ~ 224), prompt_group마다 1행, 라벨마다 10행(후보 204,334행, 출처 50여 개). T = train 라벨마다 10행.
- 판정(`judge_h31.py`, selftest `logs/selftest.log` 통과):
  - **문턱 ① 시간(R43)**: T4000(cfg) = 읽어 올리기 + 4,000 × 몫 × 행당 초. 계획한 cfg = {lite6, full18} × {마진 < 0.3 (몫 0.3075), 마진 < 0.1 (몫 0.1160)}(몫은 A_w B0 OOF 2,699행의 top-2 확률 차; A는 더 뾰족해 실제 몫은 이보다 작을 수 있음, 추정). **가장 싼 cfg가 ≤ 0.35h(1,260 s)이면 PASS.**
  - **문턱 ② 정직 단독**: E 풀 행 18-way BA(prod 읽기 = mix 모드가 쓰는 원 읽기) **≥ 0.35**(우연 0.056; A_w 정직 OOF 0.640의 반쯤 아래면 쌓아도 이득이 없다고 봄, 추정).
  - 결론: ① FAIL → **FAIL(시간), 붙은 ATLAS 켜기 닫음**. ① PASS ∧ ② FAIL → FAIL(정직 단독 약함). 둘 다 PASS → **미결**: 2단계(풀 행 ≥ 900, A 근사 = L24 세 칸 full 어댑터 plain 로짓 평균; 문턱 18-way Δ ≥ 2√(f/n) ∧ 95 % 구간 아래 > 0 ∧ 고침 > 망침 × 1.3)를 결정 요청으로 올림. R74: 기대 Δ(+0.004 × p 0.20)가 잡음(0.003) 아래라 단독 LB 탐침은 내지 않고 합친 대리로만.
  - 참고(판정 밖): T in-sample BA, E vs T 차(과적합 폭), mean_lp argmax BA, lite · full 일치.
- GPU: 올리기 약 5분 + full 360행(추정 2 ~ 5 s/행 → 12 ~ 30분, 마감 50분) + lite 180 × 6(추정 5 ~ 10분, 마감 62분) → **최대 약 1.05h**(승인 1.2h 안). expq timeout 1.5h(대기 포함). 서버 CPU: 판정 1분.

## 5. R43 시간 장부 · R69

- A는 9h를 거의 다 씁니다(셀 26 `COMP_SEC = 0.0`: "+30m GPU headroom reserved for V1"). V1 GLM 단계가 마감에 묶여 있어 **ATLAS에 쓴 시간은 그대로 V1 창에서 빠집니다**(V1 덮개 ≥ 20 % 규칙). 그래서 문턱 ①을 0.35h로 둡니다(카드 값 그대로).
- R69: 이 판은 "무게만 바꾼 판"이 아닙니다. 새 단계를 켜는 것이고, 실제로는 **코드 고침이 함께 듭니다**(`config` 열쇠 한 줄 + `mix` 모드 또는 lite 보정 파일을 우리가 맞춤). PASS 뒤 사본 판은 그 두 줄과 cmd 인자를 적습니다.

## 6. 삭제

- 판정 뒤: 서버 scratch에 받은 묶음 사본(`adapters.safetensors` 463MB 등)은 R76 대조 뒤 바로 지움. 커널 출력(`out/v21/H31/kernel_out_atlasp0/`, npz 수 MB)과 로그는 남깁니다. 체크포인트 · 캐시는 만들지 않습니다.

## 7. 덧붙임 B (S1 06:5x, 결과 전): ATLAS 4B 쌍 결투 CPU P0 (R1 2차 카드 2)

- 근거: `out/orchestration/research/R1_kaggle_public_20261213-0650.md` 카드 2. Kaggle atlasp0가 QUEUED인 동안 CPU로 잽니다.
- 재료(외부 가중치 칸): `harshitakumari256/ntl-atlas-bundle` v1(Harshita Kumari, CC BY-SA 4.0, 10-24). `oof_all.parquet` sha256 `59088858…236798`: 4B ATLAS(Qwen3-4B-Base 고정, 풀 34.9k 1 epoch → 공식 3 epoch)의 **5 fold 프롬프트 묶음 OOF** LL 18열(저자 OOF BA 0.427). 가중치 파일(518MB)은 받지 않습니다. 규칙 코드: kirilltym 노트북 `atlas_rules.py` · `check_duels.py` · `kimi_plan.py` 바이트 그대로(`ext_kt/`, modified Apache 2.0). 27B OOF `out/v21/H29/ext/sidd/oof__q38r4__oof.npz`(siddhantrajhans, Apache 2.0)는 재현에만 씁니다. 토크나이저는 서버의 Qwen3-8B-Base(rev 49e3418f, 4B와 같은 Qwen3 어휘, 추정 → 재현 관문이 확인).
- 바꾸는 요소 하나: A 근사 결정 뒤 결투 단계 하나. **규칙 상수는 고정**(무게 0.40, gap < 1.75, ±8 자름, GLM · GPT · Kimi 둘 중 하나라도 있으면 뺌, 도전자 `can_write`). 쌍 보정(평균 · 분산)은 **B0 fold ≠ j 행으로 맞춰 fold j에 적용**(nested). ATLAS OOF 자체의 fold는 저자 분할이지만, 행마다 OOF라 정직합니다.
- 비교 기준: A_w(`judge_h20.load_base`, L24 세 칸 B0 OOF 평균, BA 0.6402). 짝 차이는 `judge_h20.paired`(프롬프트 묶음 bootstrap 2,000, RandomState(0)), SD = √(f/2,699).
- **재현 관문(코드 일치 탐침, 먼저)**: `duel_h31.py --repro` = kirilltym `check_duels.py --keep-kimi`를 공개 입력으로 돌려 "Read 471 pairs" · "Changed 47 corrected 25 lost 10" · BA 0.66906 → 0.67461이 나와야 함. 어기면 판정하지 않고 차이를 적습니다.
- **PASS(결과 전 고정)** = 넷 다: ① Δ(결투 − A_w) ≥ 2 SD ② 95 % 구간 아래 > 0 ③ 고침 ≥ 망침 × 1.5 ④ A_w가 틀린 결투 행 중 2위가 정답인 비율 ≥ 0.30(공개 146 / 471 기준 0.31). **묶음** = 0 < Δ이나 PASS 아님. **FAIL** = Δ ≤ 0. 무게 곡선(0 · 0.2 · 0.6 · 1.0)은 참고만, 무게를 고르지 않습니다.
- 위험(추정): A_w gap 눈금이 27B(공개 재현 바탕)와 달라 1.75 · 0.40이 맞지 않을 수 있음. 실제 A는 A_w보다 세서 이득이 더 줄어듦.
- GPU P0와의 관계(결과 전): PASS면 H31 GPU 쪽은 "4B 결투 단계를 Av734p20 사본에 붙이는 판"의 **시간 확인만**(kirilltym 표기 T4 13 ~ 30분, Qwen3-4B-Base는 A에 이미 붙음)으로 줄이는 안을 S1에 올리고, 8B atlasp0는 R75 · 시간 기록으로만 둡니다. FAIL · 묶음이면 8B atlasp0를 그대로 기다립니다.
- CPU: 서버 1코어 수 분(nice -n 10). 삭제: `out/v21/H31/atlas4b/`(600KB)는 남깁니다(OOF 표).

## 8. 덧붙임 B2 (S1 06:5x, 결과 전): 같은 결투를 H34 틀 바탕 위에서 (R1B-02)

- S1: agy R1B-02(kirilltym ATLAS-4B 결투, q38r4 위 +0.0056)는 7절과 같은 것 → q38r4 위 몫도 H34 틀로 함께 잽니다. **7절 결과(A_w 위 Δ +0.0041, 묶음)는 이 절 커밋 전에 이미 나왔습니다.** 그래서 이 절의 문턱 · 규칙은 7절과 **똑같이** 두고, 무게 · 1.75 · 바탕 몫을 고치지 않습니다(R55).
- 바탕 셋(`duel_h34frame.py`, measure_h34.py를 runpy로 그대로 불러 B 재현 0.7109 ± 0.001 assert 포함):
  - (i) **q38r4_oof 단독**(공개 재현 틀. 다른 점은 쌍 보정만 B0 nested라는 것),
  - (ii) **H34 B**(S0 w321 + nq8 + PB-115 mt_lr, BA 0.7109),
  - (iii) **B + q38r4_oof**(H34 nested 몫, H34의 가장 센 대리; 주 입력).
- 각 바탕에서 7절 판정 넷(2 SD · 구간 아래 > 0 · 고침 ≥ 망침 × 1.5 · 2위 정답 몫 ≥ 0.30, 몫은 결투 행 전체 기준 = 공개 146 / 471 꼴)을 씁니다. **주 입력 = (iii)**. 이유: A에는 GSQ-27B가 있고, H37이 q38r 칸을 올리는 중이라 (iii)이 A에 가장 가깝습니다(추정).
- 위험(추정): B · Bq는 log-prob 합이라 gap 눈금이 q38r4 단독보다 큽니다. 같은 1.75 · 0.40이면 결투 행이 줄어듭니다. 고정 규칙 그대로 잽니다(눈금 맞춤 없음).
