# 실험 14-H20 설계: LoRA v9 Stage 2에 S5 3자 짝·ystsuji 정제 행을 라벨 균형으로 더하기 (이 PC RTX 3060)

작성: S2 "실험 설계 v14-H20 (WSL)" (task task_cc47a763d8e5, 상위 W팀장 = 이 PC Orca 코디네이터, 그 위 S1 ctx_e33261833b1a), 2026-12-03. 출처: 자체 + S5 v14 + H11 S2 제안(새 데이터).
**실행 전에 쓴 문서입니다. 3장(외부 행 E·가중·사전 보정), 4장(학습 설정), 6장(P0), 8장(판정)의 숫자는 결과를 본 뒤 바꾸지 않습니다.**
틀은 v14-H12(`analysis_v14/H12_lora_s1b_clean/design.md`, 같은 LoRA 자리·같은 데이터의 Stage 1b판)와 v14-H35(`analysis_v14/H35_wavg/design.md`, 이 PC fold 0 P0 + 교체 블렌드 + 서버 판정)를 따릅니다.

## 1. 가설과 바꾸는 요소

- 가설: 블렌드 몫이 가장 큰 LoRA(0.6)의 **Stage 2**(v9 Stage 1 가중치에서 train으로 맞추는 마지막 단계)에, S5 v14 같은 프롬프트 3자 짝(claude-fable-5 · glm-5.3 · glm-5.3-flash)과 ystsuji 정제 행을 라벨 균형으로 **소량(train 행의 약 0.49배), 손실 가중 0.5**로 섞으면, Stage 1을 다시 학습하지 않고(GPU 싸게) 어려운 쌍 신호가 주 분기에 들어가 게이트 + Sinkhorn(SK) OOF와 G2 test 경로가 오릅니다.
- 바꾸는 요소는 **LoRA Stage 2 학습 행에 외부 행 E를 더하는 것 하나**입니다(E가 바꾸는 라벨 사전 확률을 되돌리는 고정 로짓 보정은 이 요소의 일부, 3.3절). v9 Stage 1 가중치, Stage 2 설정(2 epoch, lr 5e-5, 마이크로 배치 4 × 누적 2, warmup 5% + cosine, label smoothing 0.05, fold `analysis_v4/oof_v4.npz`), n-gram v8, DeBERTa H4, 분기별 온도, 블렌드 0.6 / 0.2 / 0.2, 회사 게이트, Sinkhorn(ρ 0.35), G2 γ(n_c)는 v11 그대로입니다.
- H12와 다른 점: H12는 Stage 1b(v9 Stage 1 뒤 풀 63,000행 이어 학습, GPU 6h)였고 LoRA 단독 −0.0081, 블렌드 +0.0052, SK +0.0022(보류)였습니다. H20은 **train과 함께 보는 마지막 단계에만**, 7라벨 1,050행만 넣습니다(fold당 학습 +49% 스텝, GPU 약 +5분). v11-H9·H11(n-gram·DeBERTa에 짝 데이터)과 달리 주 분기(0.6)입니다.

### 1.1 근거
- S5 최종(`docs/12_aug_pairs_v14.md`, 이진 TF-IDF+LR train 전이 쌍 AUC): fable-5 · glm-5.3 풀 0.6092 → **3자 짝만 0.6420(+0.0328)**, fable-5 · glm-5.3-flash 정제 풀 + cc fable + maniceet flash **0.6492**. 짝만 쓰면 fable · flash는 0.5713으로 낮아 **짝 + 짝 없는 ystsuji 행**을 함께 넣습니다.
- v11 SK recall: fable-5 0.376, glm-5.3 0.227, glm-5.3-flash 0.473. SK 상호 오답 glm-5.3 · flash 70, fable · glm-5.3 59, fable · flash 54(H12 설계 1.3절).
- H12 P0(같은 데이터, 이진 분류기): T 8쌍 Δ 쌍 AUC +0.0190, fable · flash +0.0402. 그러나 LoRA 단독은 −0.0081이었습니다(Stage 1b가 LoRA 답을 시드 잡음의 두 배 넘게 바꿈, 1순위 불일치 0.160 vs 0.071).

### 1.2 위험 (미리 적어 둠)
- **Stage 2 흐림**: Stage 2는 train 분포에 맞추는 단계라 외부 행이 그 효과를 흐릴 수 있습니다(풀 행 바꾸기 실패 이력 H3·H7·H11·H27). 그래서 외부 행 양을 train의 절반 아래로, 손실 가중을 0.5로 고정합니다.
- **사전 확률 이동**: E는 7라벨에만 있어(Claude 5개 + GLM 2개) 그 라벨의 유효 학습 몫이 1.6배가 됩니다. 회사 단위로는 Claude·GLM 쪽으로 기웁니다. 그래서 3.3절의 고정 로짓 보정을 판정 군에 넣고, 보정 없는 판(H20raw)은 보고만 합니다.
- **생성 경로 지름길**: ystsuji Claude Code 행(시스템 프롬프트 "You are Claude.", F2 drift AUC 0.69)이 fable에만 있으면 "Claude Code 문체 → fable" 지름길을 배울 수 있습니다(추정). 그래서 Claude 형제 4라벨도 같은 경로(cc) 행을 같은 수만큼 넣어 경로 신호를 Claude 전체에 고르게 퍼뜨립니다(3.1절).
- **블렌드·G2에서 사라짐**(H30·H35·H22·H25 교훈): 단독 지표가 올라도 블렌드·게이트·SK 뒤 이득이 사라질 수 있습니다. P0를 교체 블렌드 SK·고침/망침·G2 경로 fold 0 근사로 정합니다(6장).
- **이미 본 행**: 3자 짝 중 pool30 출처 행은 v9 Stage 1 풀(11/18 판)에 이미 있었습니다(E 중 205행, 3.2절). Stage 2에서는 같은 프롬프트 3행이 train과 함께 들어간다는 점이 새롭습니다.
- 기대 크기(추정, 판정과 무관): SK −0.004 ~ +0.006.

## 2. 실행 환경 (실험 전 고정, S2 확인)

| 항목 | 값 |
|---|---|
| 백본 | HF `Qwen/Qwen3-4B-Base`, revision `906bfd4b4dc7f14ee4320094d8b41684abff8539`, `/home/linux/jw/models/Qwen3-4B-Base/`(H13 때 받음, 7.6GB, Apache 2.0). **Base**(Instruct 아님). v9 Stage 1 CFG `base_preference` 첫째가 `4b-base`, Colab은 HF `Qwen/Qwen3-4B-Base`를 받음 |
| **백본 일치 확인 (S2, GPU)** | v9 Stage 1 가중치(160개 키, 남는 키 0)를 이 백본에 얹은 **Stage-1만 fold 0 BA 0.5611 = v9 로그 0.5611**(fp16, `logs/s2_feas_fp16.log`). 받을 필요 없음 |
| 몸통·LoRA | v9 그대로: 앞 18층, 마지막 norm Identity, 깊이 `[2, 4, 6, 9, 12, 15, 18]` LayerNorm + 평균 풀링(echo 둘째 사본), dropout 0.1, 머리 Linear(17,920 → 18), LoRA r 16 / α 32 / dropout 0.05, q·k·v·o 72개, 학습 파라미터 **6,256,658**개 |
| **정밀도** | **fp16 가중치 + fp16 autocast + GradScaler** (v9 Colab T4와 같음). 3060은 bf16도 되지만 v9 재현(C0)이 목적이라 v9 정밀도를 씁니다. 4-bit(QLoRA)는 쓰지 않습니다: fp16 몸통 4.13GiB로 12GB에 들어가고, 양자화는 v9 수치를 바꿉니다 |
| **배치** | **마이크로 배치 4 × 누적 2 = 실효 8, gradient checkpointing 켬** (`use_reentrant=False`). v9 `make_batches`(seed = 시드 + epoch, 200행 묶음 길이 정렬)와 누적 규칙·손실 식(`(per_row · w).mean()` / 누적) 그대로 |
| 탐침 (S2, `logs/s2_feas_fp16.log`) | 4 × 2 끔: OOM(10.5GiB 상한) / 2 × 4 끔: 8.64GiB, 1.203초/스텝 / 1 × 8 끔: 6.26GiB, 1.625초 / **4 × 2 켬: 5.19GiB, 1.149초/스텝** → 4 × 2 켬. v9와 마이크로 배치 구성이 같고 가장 빠릅니다 |
| 추론 | 배치 16, 길이순, 16.3행/초 (fold 0 540행 약 33초) |
| 입력 길이 | train 2,699행 echo 뒤 평균 294.6, 99% 633, 최대 763토큰, 사본당 384 잘림 0.0% |
| 메모리 상한 | `torch.cuda.set_per_process_memory_fraction` 10.5GiB (H13과 같음) |
| fold | `analysis_v4/oof_v4.npz` `fold` (Kaggle 분할; 이 PC sklearn 1.9.1 StratifiedGroupKFold는 다름). ids·y = `analysis_v10/oof_v10.npz` assert |
| 파이썬 | `/home/linux/jw/venv-ntl/bin/python` (torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1). **새 설치 없음**(peft·accelerate·bitsandbytes 안 씀, LoRA는 v9 자체 구현) |
| 코드 틀 | `analysis_v14/H13_fg3_expert/train_h13.py`(v9 셀을 이 PC로 옮긴 것: `LoRALinear`, `StyleClassifier`, `build_classifier`, `tokenize_all`, `collate`, `predict_logits`)에서 머리 18칸·v9 Stage 1 가중치 읽기·v9 `train_stage`(4 × 2 누적)로 바꿈 |

## 3. 외부 행 E (S2가 만들어 고정)

### 3.1 구성 규칙
- 파일 `out/v14/H20/data/ext_rows.parquet`, **1,050행, md5 `1aab056f554d725c6e62b85536cd39fc`**. 코드 `analysis_v14/H20_lora_s2_aug/build_ext.py`(rng seed 20020), 로그 `logs/build_ext.log`. S3는 이 파일을 그대로 읽고 md5를 확인합니다.
- **7라벨 × 150행** (= train 라벨당 지문 수 150, 라벨 균형 상한). fold 0 Stage 2 학습 행 2,159의 **0.486배**(스펙 "train 행의 0.5배" 이하).

| 라벨 | 3자 짝 (같은 프롬프트) | 짝 없는 ystsuji 정제 행 | 합 |
|---|---|---|---|
| claude-fable-5 | 75 (`matched_v14/triples_fable_glm53_flash_v14.parquet`) | 75 (ystsuji Claude Code F2 `filtered_v14/ystsuji_claude_code_f2_filtered.parquet`) | 150 |
| glm-5.3 | 75 (같은 75개 프롬프트) | 75 (ystsuji maniceet F2 `filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet`) | 150 |
| glm-5.3-flash | 75 (같은 75개 프롬프트) | 75 (maniceet F2) | 150 |
| claude-opus-4-6 · opus-4-8 · opus-5 · sonnet-5 | — | 150씩 (Claude Code F2) | 600 |
| **합** | **225** | **825** | **1,050** |

- 3자 짝 75개: 세 행 모두 누수 점검을 통과한 프롬프트 4,816개에서 무작위. 짝 없는 행: 3자 짝 파일 전체와 정규화 텍스트가 겹치지 않고, 고른 75개 프롬프트와 `prompt_canon`이 다른 행에서 무작위.
- **Claude 형제 4라벨을 넣는 이유** (1.2절): Claude Code 경로 행이 fable(약 96행)에만 있으면 경로 지름길이 생깁니다. 형제 4라벨에 같은 경로 150행씩을 넣어 그 신호를 Claude 5라벨에 고르게 둡니다. 형제 쌍(opus-4-8 · sonnet 등)은 이미 쉬운 쌍(쌍 AUC 0.94)이라 이득 목표가 아닙니다.
- 쓰지 않는 것: S5 제외 권장 출처(colajia, ystsuji Codex GPT·nlm_v5, adisak, markbarney, NIM 단독). 세 라벨 밖 쌍(gemini·kimi)은 이 가설 밖입니다.

### 3.2 누수 점검 (S2 결과, `logs/build_ext.log`)
- 정규화(`analysis_corpus/common.py` `norm`) 기준 train 2,699행과 같은 행: **0** (모든 후보).
- train 프롬프트 중심 TF-IDF 유사도(S5 `audit_v14_ystsuji.py`와 같은 벡터라이저 설정, train + 후보 33k행으로 맞춤) ≥ 0.1840, 또는 train 지문 최대 코사인 ≥ 0.30인 행은 후보에서 뺐습니다(cc 51, maniceet 12, 3자 짝 22행). **E의 최댓값: 프롬프트 유사 0.183969 (< 0.1840), 지문 코사인 0.1802 (< 0.30)**. train에는 프롬프트 본문이 없어(id, prompt_id, text, model) 프롬프트 겹침은 이 중심 유사도로 봅니다.
- fold별(가장 가까운 train 프롬프트의 fold): fold 0 240행(최대 0.183969), 1 216(0.182072), 2 246(0.167451), 3 162(0.176286), 4 186(0.18095). 모두 문턱 아래라 fold k 검증 지문의 프롬프트가 E로 새어 들어가지 않습니다.
- E 안 정규화 중복 0. 11/18 풀(v9 Stage 1 풀의 원본)과 같은 행: fable 55, glm-5.3 75, flash 75(모두 3자 짝의 pool30 출처 행), 형제 0, 짝 없는 ystsuji 0. 출처: Claude Code 695, maniceet 150, pool30 공개 데이터셋 13개 205.
- 단어 수 평균(라벨별)은 train 같은 라벨과 비슷합니다(E fable 111.7 / train 112.5, glm-5.3 125.0 / 110.3, flash 117.6 / 119.2).

### 3.3 넣는 방식 (고정)
- fold k 모델의 Stage 2 학습 행 = train(fold ≠ k) ∪ **E 전체**(모든 fold에 같은 1,050행, 2 epoch 모두). train 행 가중 1.0, **E 행 손실 가중 0.5**. v9 `train_stage`의 `weights` 경로(`(per_row · w).mean()`, 가중 합으로 다시 나누지 않음, v9 주석 그대로).
- 행 순서: `texts = train 행(원래 순서) + E 행(파일 순서)`, v9 `make_batches(seed = s + epoch)`가 섞습니다. 스텝 수 = 2 × ⌈⌈N / 4⌉ / 2⌉: fold 0~2·4 **804**(N 3,209), fold 3 804(N 3,210), full 938. C0는 540(fold), 676(full).
- **사전 보정 (판정 군 H20에 넣음)**: E가 바꾼 학습 라벨 몫을 되돌리는 고정 로짓 이동. fold k 모델 로짓에서 라벨 l마다 **b_l(k) = log((n_l(k) + 0.5 · 150) / n_l(k))** 를 뺍니다. n_l(k) = fold ≠ k train에서 라벨 l 지문 수(E 밖 11라벨은 b = 0). 값: fold 0~2·4는 fable 0.4887, 나머지 6라벨 0.4855; fold 3은 7라벨 모두 0.4855; full은 fable 0.4077, 나머지 0.4055. 학습이 끝난 로짓에 더하는 상수라 학습 비용이 없고, test 로짓에도 같은 식(full 값)을 씁니다.
- **H20raw** = 같은 학습의 보정 없는 로짓. 보고만 하고 판정에 쓰지 않습니다.

## 4. 학습 설정 (GPU)

### 4.1 군

| 군 | Stage 2 학습 행 | 로짓 | 역할 |
|---|---|---|---|
| **V11** | v9 (`analysis_v10/oof_v10.npz` `lora_logits` = 커널 `out/v13/H1/kernel_out/ntl_lora_v9_oof.npz`, 최대 차이 0) | 그대로 | 기준. fold 0 LoRA 단독 BA **0.5870** |
| **C0_s** | train(fold ≠ k) | 그대로 | 같은 조건 대조 (이 PC fp16 재학습) |
| **H20_s** | train(fold ≠ k) + E (가중 0.5) | − b(k) | **판정 군** |
| H20raw_s | (H20_s와 같은 학습) | 그대로 | 보고만 |

- 시드 s: 학습 직전 `model.load_state_dict(v9 Stage 1 state)`, `torch.manual_seed(s)`, `torch.cuda.manual_seed_all(s)`, `np.random.seed(s)`, `random.seed(s)`. 배치 순서 = v9 `make_batches(seed = s + epoch)`. 그래서 **C0_42의 fold 0 배치 순서는 v9 Stage 2 fold 0과 같습니다**(v9은 seed 42 + epoch). C0_s와 H20_s는 같은 시드를 쓰지만 행 집합이 달라 배치 구성은 다릅니다.
- P0 시드: **42, 1042 (판정)**, 2042 (보고만: C0·H20 시드 잡음).

### 4.2 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)

| # | 점검 | 기대 |
|:-:|---|---|
| T1 | fold = `oof_v4.npz` `fold`, ids·y = `oof_v10.npz` | True |
| T2 | v9 Stage 1 md5 `8dc7e64718c355674cf5af37126e1fa7`, 키 160개 남는 키 0, 학습 파라미터 6,256,658, Stage-1만 fold 0 BA | 같음 / **0.5611 ± 0.003** |
| T3 | `ext_rows.parquet` md5 `1aab056f…`, 1,050행, 라벨별 150, 3자 짝 unit 75개 × 3라벨 | 같음 |
| T4 | 행 수·스텝: C0 fold 0 2,159행 540스텝, H20 fold 0 3,209행 804스텝, warmup = 스텝 // 20 (27 / 40), lr 5e-5 / 머리 2.5e-4, 배치 seed s, s + 1 | 같음 |
| T5 | E 행 가중이 0.5, train 행 1.0 (가중 벡터 합 = 2,159 + 525) | 같음 |
| T6 | 정밀도 float16, GradScaler 켬, gradient checkpointing 켬, 첫 갱신 LoRA B grad norm > 0 | 같음 |
| T7 | fp16 overflow로 건너뛴 갱신(스케일러 skip) | ≤ 3 (넘으면 기록하고 S2에 알림) |
| T8 | 사전 보정 b(0) 벡터 = 3.3절 값 (11라벨 0) | 같음 (±1e-4) |

## 5. 지표 정의 (H35 `h35_p0_eval.py` 정의를 LoRA 자리로)

- **단독 BA**: fold 0 540행 LoRA 로짓 argmax BA. 함께: 평균 엔트로피, 단독 NLL.
- **4쌍** (gemini-3.7 · 3.8, glm-5.3 · glm-5.3-flash, claude-fable-5 · glm-5.3-flash, claude-fable-5 · glm-5.3): fold 0 단독 **쌍 안 정확도**(정답이 A 또는 B인 행에서 log p(A) vs log p(B)로 맞힌 비율)와 **쌍 AUC**(같은 행에서 log p(A) − log p(B)로 줄 세운 AUC). X − C0.
- **교체 블렌드 fold 0 SK**: V11 LoRA OOF에서 **fold 0 행만** 군 X 로짓으로 바꾼 하이브리드 H_X → `h1lib.Blend`(분기별 온도 OOF NLL 최소, lora 0.6 / deb 0.2 / ng 0.2, 회사 게이트 fold 밖 LR; n-gram = `oof_v10.npz` `ng_logits`, DeBERTa = `out/v11/H4/ntl_deb_v11h4_oof.npz`) → `sinkhorn_balance`(ρ 0.35, 10회, damping 0.5, 2,699행) → argmax → fold 0 540행 BA. **Δ_s = H_{H20_s} − H_{C0_s}** (같은 시드). 두 시드 평균 Δ̄. 참고: fold 0 30프롬프트 단위 paired bootstrap 1,000회(seed 0) P(Δ > 0).
- **고침/망침**: fold 0에서 H_{C0_s} SK 오답 → H_{H20_s} SK 정답(고침), 반대(망침). 두 시드 합.
- **G2 경로 fold 0 근사** (H35 정의 그대로): `analysis_v14/H23_topic_grl/sim_h23.py` P 시나리오 7개(m18 R 1, m12·m9·m6·m3·mvar·imb R 20, `default_rng([crc32(이름), seed])`)를 2,699행 전체로 만들고, 하이브리드 G(게이트 뒤) → `center_by_cluster_gamma`(G2) → 지문 200개 이상이면 Sinkhorn → argmax, BA는 표본 안 fold 0 행만. **Δ̄_f0** = P 6개(m18, m12, m9, m6, m3, mvar) 평균 Δ의 평균, **P7_f0** = 7개 평균 Δ의 최솟값. 두 시드 평균.
- 라벨: fold 0 SK recall X − C0 (목표 3라벨, Claude 형제 4라벨, E 밖 11라벨 평균).
- 1순위 불일치율(LoRA 단독): H20 vs C0 (같은 시드), C0_42 vs C0_1042, H20_42 vs H20_1042, C0_42 vs V11.

## 6. P0 (fold 0, 이 PC GPU ≤ 4시간, W팀장 승인)

### 6.1 실행 (S3, `nohup`)
1. 시드 42 → 1042 → 2042 순서로, 시드마다 C0 → H20 fold 0 Stage 2 학습, fold 0 540행 로짓(H20은 보정 전·후 둘 다 저장).
2. 멈춤: 시작 + 3.5시간이 넘으면 끝난 군까지 저장하고 멈춥니다(42·1042가 우선). 판정 시드 두 개의 C0·H20이 없으면 판정하지 않습니다.
- 시간 추정 (S2 탐침 1.149초/스텝): 준비(몸통 읽기·토크나이즈) 약 2분, Stage-1만 fold 0 점검 0.6분, 시드마다 C0 540스텝 10.3분 + H20 804스텝 15.4분 + 예측 2 × 0.6분 ≈ **27분**. 3시드 ≈ **1.4시간** (S2 탐침 약 0.1시간 포함 한도 4시간 안).

산출물 (`out/v14/H20/`, git 제외, 서버가 rsync로 가져감):

| 파일 | 내용 |
|---|---|
| `h20_fold0_logits.npz` | `ids`, `y`, `rows`(fold 0 행 번호), `labels`, `b0`(18칸 보정 벡터), 시드마다 `C0_s`, `H20_s`(보정 뒤), `H20raw_s` [540 × 18] fp32, `S1` (Stage-1만 로짓) |
| `h20_gpu.json` | 시드·군마다 행 수, 스텝, warmup, 학습 시간, 스케일러 skip 수, GPU 최대 메모리, 첫 grad norm, 배치 순서 해시 |
| `h20_gpu.log` | 실행 로그. 끝 표시 `== H20 P0 GPU DONE ==`, 실패 `== H20 FAIL ==` |

- P0에서는 가중치를 저장하지 않습니다(로짓만). 본 단계에서 fold 0을 다시 학습하지 않으려면 로짓만 있으면 됩니다.

### 6.2 재현 점검 (P0)

| # | 점검 | 기대 | 어긋나면 |
|:-:|---|---|---|
| **R1** | C0_42 fold 0 단독 BA vs V11(v9) fold 0 **0.5870** | **±0.004** | 아래 규칙 |
| R2 | 4.2절 T1~T8 | 같음 | 멈춤, S2에 알림 |
| R3 | 로짓 NaN/inf 0 | 0 | 멈춤 |
| R4 | 평가: H_V11(fold 0을 V11 그대로)의 전체 SK 0.6446, M2 0.6420. G2 근사 H_V11 전체 행 BA = `out/v12/H3/sim_runs.csv` `ba_BASE` | ±0.0005 / ≤ 1e-9 | 서버 값으로 판단 (이 PC는 BLAS 차이로 M2 0.6431, R4 어긋남: H6·H30·H35) |
| R5 | selftest: H20 = C0로 넣으면 모든 Δ 정확히 0, 고침 = 망침 = 0. b = 0이면 H20 = H20raw | 0 | 멈춤 |

- **R1 규칙**: |BA(C0_42) − 0.5870| ≤ 0.004면 "맞음". 아니면 C0 세 시드(42·1042·2042) 단독 BA 평균이 0.5870 ± 0.010 안이면 "재학습 잡음 범위"로 적고 판정을 그대로 합니다(비교는 같은 시드 짝이라 C0 수준은 판정에 들어가지 않음. 참고: DeBERTa fold 0 단독 BA 시드 표준편차 0.0126, H35 B5). 그 범위도 밖이면 코드·정밀도 차이로 보고 판정하지 않고 멈춰 W팀장에게 알립니다. Stage-1만 BA(T2)가 맞으면 몸통·가중치 읽기는 맞은 것입니다.

### 6.3 P0 판정 (실행 전 고정. 스펙 기각 규칙 + G2 근사 가드)

모든 Δ는 같은 시드 H20_s − C0_s, "두 시드" = 42와 1042입니다.

| # | 조건 | 기준 | 거짓이면 |
|:-:|---|---|---|
| **P0-1** | 단독 BA Δ, 두 시드 평균 | **≥ −0.005** | 기각 |
| **P0-2** | 교체 블렌드 SK fold 0 Δ̄, 두 시드 평균 | **> 0** | 기각 |
| **P0-3** | 고침 vs 망침, 두 시드 합 | 고침 **>** 망침 | 기각 |
| **P0-4** | G2 경로 fold 0 근사 Δ̄_f0, 두 시드 평균 | **≥ 0** | 기각 |

- P0 = 넷 다 참. 하나라도 거짓이면 **기각**(본 단계 없음).
- P0-1 ~ P0-3은 스펙 기각 규칙("단독 BA Δ < −0.005 또는 블렌드 fold 0 Δ ≤ 0 또는 고침 ≤ 망침")입니다. P0-4는 v14 교훈(SK 이득이 G2 경로에서 사라짐 4번)으로 H35와 같게 더했습니다.
- 함께 보고(판정 안 함): 시드별 값, 시드 2042 값, 4쌍 쌍 안 정확도·쌍 AUC, H20raw의 P0-1~4 값, 목표 3라벨·형제 4라벨·E 밖 11라벨 recall Δ, 1순위 불일치율, C0_s − V11, 학습 시간.
- **판정용 P0 평가는 서버에서** 돕니다(H6·H30·H35 교훈). S3가 `run_h20_p0.sh`(기본 `.venv/bin/python`)를 커밋하고 이 PC 값(`PY=/home/linux/jw/venv-ntl/bin/python`)은 참고로 적습니다. S2가 `out/v14/H20/h20_fold0_logits.npz` 경로·md5를 W팀장에게 넘기고 서버 로그 숫자로 판정합니다. 이 PC와 서버의 P0 참/거짓이 다르면 서버 값을 씁니다.
- **P0가 참이어도 5 fold 본 단계는 바로 돌리지 않습니다.** S2가 P0 실측으로 시간 추정을 적어 W팀장에게 `ask`로 승인을 청합니다(W팀장이 S1에 받아 줌).

## 7. 본 단계 (5 fold, P0 참 + 승인 뒤에만)

- 학습(이 PC): 시드 42·1042 × fold 1~4 × {C0, H20} (fold 0은 P0 로짓 그대로). 시간 추정(S2 탐침): fold·시드마다 C0 10.3 + H20 15.4 + 예측 1.2분 ≈ 27분 × 8 ≈ **3.6시간**(+ 준비). P0 실측으로 다시 계산해 ask에 적습니다.
- 산출물: `out/v14/H20/ntl_lora_v14h20_{C0,H20,H20raw}_{42,1042}_oof.npz` (키 `oof`, `ids`, `y`, `fold`: `ntl_lora_v9_oof.npz`와 같은 형식, H20은 fold별 b(k) 보정 뒤). fold 가중치(LoRA + 머리, 각 약 25MB)는 H20_42만 `out/v14/H20/w/`에 저장합니다(채택 시 재현용).
- 평가(서버, 판정용): `h20_eval.py`(`analysis_v14/H12_lora_s1b_clean/h12_eval.py` 복사, 군 V11 / C0_s / H20_s / H20raw_s), `sim_h20.py`(`sim_h12.py` 복사, 같은 군), `run_h20.sh`. 이 PC 값은 참고.
- 지표: SK(주), M0 단독·M1 블렌드·M2 게이트 뒤, 프롬프트 150개 단위 paired bootstrap 1,000회(seed 0), fold 부호, G2 test 경로 Δ̄(P 6개 평균 Δ의 평균)·P7 최솟값, T 8쌍 표(H12 5장), 라벨별 SK recall, 고침/망침, 1순위 불일치율.
- 재현 점검(서버): R1′ V11 M0 0.6072 / M1 0.6342 / M2 0.6420 / SK 0.6446 (±0.0005), R3′ test 경로 V11 = `out/v12/H3/sim_runs.csv` BASE (≤ 1e-9), R5′ 각 군 OOF의 fold 0 = P0 로짓(최대 차이 ≤ 1e-6), R6′ selftest(모든 군 = V11 → Δ 정확히 0).

## 8. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

문턱 **+0.0044** = max(스펙 +0.004, 알려진 LoRA Stage 2 SK 시드 잡음 0.0044(v12-H4 S44)). H12와 같은 규칙입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 6.3절 | 넷 다 참 | 거짓이면 본 단계 없이 기각 |
| **C1 (주)** | Δ_SK(H20_42 − C0_42), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.0044**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C2 (주)** | Δ_SK(H20_42 − V11), P, fold — 실제로 바꿔 낼 비교 | Δ ≥ **+0.0044**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C3** | G2 test 경로 Δ̄(H20_42 − V11) | **> 0** | 채택 조건 |
| **C4** | G2 test 경로 P7 시나리오 평균 Δ(H20_42 − V11)의 최솟값 | **≥ −0.0030** | 채택 조건 |
| C5 | Δ_SK(H20_1042 − C0_1042) — 시드 반복 | **> 0** | 채택 조건 |
| C6 (부) | E 밖 11라벨 SK recall 평균 Δ(H20_42 − C0_42) | **≥ −0.005** | 채택 조건 |

결론 규칙:
- **채택(LB 확인 후보)**: P0와 C1 ~ C6 모두 참 → W팀장에게 `worker_done`으로 후보를 올립니다(v14 규칙: G2 Δ̄ > 0, P7 ≥ −0.003 = C3·C4). LB 확인 여부·문턱(H29 뒤 S1이 Δ̄ ≥ +0.008을 본 적 있음)은 S1이 정합니다.
- **기각**: P0 거짓, **또는** Δ_SK(H20_42 − C0_42) ≤ 0, **또는** C3의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 올립니다.
- 학습·평가가 끝나지 못하면 판정하지 않고 `failed`로 보고합니다. R1 규칙으로 멈추면 판정하지 않습니다.
- 꼭 보고(조건 아님): H20raw의 C1~C4 값(사전 보정 몫), C0_42 − V11(이 PC fp16 재학습 몫), T 8쌍 상호 오답·쌍 AUC, 목표 3라벨·Claude 형제 recall.

## 9. 채택되면 (S1이 정할 때만)
- H20 full 모델(train 2,699 + E 1,050, 938스텝, 이 PC 약 19분) → test 로짓 − b(full). 비공개 Kaggle 데이터셋에 LoRA 가중치 + b 벡터, v11 추론 노트북에서 LoRA 가중치 이름과 로짓 보정 한 줄만 바꿈. 커널 실행·대회 제출은 하지 않습니다(S1 결정).

## 10. 라이선스와 대회 규칙
- ystsuji `ntl-stage1-pool-union-meta`(Claude Code·maniceet 행): CC-BY-SA-4.0. 저작자 표시, 이 행을 담은 데이터셋을 공개하면 같은 라이선스. 학습 가중치 데이터셋은 비공개(H11·H12와 같음). maniceet 원 출처 행 라이선스 "MIT (nlm-matched-clean)".
- 3자 짝 pool30 출처: Open Pool 11/30 판 공개 Kaggle 데이터셋들(규칙 6.a, 호스트 답변 #752084). cc fable은 위 ystsuji.
- 외부 API 없음, train 지문을 외부로 보내지 않음, 로그·문서에 지문 원문을 옮기지 않음(규칙 4.a.2). 재현성(규칙 5.b): `ext_rows.parquet`에 `src_dataset`, `src_id`, `prompt_canon`, 누수 값을 담았습니다.

## 11. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H20_lora_s2_aug/design.md`, S3 스펙 `spec_S3.md`, `s2_feas.py`, `build_ext.py`, `logs/s2_feas_fp16.log`, `logs/build_ext.log` |
| 학습(S3) | `h20_gpu.py`(모드 `p0` / `main`), `run_h20_gpu.sh`, `selftest_cpu.py`(작은 무작위 Qwen3, CPU) |
| 평가(S3) | `h20_p0_eval.py`(`h35_p0_eval.py` 틀, LoRA 자리), `run_h20_p0.sh`(서버용, `PY`), 본 단계 `h20_eval.py`, `sim_h20.py`, `run_h20.sh` |
| 결과 | `result.md`(S3, 숫자는 로그 그대로, 판정은 S2), `logs/` |
| 산출물(git 제외) | `out/v14/H20/` (`data/ext_rows.parquet`, `h20_fold0_logits.npz`, `h20_gpu.json`, 본 단계 OOF) |
| 판정 | `EXPERIMENTS.md` "실험 14-H20" (S2) |

- GPU: S2 탐침 약 0.1시간(끝남) + P0 약 1.4시간(추정, 한도 4시간). 본 단계 약 3.6시간(P0 참 뒤 W팀장 ask).
- 디스크: P0는 로짓만(수 MB). 본 단계 가중치 약 0.1GB. 설계 때 남은 공간 798GB. 판정 뒤 S3가 삭제 후보와 크기를 result.md에 적습니다(직접 지우지 않음).
