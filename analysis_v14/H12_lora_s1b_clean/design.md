# 실험 14-H12 설계: LoRA(Qwen3-4B v9) Stage 1b를 S5 v14 정제 풀 + 추가 행으로

작성: S2 "실험 설계 v14-H12" (dispatch ctx_3cad1c35641e), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체 + S5 v14 1·2·3차 (새 데이터).
**실행 전에 쓴 문서입니다. 2장의 정제·추가 규칙, 3장의 표본 규칙, 4장의 학습 설정, 5장의 P0, 7장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: 블렌드 몫이 가장 큰 분기는 LoRA(0.6)입니다. v9 LoRA Stage 1이 본 풀(11/18 판 230,950행)을 **S5 v14 정제 규칙으로 거르고 S5가 고른 새 행(colajia 없음)을 더한 풀**로 바꾸면, 어려운 쌍(gemini-3.7·3.8, glm-5.3·flash, fable-5·GLM 두 쌍, gpt-5.5·kimi-k3, Claude 형제) 전이가 가장 큰 분기로 들어가 게이트 + Sinkhorn(SK) OOF와 G2 test 경로가 오릅니다.
- 바꾸는 요소는 **LoRA Stage 1 단계에서 보는 데이터(정제 규칙 + 추가 행) 하나**입니다. Stage 2(2 epoch, lr 5e-5, fold `analysis_v4/oof_v4.npz`), n-gram v8, DeBERTa H4, 분기별 온도, 블렌드 0.6 / 0.2 / 0.2, 회사 게이트, G2 γ(n_c), Sinkhorn은 v11 그대로입니다.

### 1.1 넣는 방식: Stage 1 다시 학습 대신 Stage 1b 이어 학습 (비용 때문, S1 확인 사항)

- v9 Stage 1은 풀 전체 1 epoch에 **T4 13.3시간**이 걸렸습니다(28,869스텝, 스텝당 1.56 ~ 1.77초, 실험 9). 정제 + 추가 풀(241,021행)로 처음부터 다시 하면 약 13.8시간이고, 같은 조건 대조 C0(v9 풀 그대로 재학습)도 13.3시간이라 **둘이 약 31시간, Colab VM 5개**입니다(선택지 A, 8장).
- 그래서 기본안(선택지 B)은 **v9 Stage 1 가중치에서 이어 학습(Stage 1b)** 입니다. v11-H4(DeBERTa Stage 1b, +0.021)와 v12-H9가 쓴 방식이고, 판정에 필요한 GPU는 **약 12.6시간, VM 2개**입니다.
  - H12: v9 Stage 1 → Stage 1b(정제 풀 replay + 추가 행, 3장) → Stage 2.
  - C0: v9 Stage 1 → Stage 1b(**v9 풀 행만**, 같은 라벨별 행 수·스텝·설정) → Stage 2.
  - 그래서 H12 − C0 = "Stage 1b에서 어떤 행을 보느냐"의 몫이고, C0 − V11 = 이어 학습 자체의 몫입니다.
- 이어 학습의 한계(미리 적음): v9 Stage 1은 정제로 빠질 행(kimi reasoning ≠ high 등)을 이미 봤습니다. Stage 1b에서는 그 행을 다시 보지 않을 뿐이라 **"빼기" 몫은 약하게만 들어갑니다**(추정). 이 실험은 주로 "더하기" 몫을 잽니다.
- 또 H12의 추가 행은 처음 보는 행이고 C0의 행은 모두 v9가 본 행입니다. "처음 보는 행이라서" 생기는 몫과 "좋은 행이라서" 생기는 몫은 나누지 못합니다(추정 위험). P0(5장)는 학습과 무관한 이진 분류기로 재므로 이 차이가 없습니다.

### 1.2 근거 (S5 v14, 이진 TF-IDF+LR train 전이 쌍 AUC / 같은 프롬프트 짝 정확도)

| 쌍 | 기준 | S5 정제·추가 뒤 | 정제·추가 | 출처 |
|---|---|---|---|---|
| gpt-5.5 · kimi-k3 | 풀30 0.8490 / 0.8733 | **0.8730** / 0.9067 | kimi high만 + markbarney F2 + adisak high F3 | 1차 `v14_public_audit.json` (v14-H3 2장) |
| glm-5.3 · glm-5.3-flash | 0.6001 / 0.5667 | **0.6087** / 0.6467 | 저충실도 2소스·누수 제거 + glm-5.3 low 제거 + NIM F6 | 2차 `v14_matched_pairs_eval.json`, `v14_nim_eval.json` |
| gemini-3.7 · 3.8 | 0.6262 / 0.6133 | **0.6488** / 0.6867 | 저충실도 소스 제거 + markbarney 3.7 F2 (colajia 없음) | 2차 같은 파일 |
| fable-5 · glm-5.3 | clean 0.5918 / 0.6309 | **0.6138** / 0.6577 | + cc fable F2 + nlm glm-5.3 F2 | 3차 `v14_ystsuji_audit.json` |
| fable-5 · glm-5.3-flash | clean 0.6197 / 0.6644 | **0.6472** / 0.6779 | + cc fable F2 + nlm flash F2 | 3차 같은 파일 |
| opus-4-6 · 4-8 | 0.9391 / 0.9667 | 0.9471 / 0.9733 | + cc F2 | 3차 같은 파일 |

- v12-H9(DeBERTa Stage 1b, 정제 풀 + 새 데이터)는 SK −0.0056으로 기각됐고, gemini-3.7 단독 recall이 −0.060이었습니다. S5는 원인을 colajia v1·v2(drift 0.94)로 봤습니다(추정). 이번에는 colajia가 없습니다(11/18 판 colajia 행 0, 외부 colajia 파일 안 씀).
- LoRA 재학습 잡음(v12-H4, `analysis_v12/H4_lora_seed_avg/logs/h4_eval.log`): Stage 2 시드만 바꿔도 **SK가 −0.0015(s43), −0.0044(s44)** 움직입니다(게이트 뒤는 범위 0.0004). 그래서 같은 조건 대조 C0와 Stage 2 시드 반복 H12r을 둡니다(4장).

### 1.3 v11에서 목표 라벨 (게이트 + SK OOF, v14-H11 설계 1장 표)

fable-5 recall 0.376, glm-5.3 0.227, glm-5.3-flash 0.473 / SK 상호 오답: glm-5.3 · flash 70, fable · glm-5.3 59, fable · flash 54, opus-4-8 · sonnet-5 25, fable · opus-4-8 21. 게이트 뒤(v12 쌍 표): gemini-3.7 · 3.8 86, gpt-5.5 · kimi-k3 37.

### 1.4 위험 (미리 적어 둠)

- Claude Code 행(ystsuji)은 시스템 프롬프트("You are Claude.")와 길이 지시가 원래 생성과 다릅니다(fable F2 drift AUC 0.6925, opus-4-8 fid_svc 0.568). Stage 1b에서 생성 경로 신호를 배울 수 있습니다(추정). 그래서 추가 행을 라벨당 Stage 1b 행의 **절반으로 제한**합니다(3장).
- LoRA는 Stage 2에서 train으로 다시 맞춥니다. Stage 1b 몫이 Stage 2 뒤에 작게 남을 수 있습니다(v9: Stage 1만으로 fold 0 0.5611, Stage 2 뒤 0.5852).
- 기대 크기(추정, 판정과 무관): SK −0.004 ~ +0.006.

## 2. 정제 규칙과 추가 행 (S5 규칙만)

### 2.1 풀 정제 (11/18 판, v9 Stage 1과 같은 판)

- 시작: `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`), 노트북 필터(라벨 18개, train 정규화 텍스트 같은 행 제외) + v9 `lora_drop_train_prompt_ids`(86행 제외) = **v9 Stage 1 풀 230,950행**(설계 전 직접 셈, 실험 9와 같음).
- 규칙 (출처 `analysis_v14/AUG_pairs/build_matched_pairs_v14.py`):
  - Q1 저충실도 출처 제거: `LOW_FID_BY_MODEL` 그대로 — gemini-3.7 {prvsiyan}, gemini-3.8 {adurey, bingli283, kilupy/ntl-18}, glm-5.3·glm-5.3-flash {kilupy/ntl-18, hansamaqht}, claude-fable-5 {bingli283}, gpt-5.5 {kilupy/ntl-18}, kimi-k3 {kilupy/ntl-18}.
  - Q2 kimi-k3: `gen_reasoning == "high"`만 남김(S5 1차).
  - Q3 glm-5.3: `gen_reasoning == "low"` 제거(S5 2차).
  - 하지 않는 것: 풀 행의 누수 표시(`max_sim_train_prompt` 등)로 더 거르지 않습니다(v12-H9와 같게. 거르면 OOF가 v9보다 낮게 나와 비교가 기울 수 있음). `kilupy/ntl-18`은 S5 dict에 있는 라벨에서만 뺍니다(나머지 7개 라벨은 v9 그대로 두어 손대지 않은 라벨로 씀). `kilupy/ntl-claude-family-passages`는 유지(S5 2차: 빼면 fable 쌍이 내려감).

### 2.2 추가 행

| # | 파일 | 라벨 (행) | 필터 |
|:-:|---|---|---|
| A1 | `data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet` | fable-5 2,785 (F6_prop70 1,949) · opus-4-6 2,778 · opus-4-8 2,812 · opus-5 2,850 · sonnet-5 2,780 | F2(파일 그대로). fable-5만 F2 / F6_prop70을 5장 P0-sel로 고름 |
| A2 | `data/aug_pairs/filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet` | glm-5.3 1,694 · glm-5.3-flash 2,680 | F2 |
| A3 | `data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v14_clean.parquet` | glm-5.3-flash 576 | `pass_f6_prop70` |
| A4 | `data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet` | kimi-k3 1,587 | `reasoning_effort == "high"` & `pass_f3_typo` |
| A5 | `data/aug_pairs/filtered_v12/markbarney_4labels_f2_filtered.parquet` | kimi-k3 905 · gemini-3.7-flash 785 | F2 (그 두 라벨만) |

- 쓰지 않는 것(S5 제외 권장): colajia v1·v2, ystsuji Codex GPT 전부, ystsuji nlm_v5 중 gemini-3.7·3.8·kimi·prvsiyan·ayhampar, adisak low, markbarney glm-5.3(low)·glm-5.3-flash(temp 0.3)·qwen, NIM F6 밖 247행.
- **점검(S3, 표본 전)**: 정규화 텍스트(`analysis_corpus/common.py` `norm`) 기준 (1) 추가 행 안 중복, (2) train 2,699행과 중복, (3) v9 풀 230,950행과 중복, (4) `sim_train_prompt` ≥ 0.1840 또는 `max_cos_train` ≥ 0.30, (5) 빈 텍스트, (6) 라벨 밖. 걸리면 빼고 수를 적습니다. **뺀 행이 어느 라벨이든 1%를 넘으면 멈추고 S2에 ask**합니다(S5 필터상 0행 기대).
- 저장: `out/v14/H12/add_rows.parquet`(열 `text`, `model`, `origin`(cc / maniceet / nim / adisak / markbarney), `src_id`, `prompt_canon`(있으면), `pass_f6_prop70`, text sha1).

### 2.3 행 수 변화표 (설계 전 직접 셈, 라벨별)

"풀 전체" 열은 선택지 A(처음부터 다시 학습)의 Stage 1 풀입니다. 선택지 B의 Stage 1b 표본은 3.2절 표입니다.

| 라벨 | v9 풀 | Q1 저충실도 | Q2 kimi ≠ high | Q3 glm low | 정제 뒤 | 추가 (2.2) | 풀 전체 (A) |
|---|--:|--:|--:|--:|--:|--:|--:|
| gemini-3.8-flash | 23,537 | −767 | | | 22,770 | 0 | 22,770 |
| gpt-5.6-luna | 18,874 | | | | 18,874 | 0 | 18,874 |
| gemini-3.6-flash | 18,447 | | | | 18,447 | 0 | 18,447 |
| gpt-5.6-terra | 15,697 | | | | 15,697 | 0 | 15,697 |
| gpt-5.6-sol | 14,720 | | | | 14,720 | 0 | 14,720 |
| gpt-5.5 | 14,315 | −299 | | | 14,016 | 0 | 14,016 |
| claude-sonnet-5 | 13,218 | | | | 13,218 | +2,780 | 15,998 |
| claude-fable-5 | 12,764 | −39 | | | 12,725 | +2,785 (F6 +1,949) | 15,510 (14,674) |
| glm-5.3-flash | 12,745 | −511 | | | 12,234 | +3,256 | 15,490 |
| glm-5.3 | 12,450 | −503 | | −1,933 | 10,014 | +1,694 | 11,708 |
| claude-opus-4-8 | 12,158 | | | | 12,158 | +2,812 | 14,970 |
| gpt-6-astra | 11,841 | | | | 11,841 | 0 | 11,841 |
| claude-opus-4-6 | 11,168 | | | | 11,168 | +2,778 | 13,946 |
| kimi-k3 | 10,516 | −295 | −7,548 | | 2,673 | +2,492 | 5,165 |
| gemini-3.1-pro-preview | 10,513 | | | | 10,513 | 0 | 10,513 |
| claude-opus-5 | 9,880 | | | | 9,880 | +2,850 | 12,730 |
| qwen3.8-max | 4,566 | | | | 4,566 | 0 | 4,566 |
| gemini-3.7-flash | 3,541 | −266 | | | 3,275 | +785 | 4,060 |
| **합계** | **230,950** | −2,680 | −7,548 | −1,933 | **218,789** | **+22,232** | **241,021** (fable F2) |

- 손대지 않은 라벨 **7개**: gpt-5.6-luna, gemini-3.6-flash, gpt-5.6-terra, gpt-5.6-sol, gpt-6-astra, gemini-3.1-pro-preview, qwen3.8-max. 바뀐 라벨 11개 중 gemini-3.8·gpt-5.5는 빼기만 합니다.
- S3는 같은 셈을 다시 해 이 표와 한 행이라도 다르면 멈추고 S2에 알립니다(R-D1).

## 3. Stage 1b 표본 (선택지 B, 실험 전 고정)

### 3.1 규칙

- 라벨마다 **n = 3,500행**, 18개 라벨 63,000행. 라벨 균형은 행 수로 맞추고 손실 가중치는 없음(`weights=None`). gemini-3.7(정제 뒤 3,275 + 785)과 qwen(4,566)도 3,500을 채웁니다.
- 라벨 l의 v9 풀 행에 고정 순열 π_l = `np.random.default_rng(7000 + 100·s + k_l).permutation(그 라벨 v9 풀 행, 풀 순서)`을 만듭니다. k_l = `LABELS`(train 라벨 정렬) 안 위치, s = 표본 시드(학습은 s = 0, P0는 s = 0, 1).
- **C0_s**: π_l 앞 3,500행.
- **H12_s**: 추가 행 u_l = min(a_l, 1,750)행(= n의 절반이 상한) + replay 3,500 − u_l행.
  - 추가 행 고르기: a_l > 1,750이면 `default_rng(8000 + 100·s + k_l).permutation(그 라벨 추가 행, add_rows 순서)` 앞 u_l행. glm-5.3-flash는 A2 + A3 합집합(3,256)에서, kimi는 A4 + A5 합집합(2,492)에서 고릅니다. fable은 P0-sel로 고른 판(F2 2,785 또는 F6 1,949)에서 고릅니다.
  - replay: π_l 순서대로 **2.1 정제를 통과한 행**만 앞에서 3,500 − u_l행. 그래서 C0와 replay 행이 최대한 겹칩니다(공통 난수).
  - 손대지 않은 7개 라벨은 H12_s = C0_s(같은 행).
- 행 순서: 라벨 순서(`LABELS`), 라벨 안에서는 추가 행 → replay(위 순서). 학습 배치 순서는 노트북 `make_batches`가 섞습니다.
- 저장: `out/v14/H12/stage1b/{H12,C0}_s{0,1}.parquet`(열 `text`, `model`, `row_src`(pool / 추가 origin), `pool_idx` 또는 `src_id`) + `manifest.json`(md5, 라벨별 u_l·replay 수, 3.2 표 비교 결과).

### 3.2 Stage 1b 표본 구성 (s = 0, fable F2 가정, 설계 전 계산)

| 라벨 | C0 | H12 추가 u_l / 추가 후보 a_l | H12 replay (정제 풀에서) |
|---|--:|--:|--:|
| claude-fable-5 | 3,500 | 1,750 / 2,785 (F6이면 1,750 / 1,949) | 1,750 |
| claude-opus-4-6 | 3,500 | 1,750 / 2,778 | 1,750 |
| claude-opus-4-8 | 3,500 | 1,750 / 2,812 | 1,750 |
| claude-opus-5 | 3,500 | 1,750 / 2,850 | 1,750 |
| claude-sonnet-5 | 3,500 | 1,750 / 2,780 | 1,750 |
| glm-5.3 | 3,500 | 1,694 / 1,694 | 1,806 |
| glm-5.3-flash | 3,500 | 1,750 / 3,256 | 1,750 |
| kimi-k3 | 3,500 | 1,750 / 2,492 | 1,750 (high 2,673 중) |
| gemini-3.7-flash | 3,500 | 785 / 785 | 2,715 |
| gemini-3.8-flash | 3,500 | 0 | 3,500 |
| gpt-5.5 | 3,500 | 0 | 3,500 |
| 손대지 않은 7개 | 3,500씩 | 0 | C0와 같은 행 |
| **합계** | **63,000** | **14,729** (23.4%) | 48,271 |

- 추가 행 비율은 선택지 A(풀 전체)보다 큽니다(예: fable A 18% → B 50%). 이어 학습이라 새 행을 충분히 보여 주되, 절반은 원래 분포를 다시 보게 하려는 선택입니다.

## 4. 학습 설정 (GPU)

### 4.1 군

| 군 | LoRA | OOF | 역할 |
|---|---|---|---|
| **V11** | v9 (`analysis_v10/oof_v10.npz` `lora_logits`, 커널 재계산본) | 있음 (읽기만) | 기준 |
| **C0** | v9 Stage 1 → Stage 1b(C0_0) → Stage 2 seed 42 | 새로 `out/v14/H12/C0/` | 같은 조건 대조 |
| **H12** | v9 Stage 1 → Stage 1b(H12_0) → Stage 2 seed 42 (+ full 모델) | 새로 `out/v14/H12/H12/` | **판정군** |
| **H12r** | H12 Stage 1b 가중치 → Stage 2 seed 43 (fold 5개만) | 새로 `out/v14/H12/H12r/` | Stage 2 시드 반복 |
| (참고) S43, S44 | v12-H4 `out/v12/H4/s43/`, `s44/` OOF | 있음 (읽기만) | 알려진 Stage 2 잡음 |

### 4.2 노트북

- `name_that_llm_v14_H12.ipynb`(저장소 루트) = **`name_that_llm_v12_H4.ipynb`**(v9 노트북 + `lora_stage2_seed`, `lora_file_tag`)에 Stage 1b를 더한 것. 생성 도구 `analysis_v14/H12_lora_s1b_clean/make_v14_H12.py`는 끝에 v12-H4 노트북과의 코드 셀 줄 단위 diff를 출력합니다. 바꾸는 것:
  1. CFG 새 키: `lora_stage1b_file`(기본 None = v12-H4 동작), `lora_stage1b_lr=1e-4`, `lora_stage1b_epochs=1`, `lora_stage1b_budget_h=6.5`, `lora_stage1b_val_points=5`.
  2. v9 Stage 1 가중치(`ntl_lora_v9_stage1.pt`, md5 `8dc7e64718c355674cf5af37126e1fa7`, 읽기만)를 불러온 뒤, `lora_stage1b_file`이 있으면: `ntl_lora_{tag}_stage1b.pt`가 있으면 불러오고, 없으면 `train_stage(name="stage1b", texts, labels, epochs=1, lr=1e-4, weights=None, ckpt_path=WORK/ntl_lora_{tag}_stage1b_ckpt.pt)` 뒤 저장합니다. Stage 1b 시작 전 `torch.manual_seed(1042)`, `torch.cuda.manual_seed_all(1042)`(두 군 같음). 배치 순서는 `make_batches(seed = CFG["seed"] + epoch)` = 42(v9 Stage 1과 같은 규칙).
  3. Stage 2의 fold·full 모델은 **Stage 1b 가중치에서** 시작해야 합니다(v9 코드가 fold마다 되돌리는 상태 = Stage 1b 상태). 시작 상태의 해시를 fold마다 출력합니다(T7).
  4. Stage 1b 전이 곡선(기록만): Stage 1b 0 / 25 / 50 / 75 / 100% 지점에서 train 2,699행 손실(온도 1 CE)과 BA. Stage 1b는 train을 보지 않으므로 전이를 잽니다.
  5. 그대로: Qwen3-4B-Base, 앞 18층, LoRA r 16 / α 32 / dropout 0.05, 헤드 lr × 5, echo 입력, max_len 384, 마이크로 배치 4 × 누적 2(실효 8, v9 Colab), fp16 + GradScaler, warmup 5% + cosine, label smoothing 0.05, Stage 2(2 epoch, lr 5e-5, fold `oof_v4.npz`, `lora_stage2_seed` 42 / H12r 43), 체크포인트 10분.
- Stage 1b: 63,000행, **7,875스텝**, warmup 393스텝. 새 AdamW, 새 GradScaler. lr 1e-4는 v9 Stage 1(2e-4)의 절반입니다(v11-H4 DeBERTa Stage 1b와 같은 비율).
- 파일 tag: `v14h12`, `v14h12c0`, `v14h12r`(H12r은 `lora_stage1b_file`로 H12 표본을 주고 H12 Stage 1b 가중치를 같은 이름으로 미리 올려 Stage 1b를 건너뜀).

### 4.3 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)

| # | 점검 | 기대 |
|:-:|---|---|
| T1 | StratifiedGroupKFold = Kaggle 커널 분할 | True |
| T2 | v9 Stage 1 md5, 불러온 뒤 Stage-1만 fold 0 BA | `8dc7e647…` / 0.5611 ± 0.003 (v9 로그) |
| T3 | Stage 1b 행 63,000, 라벨별 3,500, 스텝 7,875, warmup 393, 건너뛴 손실 0회 | 같음 |
| T4 | Stage 1b 0% 지점 train 손실이 H12와 C0에서 같음 | 차이 ≤ 0.002 |
| T5 | Stage 2 fold마다 540스텝, full 676스텝, 건너뜀 0회 | 같음 |
| T6 | OOF 파일의 `fold`, `y`, `ids` = `analysis_v10/oof_v10.npz` | 같음 |
| T7 | fold·full 시작 상태 해시 = 저장된 Stage 1b 가중치 해시(군 안에서 모두 같고, 두 군은 다름) | 같음 / 다름 |
| T8 | 속도: Stage 1b 처음 200스텝 평균 s/스텝 | ≤ 2.0 (넘으면 멈추고 보고. 예상 시간 재계산) |

### 4.4 실행 계획과 GPU 시간 (v9 실측: 스텝당 1.56 ~ 1.77초, fold당 16.0 ~ 16.2분, full 19.4분)

| VM | 실행 | 내용 | 시간 (추정) |
|:-:|---|---|---|
| 1 | **H12** | 준비(Qwen 받기·업로드·토크나이즈) 0.33h + Stage 1b 7,875스텝 3.41 ~ 3.87h + 곡선 0.07h + fold 5개 1.35h + full 0.33h | **5.5 ~ 6.0h** |
| 2 | **C0** → **H12r** | 준비 0.33h + Stage 1b 3.41 ~ 3.87h + 곡선 0.07h + fold 5개 1.35h, 이어서 H12r fold 5개 1.35h | **6.5 ~ 7.0h** |
| | 합계 | | **약 12.6h (T4, 약 15.6 CU)** |

- `NTL_STOP_AT` = VM 시작 + 7.3h. 넘으면 체크포인트를 받아 두고 새 VM에서 이어 합니다. VM 1의 full은 남은 시간 ≥ 45분일 때만, VM 2의 H12r은 C0가 끝난 뒤 남은 시간 ≥ 100분일 때만 돌리고, 아니면 VM 3에서 H12r만(약 1.7h) 돌립니다.
- 플랫폼: Colab T4(S4). 두 군은 **같은 플랫폼**에서 돌립니다(라이브러리 판이 다르면 H12 − C0에 섞임). Colab 자리가 막혀 Kaggle 커널(expq `kaggle_kernel`, T4, 세션 12시간)로 바꾸면 두 군 모두 Kaggle에서 합니다.
- 입력: v9 Stage 1 가중치(25MB), Stage 1b 표본 parquet 2개(각 약 30MB, 추정), train·test, `analysis_v4/oof_v4.npz`. Open Pool은 VM에 필요 없습니다.
- 산출(`out/v14/H12/<군>/`): `ntl_lora_{tag}_stage1b.pt`, `_fold{0..4}.pt`, `_full.pt`(H12만), `_oof.npz`(키 `oof`, `test`, `y`, `fold`, `ids`, `test_ids`), `curve_stage1b.csv`, 실행된 노트북, 로그, `times.json`.

## 5. P0 (GPU 전에, CPU로 싸게. 문턱은 결과 뒤 안 바꿈)

S5의 `binary_transfer`(`analysis_v12/AUG_pairs/eval_generated.py`, import)로, **Stage 1b 표본(3장)의 두 라벨 행으로 학습하고 train 두 라벨 행으로** 잽니다. 지표: train 전이 쌍 AUC, 같은 프롬프트 짝 정확도. 표본 시드 s = 0, 1.

- **목표 8쌍 T**: gemini-3.7 · 3.8, glm-5.3 · glm-5.3-flash, fable-5 · glm-5.3, fable-5 · glm-5.3-flash, gpt-5.5 · kimi-k3, opus-4-8 · sonnet-5, fable-5 · opus-4-8, fable-5 · sonnet-5.
- **가드 6쌍 G** (바뀐 라벨 하나 + 이웃 라벨): gemini-3.6 · 3.7, gemini-3.1-pro · 3.8, gpt-5.5 · gpt-5.6-luna, kimi-k3 · qwen3.8-max, opus-4-6 · opus-4-8, opus-4-8 · opus-5.
- **P0-sel (fable 판 고정)**: fable 4쌍(fable · glm-5.3, fable · flash, fable · opus-4-8, fable · sonnet-5) × 2시드 평균 쌍 AUC가 H12(F6) > H12(F2)이면 F6_prop70, 아니면(같으면 포함) F2. 이후 H12 표본·학습은 고른 판입니다.
- **P0-a**: T 8쌍 × 2시드 평균 쌍 AUC Δ(H12 − C0) ≥ **+0.0050**.
- **P0-b**: G 6쌍 × 2시드 평균 쌍 AUC Δ(H12 − C0) ≥ **−0.0050**.
- **P0 = P0-a 그리고 P0-b.** 거짓이면 GPU를 쓰지 않고 **기각**(P0 거짓)입니다.
- 함께 적을 것(판정 무관): 쌍별·시드별 값, 짝 정확도, H12(F2) − C0와 H12(F6) − C0 둘 다(P0-sel과 P0-a가 같은 실행을 씀), 그리고 참고로 풀 전체(선택지 A 풀 vs v9 풀) 기준 T·G 쌍 AUC.
- 실행: (T 8 + G 6) × 2시드 × {C0, H12-F2, H12-F6} = 84회. expq `cpu`, 4프로세스, 예상 약 15분, `est_mem_gb` 6, `est_cores` 4.

## 6. 지표 (CPU 평가)

- 코드: v14-H3 `analysis_v14/H3_kimi_pool/h3k_eval.py`·`sim_h3k.py`를 복사해 **바꾸는 분기를 n-gram 대신 LoRA**로 합니다(n-gram = `oof_v10.npz` `ng_logits`, DeBERTa = H4, 모든 군 같음). `analysis_v12/H1_blend_w/h1lib.py`는 import만. 군 = V11, C0, H12, H12r (+ 참고 S43, S44).
- **SK (주)** = 게이트 + Sinkhorn OOF BA(ρ 0.35, n_iter 10, damping 0.5, h1lib). M0 = LoRA 단독, M1 = 블렌드, M2 = 게이트 뒤. 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py `BOOT`와 같은 표본), fold별 Δ 부호.
- **G2 test 경로**: `sim_h3k.py` 방식(시나리오 17개, 난수 규칙, G2 γ(n_c), Sinkhorn). **Δ̄** = P 6개(m18, m12, m9, m6, m3, mvar) 시나리오 평균 Δ의 평균, **P7 최솟값** = P 7개(+ imb) 시나리오 평균 Δ의 최솟값. 비교: H12 − V11(판정), H12 − C0, C0 − V11, H12r − V11(보고).
- 쌍 표: 5장 T 8쌍(게이트 뒤, SK, m18): 상호 오답, 두 recall, 쌍 AUC(두 라벨 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC). v12 pair_table 8쌍 합, 전체 오답.
- 라벨: 18개 SK recall(H12 − C0). **손대지 않은 7개 라벨** SK recall 평균 Δ(H12 − C0). gemini-3.7 recall(v12-H9 −0.060 재현 여부), Claude 5종, kimi, glm 두 개.
- 진단(판정 무관): D1 2장 점검 단계별 행 수·라벨·출처별 단어 수·em dash 비율. D2 Stage 1b 전이 곡선(두 군). D3 Stage 1b 뒤 Stage-1만 fold 0 BA(두 군). D4 C0 → H12 고침·망침(SK). D5 LoRA 단독 1순위 불일치율(H12 vs C0, H12 vs H12r, C0 vs V11).

### 6.1 재현 점검 (평가 전. 하나라도 어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대 | 허용 |
|:-:|---|---|---|
| R1 | V11: M1 / M2 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | LoRA 자리 = S43: SK Δ(S43 − V11) / S44: SK Δ | −0.0015 / −0.0044 (`h4_eval.log`) | ±0.0002 |
| R3 | test 경로: V11의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R4 | V11 8쌍 합 418, 전체 오답 966 (v12 pair_table "v11 게이트 뒤") | 같음 | 정확히 |
| R5 | selftest: H12 = H12r = C0 = V11 로짓 → 모든 Δ 정확히 0 | 0 | 정확히 |
| D1 | 2.3 표와 3.2 표 (라벨별 행 수) | 같음 | 정확히. 다르면 멈춤 |

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

문턱 **+0.0044** = max(S1 지시 +0.0040, 알려진 LoRA Stage 2 SK 잡음 0.0044(v12-H4 S44)). v12-H6과 같은 규칙입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 5장 P0-a 그리고 P0-b | 참 | 거짓이면 GPU 없이 기각 |
| **C1 (주)** | Δ_SK(H12 − C0), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.0044**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C2 (주)** | Δ_SK(H12 − V11), P, fold | Δ ≥ **+0.0044**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C3** | G2 test 경로 P 6개 Δ̄(H12 − V11) | **> 0** | 채택 조건 |
| **C4** | G2 test 경로 P 7개 시나리오 평균 Δ(H12 − V11)의 최솟값 | **≥ −0.0030** | 채택 조건 |
| C5 | Δ_SK(H12r − C0) | **> 0** | 채택 조건 (Stage 2 시드 반복) |
| C6 (부) | 손대지 않은 7개 라벨 SK recall 평균 Δ(H12 − C0) | **≥ −0.005** | 채택 조건 |

결론 규칙:
- **채택(LB 후보)**: P0와 C1 ~ C6 모두 참. → 9장 후보를 만들고 S1에 `worker_done`으로 올립니다.
- **기각**: P0 거짓, **또는** Δ_SK(H12 − C0) ≤ 0, **또는** C3의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.
- H12 또는 C0 학습이 끝나지 못하면 판정하지 않고 `failed`로 보고합니다. H12r이 없으면 C5를 볼 수 없으므로 최대 보류입니다.
- **중간 멈춤 (S1 GPU 승인 조건, 2026-12-03, 결과 전 추가)**: Colab GPU 세션은 계정당 하나라 VM 1(H12) → VM 2(C0 → H12r)를 차례로 돌립니다. VM 1이 끝나면 VM 2 전에 CPU로 중간 평가(H12 − V11의 SK Δ, 6장 같은 코드)를 합니다. **Δ_SK(H12 − V11) < −0.0040이면 C0·H12r 없이 기각**합니다(중간 멈춤 기각). 그 밖이면 VM 2로 갑니다. GPU 합계 한도는 14시간이고, 넘을 것 같으면 S2가 S1에 다시 묻습니다.
- 꼭 보고(조건 아님): T 8쌍 상호 오답(게이트 뒤, SK, m18)과 쌍 AUC, C0 − V11(이어 학습 몫), H12r − V11, gemini-3.7·fable-5·kimi·glm 두 개·Claude 4종 recall.
- **P0(쌍 AUC)는 올랐는데 SK가 안 오르면**: "P0-a 참이고 Δ_SK(H12 − C0) ≤ 0"을 한 줄로 적습니다.
- 부분 주장 "colajia를 빼면 gemini-3.7이 v12-H9처럼 떨어지지 않는다": gemini-3.7 SK recall Δ(H12 − C0) ≥ 0이면 "지지", < −0.02이면 "지지 안 됨", 그 밖은 "불분명".

## 8. 선택지 A (처음부터 다시 학습) — 기본안이 아님, S1이 고르면 씀

- H12A: 2.3 표 "풀 전체 (A)" 241,021행으로 v9 Stage 1을 처음부터(라벨 균형 가중치, lr 2e-4, 1 epoch, 30,128스텝 약 13.8h) → Stage 2. C0A: v9 풀 그대로 처음부터 재학습(13.3h) → Stage 2. 합계 약 **31h, VM 5개, 약 38 CU**, 벽시계 약 2일.
- 판정 기준은 7장 그대로(H12 → H12A, C0 → C0A, H12r → H12A Stage 2 seed 43). P0는 표본 대신 풀 전체로 같은 문턱.
- B를 기본으로 두는 이유: 같은 질문(어떤 행을 Stage 1 단계에서 보느냐)을 약 40%의 GPU로 재고, 결과가 좋으면 A로 넘어갈지 S1이 정할 수 있습니다.

## 9. 채택되면: v14 후보 (커널 준비까지만)

1. 비공개 Kaggle 데이터셋 `blkbeansoymilk/ntl-lora-weights-v14h12`(새로 만듦, 기본 비공개): `ntl_lora_v14h12_full.pt`(+ fold 파일), README(데이터 출처·라이선스, 10장). 업로드는 expq `cpu`.
2. 노트북 = `name_that_llm_v11.ipynb`에서 LoRA 가중치 데이터셋·파일 이름만 바꾼 추론 노트북(생성 도구가 v11과의 코드 셀 diff 출력). 커널 폴더 `analysis_v14/H12_lora_s1b_clean/kernel/`(id `blkbeansoymilk/name-that-llm-v14-h12`, `"is_private": true`).
3. 로컬 점검: 후보 노트북이 쓰는 LoRA OOF = `out/v14/H12/H12/ntl_lora_v14h12_oof.npz`.
4. **커널 push·실행, 대회 제출은 하지 않습니다.** S1이 정합니다.

## 10. 라이선스와 대회 규칙 (외부 데이터)

| 데이터 | 라이선스 | 비고 |
|---|---|---|
| ystsuji `ntl-stage1-pool-union-meta` (A1, A2) | **CC-BY-SA-4.0** | v14-H11 `design.md` 8장 그대로: 저작자 표시(이름·작성자·링크), 이 행을 담은 데이터셋을 공개하면 같은 라이선스. 학습 가중치 데이터셋은 비공개로만 만듦(배포 아님). A2 원 출처 `maniceet`(행 `pool_license` "MIT (nlm-matched-clean)") |
| adisak `kimi-k3-reasoning-passages` (A4) | CC BY 4.0 | 저작자 표시 |
| markbarney `ntl-matched-passages-five-models-1k` (A5) | 편집물 CC BY 4.0, 생성 텍스트는 각 제공사 약관 | docs/09 |
| NIM glm-5.3-flash (A3) | 자체 생성(NVIDIA NIM 무료 API, $0) | docs/10. 규칙 6.b 합리적 비용 안 |
| 규칙 6.a | 공개 Kaggle 데이터셋(누구나 무료) | 호스트 답변 #752084 |
| 규칙 4.a.2 | train 지문·프롬프트를 외부로 보내지 않음 | 내려받기만 |
| 규칙 5.b, 2.8 (재현성) | 데이터셋 이름·판·md5, 쓴 행 `src_id` 목록(`add_rows.parquet`, Stage 1b parquet), 필터 기록 | S3가 manifest에 |

## 11. 파일

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H12_lora_s1b_clean/design.md`, S3 스펙 `spec_S3.md` |
| 코드(S3) | `h12_data.py`(정제·추가 행·점검·Stage 1b 표본·P0), `make_v14_H12.py`, `colab/`(v12-H4·v9 Colab 도구 복사), `smoke_cpu.py`, `h12_eval.py`, `sim_h12.py`, `run_h12.sh` |
| 노트북 | `name_that_llm_v14_H12.ipynb` |
| 로그 | `analysis_v14/H12_lora_s1b_clean/logs/` |
| 결과 요약 | `analysis_v14/H12_lora_s1b_clean/result.md` (S3, 숫자는 로그에서 그대로, 판정은 S2) |
| 산출물(git 제외) | `out/v14/H12/` (`add_rows.parquet`, `stage1b/`, `p0.json`, `H12/`·`C0/`·`H12r/`, `scores.npz`, `sim_runs.csv`, `selftest/`) |
| 판정 | `EXPERIMENTS.md` "실험 14-H12" (S2) |
