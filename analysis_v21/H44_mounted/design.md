# v21-H44 design: 붙어 있는데 안 쓰는 입력 · 공개 판독기 OOF 거르기 — CPU 대리, 결과 전

**R73 줄**(hypotheses_v20 · v21, analysis_v20 · v21 design · result · survey grep: wemm · modernbert · ntl-specialists · ntl673 · halley · olmo · gemma9b · glm9b · smollm · tabicl · validation-cache · q35-heads · lightningv08):
- halley1812: v20-H17 `survey.md` 12행이 "가중치 · 노트북뿐"으로 건너뜀. v21-H37 덧붙임 1(`782a401`) → R3b-01 q27b_p2x **FAIL**(`879cea5`, B+q38r4 위 −0.0004). 이 카드는 같은 저장소의 **다른 백본 4종**(OLMo-2-13B ×2 판 · Gemma-2-9B · GLM-4-9B)이라 같은 길 아님. q27b_p2x는 참고 줄로만 다시 잼.
- modernbert: v21-H24 R2-03(ModernBERT-base SupCon, 우리 학습) 잡음 안, v20-H2 survey(HALX2158 ModernBERT −0.004). 여기는 **235,907 외부 행으로 남이 학습한 ModernBERT-large**(공식 행 안 봄)라 다른 칸.
- lightningv08 묶음: v21-H3(prefit core가 `ntl666-prefit`을 씀), v20-H19 · H21 · H22(마운트). 묶음 **안 구성품의 OOF를 잰 줄은 0**.
- wemm · ntl-specialists · ntl673 · tabicl: hypotheses_v21 H44 줄(이 카드)뿐. gemma9b · glm9b · smollm · validation-cache · q35-heads: 0줄(처음).

**R75 줄**(Av734p20이 이 묶음에서 실제로 읽는 것, `analysis_v20/H19_av734/kernel_Av734p20/ntl-v20-h19-av734p20.ipynb` 40셀 + 셀이 쓰는 .py 22개(`out/v20/H19/kernel_out_Av734p20/*.py`) 문자열 grep + 커밋 런 로그 `out/v20/H19/kernel_out_Av734p20/ntl-v20-h19-av734p20.log`):
- 읽는 것: `ntl-native-q8-multidepth-fivefold-0679`(셀 9 `NATIVE`), `ntl666-cache-parts.json` · `ntl666-prefit.part*`(셀 9 `LB_ROOT`), `gsq3-base` · `gsq120k-trained`(GSQ-27B), `name-that-llm-artifacts/qwen38-offline-linux/*.whl`(`gsq_stage.py`), `gpt56-writing-style`, 그리고 **`**/lora24/final/COMPLETE.json` 표지로 `notebook-inputs/.../ntl-lora24-fivefold-training/lora24/final`**(`lora24_public` 칸).
- 이름이 어느 셀 · .py에도 0회: `ntl-native-wemm4-fivefold-0679`, `document-modernbert-07nov`, `document-deberta-07nov`, `ntl-specialists`, `ntl673-sibling`, `name-that-llm-artifacts/{ntl-oof-validation-cache, ntl-oof-q35-heads, ntl-gemma-final-inference, ntl-qwen25-native20-…, ntl-smollm3-…(2), smol-volume-28390-final, ntl-tabicl-offline-assets, qwen38-27b-nf4}`, `qwen38-nf4-119899-final`, `gsq3-official-continuation`, `gsq-top4-*`, `gpt-tag-contrast`. 와일드카드 glob(`**/config.json` · `**/{name}/heads.pt` · `**/{name}/meta.json`)은 정한 이름(`ll8v5`, `lora_qwen3_14b` …)으로만 찾음 → 이 구성품을 안 집음(추정, 코드 읽기). 로그는 커밋 런(test 3행, 4KB)이라 경로 출력이 없음 → "로그로"는 확인 못 하고 코드 grep만.
- 결과: 위 0회 구성품은 **A에 붙었지만 무게 0이 아니라 "칸 없음"**. `lora24_oof.npz`는 A의 `lora24_public` 칸 OOF라 후보에서 뺌(A 겹침 대역으로만 씀).

**R76 줄**: 아래 3장 표(`r76_h44.py` → `logs/r76_h44.log`, BA 출력 없음).

- 2026-12-13 06:5x ~ KST. T1 v21-H44(task task_2797f579be7a, dispatch ctx_64e5a809795b). 상위 S1. 근거: `out/orchestration/research/R3_external_data_agy_20261213-0651.md` R3b-02 · R3b-03 · R3b-04, S1 07:0x 덧붙임 `R1_kaggle_public_agy_20261213-0652.md` **R1B-05**(묶음 안 `ntl-oof-validation-cache` · `ntl-oof-q35-heads` · olmo2-native24 · gemma-final · smollm3 · modernbert; tabicl 비상업 제외).
- 비교 기준(R18): **v21 = Av734p20**(LB 0.734). 대리 기준은 v21-H34 틀 그대로: **B**(H5 M1b, BA 0.7109, ±0.001 밖이면 멈춤)와 **Bq = B + q38r4_oof**(B 위 nested 몫, H34 C1 · H37 R3b-01과 같은 코드).
- 자원: 서버 CPU ≤ 1.5h(`nice -n 10`, 2스레드), 받기 ≤ 2GB(df 84 %; 실제 lightningv08 177파일 약 245MB + halley 약 2MB, 가중치 0), GPU 0, 제출 0. 받은 코드는 실행하지 않음, npz `allow_pickle=False`.

## 1. 외부 자료 (slug · 올린 이 · 라이선스 · 판)

| slug | 올린 이 | 라이선스 | 판 | 받은 것 |
|---|---|---|---|---|
| Kaggle `lightningv08/ntl-olmo2-native24-final-inference-assets` | Vladislav Lavrentev(lightningv08) | 묶음 `Other`, 구성품별(아래) | 파일 12-12 01:39 ~ 01:50Z | OOF · 메타 177개(`logs/lv_dl_list*.txt`), 가중치 0 |
| └ `ntl-native-wemm4-fivefold-0679` | 원 저자 CHEN Han(concyclics, `concyclics/0-679` v1), 무변경 재배포 | 베이스 `tencent/WeMM-Embedding-4B` Apache-2.0(구성품 LICENSE 파일 없음 — 기록) | manifest revision `41a4fafd…`, splits sha `47ac89e5…` | `oof_reference.npz`(plain · centered), manifest · study · ORIGIN, `fold{0-4}/split.json` |
| └ `document-modernbert-07nov` · `document-deberta-07nov` | lightningv08 | Apache-2.0(ModernBERT-large) · MIT(DeBERTa) — `document-encoder-notices` | COMPLETE 12-12 | `external-epoch{1,2}-official.npz`(공식 2,699행, 외부 학습만), training-report |
| └ `name-that-llm-artifacts/ntl-oof-validation-cache` · `ntl-oof-q35-heads` | lightningv08 | Apache-2.0(README 표) | 판 2 · 판 1 | `diverse_oof.npz` · `finetuned_oof.npz` · `oof_predictions.npz` + `*__outer{0-4}.npz`(분할) |
| └ `ntl-specialists` · `ntl673-sibling` · gemma-final · olmo2-native24 · qwen25-native20 · smollm3 ×2 · smol-volume | lightningv08(재배포) | Apache-2.0 / CC BY-SA 4.0(smollm3 two-stage) | — | 메타 · readouts만(OOF 없음 → 대리 없음) |
| └ `ntl-tabicl-offline-assets` | PriorLabs 모델 | **비상업** → 제외(S1 07:0x) | — | 라이선스 파일만 |
| HF `halley1812/name-that-llm-artifacts` | halley1812 | **`kaggle/build/models/ntl-olmo13b-p4/dataset-metadata.json` = CC0-1.0**(`trnhip/ntl-olmo13b-p4`); olmo13b_p5 · gemma9b_v1 · glm9b_p4는 **표기 없음**(기록; 제출 전 확인) | commit `9c28e46e3604cf210ae9bdf70136a4088192ca42`(11-21) | 모델마다 `oof_logp.npy` · `s1_train_logp.npy` · meta · `fold{0-4}/val_idx.npy`(약 2MB) |

받은 곳: `out/v21/H44/dl/{lv,halley}/`(gitignore).

## 2. 재는 것과 판정 (결과 전 고정)

### 2.1 후보 (각각 한 몫, nested: 바깥 B0 fold k를 뺀 네 fold에서 BA 최대 몫(격자 0 ~ 2, 0.1)을 골라 fold k에 적용 — H34 `nested` 그대로)
| 줄 | 칸 | 카드 | 주/참고 |
|---|---|---|---|
| **H1** | halley `olmo13b_p4` `oof_logp` | R3b-02 | 주 |
| **H2** | halley `olmo13b_p5` | R3b-02 | 주 |
| **H3** | halley `gemma9b_v1` | R3b-02 | 주 |
| **H4** | halley `glm9b_p4` | R3b-02 | 주 |
| H0 | halley `q27b_p2x`(이미 FAIL) | R3b-01 | 참고 |
| **W1** | WeMM-4B 5-fold `plain` | R3b-03 | 주 |
| W1c | WeMM-4B `centered`(test 무리 평균을 빼는 머리 — 무리 정보가 들어감) | R3b-03 | 참고 |
| **D1** | document-modernbert `external-epoch2-official` | R3b-04 · R1B-05 | 주 |
| **D2** | document-deberta `external-epoch2-official` | R3b-04 | 주 |
| D1e1 · D2e1 | 같은 것 epoch 1 | | 참고 |
| **V1** | `ntl-oof-validation-cache/diverse_oof` `nested`[시나리오 '1'] | R1B-05 | 주 |
| **V2** | `…/finetuned_oof` `nested`['1'] | R1B-05 | 주 |
| **V3** | `ntl-oof-q35-heads/oof_predictions` `nested`['1'] | R1B-05 | 주 |
| V1s3 · V1s6 · V2s6 · V3s6 | 시나리오 '3' · '6'(같은 프롬프트 3 · 6행을 함께 봄 → A의 무리 처리와 겹쳐 부풀림) | | 참고 |
| T1 | `ntl-remote-tail-oof/large_context_stress_oof` `plain` | R1B-05 | 참고 |
| — | `lora24_oof`(A의 `lora24_public` 칸) | | 후보 아님, A 겹침 대역 |

- 시나리오 '1'을 주로 고른 까닭: B는 행 하나씩 읽는 칸들이고 A는 무리(Sinkhorn · `qwen_groups`)를 따로 처리함. '1'은 무리 정보 없는 행 단위 예측(결과 전 고름).
- 칸마다 직교성 줄(H34 `ortho`): 단독 BA, Bq와 argmax 일치율, 오류 φ, Bq 틀림 ∧ 칸 맞음 수.
- 평가: `judge_h20.paired`(18-way BA = `ntl_eval.wba`, 프롬프트 bootstrap 2,000회, 고침 · 망침, f, SD = √(f/2699)). 같은 RandomState 순서로 재현 가능.
- **누수 경보**: 단독 BA > 0.76이면 판정에서 뺌.
- **B0 분할**(R76 표): 모든 생산자 분할이 프롬프트 단위(fold를 가로지르는 프롬프트 0)라 각 행 예측은 그 프롬프트를 안 본 모델에서 나옴 → 대리 Δ는 정직. 다만 B0와 분할이 다름(교차표가 퍼짐) → 바깥 몫 고르기에 약한 섞임(H34와 같은 조건, 한 몫이라 작음, 추정). document-* 은 외부 행만 학습이라 분할과 무관.

### 2.2 판정 (S1 문턱, 주 줄만)
- **PASS** = **Bq 위 Δ ≥ 2 SD ∧ 95 % 구간 아래 > 0** ∧ 누수 경보 없음.
- 카드 문턱(참고 열, 판정 안 바꿈): R3b-02 단독 ≥ 0.61 ∧ B 위 ≥ max(+0.008, 2SD) ∧ Bq 위 ≥ +0.004 · R3b-03 단독 ≥ 0.60 ∧ B 위 ≥ max(+0.005, 2SD) ∧ Bq 위 ≥ +0.003 · R3b-04 Gemini 4종 무리 안 BA Δ ≥ +0.025 ∧ 18-way ≥ max(+0.005, 2SD) · R1B-05 Δ ≥ max(+0.004, 2SD) ∧ "A 오답 행 정확도"(= Bq 틀린 행에서 칸 정확도) ≥ 0.28.
- 주 줄이 11개라 2 SD 문턱에 우연 PASS가 하나쯤 섞일 수 있음 → PASS가 여럿이면 Δ 순으로 적고, 짝 쌓기(PASS 1위 위에 2위)는 결과 뒤 참고(R55)로만.
- **A 겹침 대역(참고, 결과 전 정함)**: W1은 A의 native-q8(같은 저자 · 같은 분할 · 같은 레시피, `ntl-native-q8…/oof_reference.npz` plain)을 Bq에 먼저 넣은 판 위에서도 잼. H · V 줄은 A의 `lora24_public` OOF(`lora24_oof` plain[0])를 Bq에 먼저 넣은 판 위에서도 잼. 여기서 Δ ≤ 0이면 "A에서 겹침"으로 적음(판정은 안 바꿈, S1 판단).
- 낮은 확신 25 % 판(B의 1 · 2위 차 하위 25 % 행에만 칸) — R43 장부용 참고.

### 2.3 대리 없음 (OOF가 공개 안 됨)
- `ntl-specialists`(Fable-5 · modern 전문가: `model.json` · `coefficients.json`는 섞기 계수뿐, 행별 점수 없음), `ntl673-sibling`(가족별 로지스틱 머리 4개; `diagnostics.json` 머리 단독 프롬프트 묶음 OOF BA claude 0.422 / 5 · gemini 0.480 / 4 · gpt 0.415 / 5 · glm 0.527 / 2 — 행별 OOF 없음, 특징 144개를 만들 코드 실행이 필요), `ntl-gemma-final-inference` · `ntl-olmo2-native24-…` · `ntl-qwen25-native20-…` · `ntl-smollm3-…` ×2 · `smol-volume-28390-final`(전 train으로 맞춘 readout 머리뿐 — README "Full-training checkpoints … are not out-of-fold"), `qwen38-27b-nf4`(베이스). → 이 카드에서 판정 없음, 결과에 "대리 없음(GPU P0 필요)"으로 적음. TabICL은 라이선스로 제외.

## 3. R76 형식 표 (CPU 머리 점검, 결과 전, `logs/r76_h44.log`)

| 산출물 | 형식 · 열쇠 | 라벨 순서 | 행 | 생산자 분할 vs B0 |
|---|---|---|---|---|
| halley `*/oof_logp.npy` ×5 | float (2699, 18) log 확률(exp 합 1.000), ids 없음 | `full/meta.json`(glm9b는 `fold0/meta.json`) labels = GPT→Gemini→Claude→Qwen→GLM→Kimi ≠ LABELS → 이름으로 permute | train.csv 순(H37 q27b 단독 BA 관문으로 확인된 같은 저장소 꼴) | `fold{k}/val_idx` 5개가 2,699행을 덮음, 다섯 모델 같은 분할, 프롬프트 가로지름 0, B0와 다름 |
| WeMM `oof_reference.npz` | `plain` · `centered` float64 (2699, 18), ids 없음 | manifest `classes` 알파벳 → permute | train.csv 순(manifest `official_rows 2699`, `split.json` 행 번호) | split.json `validation_rows` 540 × 5, 프롬프트 가로지름 0, **A의 native-q8과 같은 분할**, B0와 다름 |
| document-* `external-epoch{1,2}-official.npz` | `logits` float64 (2699, 18), `y`, `labels` 알파벳 | permute | `labels[y]` = train.csv `model` 열 전 행 일치 | 분할 없음(외부 행만 학습). 외부 겹침: `exact_official_overlap 0`, 근사 중복은 못 거름(training-report) → 누수 경보로 지킴 |
| cache `diverse_oof` · `finetuned_oof` · q35-heads `oof_predictions` | `ids` = train.csv 순, `nested` (3 시나리오, 2699, 18) logit, `components` (37 · 28 · 37, …), `groups`는 object라 안 읽음 | 알파벳 → permute | 2,699 | `*__outer{k}.npz` ids로 만든 분할: 프롬프트 가로지름 0, B0와 다름 |
| `lora24_oof.npz` | ids · y · groups(= prompt_id 전 행 일치) | 알파벳 | 2,699 | (A 칸) |

## 4. PASS 뒤 카드 틀 (R51 · R43 · R50, 결과 전)
- R51: A 칸을 바꾸지 않고 **새 칸 하나**를 A 최종 log 확률(셀 33 `P_final` 뒤, CLM 전)에 고정 몫으로 더함(몫 = 대리 nested 몫 중앙값, 결과 뒤 안 고침). 같은 출력 꼴(18열 log 확률). R54 가드: 커밋 런 결정 바뀐 행 > 8 %면 몫 반.
- R43 장부(H34 4장 수치 재사용): A 여유 0.275h(V1 덮개 20 %까지), H11 TRPRE와 함께 0.44h. **q38r 칸(v21-H37)이 이 여유를 먼저 씀** → PASS 칸은 (a) 낮은 확신 25 % 행만, (b) q38r과 시간 합이 여유 안일 때만 냄. 칸별 T4 시간은 결과 뒤 실측 근거(모델 크기)로 추정해 적음.
- 입력 수: lightningv08 구성품은 **+0칸**(이미 마운트). halley는 Kaggle 데이터셋으로 올려야 함(+1) + 베이스(OLMo-2-13B · Gemma-2-9B · GLM-4-9B는 A 입력에 없음 → +1).
- B안(R50): Kaggle FAIL이면 PC 3060으로 train 32행 probe 뒤 LB 탐침 하나.

## 5. 삭제 계획
- 받은 파일 약 247MB(gitignore). 판정 뒤 주 줄에 안 쓴 큰 npz(`diverse_oof` 45MB · `finetuned_oof` 35MB · `oof_predictions` 44MB)는 PASS가 없으면 지우고 result에 적음. 체크포인트 · 캐시 없음.
