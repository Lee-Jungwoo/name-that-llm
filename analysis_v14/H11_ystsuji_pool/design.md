# 실험 14-H11 설계: n-gram 풀에 ystsuji 정제 행(Claude Code 5종 + maniceet GLM 2종) 더하기

작성: S2 "실험 설계 v14-H11" (dispatch ctx_1820e60af711), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체 + S5 v14 3차 (새 데이터).
**실행 전에 쓴 문서입니다. 2장의 추가 행, 3장의 표본·가중치 규칙, 4장의 군, 5장의 P0, 7장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11 n-gram 분기(4-View TF-IDF + LinearSVC, 풀 표본 라벨당 5,000, train 가중치 12, 문체 27개 α 0.2)의 **7개 라벨 풀 표본에 S5 3차 점검을 통과한 ystsuji 행을 더하기만 하면**(기존 표본 행은 그대로), fable-5 · GLM 두 쌍과 glm-5.3 · flash, Claude 형제 쌍의 오답이 줄어 게이트 + Sinkhorn(SK) OOF와 G2 test 경로가 오릅니다.
- 바꾸는 요소는 **n-gram 풀 표본에 ystsuji 정제 행을 더하는 것 하나**입니다. 기존 풀 표본(라벨당 5,000, v11 같은 시드·같은 행), 라벨별 가중치 합, train 가중치, 문체 블록, LinearSVC C, fold, LoRA v9, DeBERTa H4, 분기별 온도, 블렌드 0.6 / 0.2 / 0.2, 회사 게이트, G2 γ(n_c), Sinkhorn은 v11 그대로입니다.
- 가설 원문의 "Codex GPT 4종" 부분은 **이번에 뺍니다.** S5 3차가 gpt-5.6-sol · terra 전이 쌍 AUC 0.7609 → 0.7477(−0.0132)로 제외를 권했습니다.
- 다른 가설과의 관계: v14-H3(kimi-k3)과 라벨이 겹치지 않습니다. v14-H7(glm·gemini·fable 짝 균형)은 같은 라벨을 건드렸지만 **기각**(P0 거짓)이라 합칠 것이 없습니다. H11은 v11 풀 기준으로 재고, S5 정제 규칙을 함께 쓰는 변형(YQ0)은 판정에 안 쓰는 별도 군으로 둡니다(H7 교훈: 기존 풀을 줄이지 않음).

### 근거 (S5 v14 3차, `analysis_v14/AUG_pairs/audit_v14_ystsuji.py`, `out/aug_pairs/v14_ystsuji_audit.json`)

이진 TF-IDF+LR train 전이(`binary_transfer`): 쌍 AUC / 같은 프롬프트 짝 정확도. S5는 **풀30(11/30 판) 라벨 전체**로 쟀습니다(이번 설계는 라벨당 5,000 표본에 더함).

| 쌍 | 풀30 clean | + ystsuji | 출처 줄 |
|---|---|---|---|
| fable-5 · glm-5.3 | 0.5918 / 0.6309 | + cc fable F2 0.6095 / 0.6980, + cc fable F2 + nlm glm-5.3 F2 **0.6138** / 0.6577 | `transfers.fable_glm53` |
| fable-5 · glm-5.3-flash | 0.6197 / 0.6644 | + cc fable F2 0.6404 / 0.6577, + cc fable F2 + nlm flash F2 **0.6472** / 0.6779 | `transfers.fable_glm53flash` |
| fable-5 · glm-5.3 (raw) | 0.6092 / 0.6443 | + cc fable F2 0.6194 / 0.6376 | 같음 |
| opus-4-6 · 4-8 | 0.9391 / 0.9667 | + F2 0.9471 / 0.9733 | `transfers.opus_46_48` |
| opus-4-8 · opus-5 | 0.9800 / 0.9933 | + F2 0.9832 / 1.0000 | `transfers.opus_48_5` |

- 품질(train 대비): fable-5 F2 drift AUC 0.6925, fid_svc 0.669 / F6_prop70 drift 0.5881, fid_svc 0.738. opus-4-6 fid_svc 0.983, opus-5 0.990, sonnet-5 0.890, **opus-4-8 0.568**(낮음). maniceet glm-5.3 drift 0.7283, fid_svc 0.910 / glm-5.3-flash drift 0.7693, fid_svc 0.725.
- 생성 조건(데이터셋 설명): Claude Code `claude -p --model <판> --effort high --tools "" --system-prompt "You are Claude."`, Open Pool v16 프롬프트에서 길이·형식 지시를 빼고 "Write a single paragraph of about N words"(N은 40~250 log-uniform). 작성자 자체 점검에서 진짜 지문 대비 정답률 0.710 vs 0.737(opus-4-8만 0.640 vs 0.747).

### v11에서 이 라벨들 (게이트 + SK OOF, 설계 전 직접 계산, `h1lib`, SK BA 0.6446)

| 라벨 | SK recall | | 쌍 | SK 상호 오답 |
|---|---|---|---|---|
| claude-fable-5 | 0.376 | | glm-5.3 · glm-5.3-flash | 70 |
| claude-opus-4-6 | 0.867 | | claude-fable-5 · glm-5.3 | 59 |
| claude-opus-4-8 | 0.713 | | claude-fable-5 · glm-5.3-flash | 54 |
| claude-opus-5 | 0.860 | | claude-opus-4-8 · claude-sonnet-5 | 25 |
| claude-sonnet-5 | 0.740 | | claude-fable-5 · claude-opus-4-8 | 21 |
| glm-5.3 | 0.227 | | claude-fable-5 · claude-sonnet-5 | 17 |
| glm-5.3-flash | 0.473 | | (fable-5 오답 93개: glm-5.3 23, flash 29, Claude 4종 37) | |

### 위험 (미리 적어 둠)

- n-gram 블렌드 몫은 0.2입니다. v11-H9(n-gram에 gemini 공개 짝)는 n-gram 단독 쌍 AUC +0.023이었지만 게이트 뒤 BA −0.0028이었습니다. **쌍 AUC는 올랐는데 BA가 안 오르면 따로 적습니다**(7장).
- Claude Code 행은 시스템 프롬프트("You are Claude.")와 길이 지시가 원래 생성과 다릅니다. fable-5 F2 fid_svc 0.669는 새 행이 train fable처럼 보이는 정도가 낮다는 뜻입니다. drift가 생성 경로 신호를 배우게 할 수 있습니다(추정).
- opus-4-8 행(fid_svc 0.568)은 opus-4-8 · sonnet-5 혼동을 늘릴 수 있습니다. S5가 5종 모두 권했으므로 넣고, 라벨별 recall과 6쌍 표로 봅니다.
- 행이 늘면 4-View 어휘·IDF가 바뀌어 다른 라벨 점수도 조금 움직입니다. 이 효과는 요소에 포함된 것으로 봅니다(v11-H9·v14-H3과 같은 처리). 그래서 C5(손대지 않은 11개 라벨 recall)를 봅니다.
- 기대 크기(추정, 판정과 무관): SK −0.003 ~ +0.004.

## 2. 더하는 행 (S5 3차 권장만)

| 묶음 | 파일 | 라벨 (행 수, 설계 전 직접 셈) | 조건 |
|---|---|---|---|
| Claude Code | `data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet` (14,005행) | claude-fable-5 2,785 (F6_prop70 1,949) · claude-opus-4-6 2,778 · claude-opus-4-8 2,812 · claude-opus-5 2,850 · claude-sonnet-5 2,780 | 파일 전체(F2 뒤). **fable-5만** F2 또는 F6_prop70(`pass_f6_prop70`)을 5장 P0-sel로 고정 |
| maniceet GLM | `data/aug_pairs/filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet` (4,374행) | glm-5.3 1,694 · glm-5.3-flash 2,680 | 파일 전체(F2 뒤, 출처 `maniceet/name-that-llm-openrouter-openai-generations`만) |

- **라벨별 상한(실험 전 고정): 라벨당 3,000행.** 위 행 수가 모두 3,000 이하라 상한은 걸리지 않습니다(전부 넣음). 더한 뒤 라벨 행 수 = 5,000 + a_l(최대 7,850, 새 행 비율 최대 36%).
- 합계 a = 18,379행(fable F2일 때) 또는 17,543행(fable F6일 때).
- 쓰지 않는 것(S5 3차 제외 권장): `ystsuji_openai_codex_f2_filtered.parquet` 전부, `ystsuji_nlm_v5_novel_f2_filtered.parquet` 중 gemini-3.7·3.8, kimi-k3, `ayhampar/*`, `prvsiyan/*`(이 둘은 5장 음성 대조로만 씀), 그 밖의 nlm_v5 출처. NIM glm-5.3-flash(ystsuji 아님)는 판정군에 넣지 않고 YQ0에만 들어갑니다(4장).
- **점검(S3, 표본 만들기 전)**: 정규화 텍스트(`common.norm`) 기준으로 (1) 더하는 행 안 중복, (2) train 2,699행과 중복, (3) 11/18 판 풀(노트북 필터 뒤 전체)과 중복, (4) `sim_train_prompt` ≥ 0.1840 또는 `max_cos_train` ≥ 0.30, (5) 빈 텍스트, (6) `model`이 18개 라벨 밖. S5 점검은 11/30 판(풀30)과 대조했으므로 11/18 판 대조는 새로 합니다. 걸리는 행은 빼고 수를 적습니다. **뺀 행이 라벨별 1%를 넘으면 멈추고 S2에 ask**합니다.
- 저장: `out/v14/H11/add_rows.parquet`(열 `text`, `model`, `prompt_canon`, `origin`(= cc / maniceet), `src_id`(= 원 파일 `id`), `n_words`, `pass_f6_prop70`, text sha1). 행 순서: 라벨 순서 fable-5, opus-4-6, opus-4-8, opus-5, sonnet-5, glm-5.3, glm-5.3-flash, 라벨 안에서는 원 파일 순서. 이 파일에는 fable F2 전체를 두고, F6 선택 시 `pass_f6_prop70`으로 거릅니다.

## 3. 풀 표본 규칙 (실험 전 고정)

1. 기본 표본: v11과 똑같이 11/18 판(`data/open-pool/ntl_open_pool.parquet`, md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`), 노트북 필터, `sample_pool(5000, seed=s)`(노트북 함수). 18개 라벨 모두 v11 같은 시드와 같은 행·순서. R0 = 88,107행.
2. **더하기만**: `pd.concat([base, ADD])`. ADD는 2장의 행(fable 변형은 P0-sel 결과)을 2장 순서대로 붙입니다. 기본 표본 행은 하나도 빼거나 바꾸지 않습니다(그래서 `sample_pool`의 rng 순서도 그대로입니다).
3. 가중치(v14-H3 식): train 행 12. 풀 행 가중치 = R0 / 18 / (그 라벨 행 수), R0 = 88,107. 라벨별 가중치 합과 전체 합(88,107)은 v11과 같고, 7개 라벨의 행 가중치만 작아집니다(예: fable F2 88,107 / 18 / 7,785 = 0.6287). 행을 더하지 않으면 이 식은 v11 식과 비트 단위로 같습니다.
4. 표본 뒤 처리(4-View 어휘를 표본에 맞춤, 문체 블록 α 0.2, LinearSVC C 0.1, fold `analysis_v4/oof_v4.npz`, fit 순서)는 v11 노트북 n-gram 셀 그대로입니다.

표본 크기: 88,107 + 18,379 = **106,486행**(fable F2) 또는 105,650행(fable F6).

## 4. 군 (고정)

| 군 | 기본 표본 시드 | 7개 라벨 | n-gram OOF | 역할 |
|---|---|---|---|---|
| **V11** | (커널) | v11 | `analysis_v10/oof_v10.npz` `ng_logits` (읽기만) | v11 기준값 (R1) |
| **C0** | 0 | v11 그대로 | `out/pool/ngram_oof_n5000_bal.npz` (읽기만) | 같은 조건 대조 |
| **C1** | 1 | v11 그대로 | `out/v11_H3/A1/ngram_oof_n5000_bal.npz` (읽기만) | 시드 대조 |
| **Y0** | 0 | 기본 + 2장 행 | 새로 `out/v14/H11/Y0/` | **판정군** |
| **Y1** | 1 | 기본 + 2장 행 | 새로 `out/v14/H11/Y1/` | **판정군** (시드 반복) |
| YQ0 | 0 | fable-5·glm-5.3·glm-5.3-flash 기본 행을 S5 정제 + 무작위 행(v14-H7 Q0 표본의 그 3개 라벨 행, NIM glm-5.3-flash F6_prop70 576행 포함)으로 바꾸고 + 2장 행 | 새로 `out/v14/H11/YQ0/` | 진단: "정제를 함께 쓰는 변형". 판정에 안 씀 |

- **판 효과 Δ = ½[(Y0 − C0) + (Y1 − C1)]**. 시드 잡음 = ½[|C1 − C0| + |Y1 − Y0|]. 진단: YQ0 − Y0(정제 + NIM의 몫, ystsuji가 있을 때), YQ0 − C0.
- YQ0의 3개 라벨 행: `out/v14/H7/samples/Q0_target.parquet`(v14-H7 S3가 만든 파일, 읽기만)에서 `model` ∈ {claude-fable-5, glm-5.3, glm-5.3-flash}인 15,000행(파일 순서). 기본 표본에서 그 3개 라벨 행(15,000)을 빼고 이 행을 붙인 뒤 ADD를 붙입니다. gemini 라벨은 기본 표본 그대로입니다. 파일이 없거나 3개 라벨이 각 5,000행이 아니면 YQ0만 빼고 진행하고 적습니다.
- DeBERTa는 모든 군에서 H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), LoRA는 v9(`oof_v10.npz` `lora_logits`). 군마다 n-gram 로짓만 바뀌고, T_ng와 게이트 회사별 LR은 그 n-gram으로 다시 계산합니다(v11 노트북과 같음).

### 4.1 재현 점검 (C0 재현 먼저. 하나라도 어긋나면 멈추고 S2에 알림. R7만 기록)

v14-H3 `design.md` 4.1의 R0 ~ R8을 그대로 씁니다(같은 기준값: R1 V11 M1 / M2 / SK = 0.6342 / 0.6420 / 0.6446 ±0.0005, R8 C0 단독 BA 0.5012, C1 0.5068 ±0.0005, R6 `out/v12/H3/sim_runs.csv` BASE ≤ 1e-9, R7 8쌍 합 418 · 전체 오답 966). 바뀌는 곳만:
- R0: v14-H7 S3 `h7_pool.py`가 한 방식(주석·빈 줄·v8 w_pool 블록을 뺀 `def fit_svc` 앞 코드가 같음)을 그대로 씁니다.
- R3: Y0·Y1 표본의 앞 88,107행 = R2 표본(같은 행·같은 순서), 끝 a행 = ADD 그대로. 라벨별 행 수 = 5,000 + a_l(7개 라벨), 나머지 v11과 같음. YQ0: 7개 라벨 밖 행 = 기본 표본과 같은 행·같은 상대 순서.
- R4: 행을 더하지 않을 때 3장 식 = v11 식(비트 단위). Y0에서 7개 라벨 밖 행 가중치 = v11과 같음(비트 단위), 전체 합 = 88,107(1e-6 상대), 라벨별 가중치 합 = 4,894.833.
- 결정성: 같은 s로 Y·YQ 표본을 두 번 만들어 같은지(행 id·순서).
- selftest(실행 전): Y0 = YQ0 = C0, Y1 = C1로 넣고 평가·시뮬레이션 경로의 모든 Δ가 정확히 0인지.

## 5. P0 (본 fit 전, 문턱. 결과 뒤 안 바꿈)

S5의 `binary_transfer`(`analysis_v12/AUG_pairs/eval_generated.py`, import)로, 군 표본의 두 라벨 행으로 학습하고 train 두 라벨 행으로 잽니다. 지표: train 전이 쌍 AUC, 같은 프롬프트 짝 정확도.

- **6쌍**(v11 SK 상호 오답 ≥ 17, 1장 표): glm-5.3 · glm-5.3-flash, fable-5 · glm-5.3, fable-5 · glm-5.3-flash, opus-4-8 · sonnet-5, fable-5 · opus-4-8, fable-5 · sonnet-5.
- P0 표본(s = 0, 1, 기본 표본은 3장 1번):
  - C_s: 기본 표본.
  - YF2_s: 기본 + 2장 행(fable F2). YF6_s: 기본 + 2장 행(fable F6_prop70, 나머지 같음).
  - N_s (**음성 대조, 저충실도**): 기본 + 7개 라벨마다 저충실도 행 L_l = `ystsuji_nlm_v5_novel_f2_filtered.parquet`에서 그 라벨이고 `source`가 `prvsiyan/prvsiyans-extended-name-that-llm-dataset` 또는 `ayhampar/ntl-ft-olmo-pair:pool_clean`인 행 전부(S5 3차 제외 권장 출처, fid_svc 0.33 ~ 0.93, drift 0.82 ~ 0.95). 설계 전 셈: fable 364, opus-4-6 380, opus-4-8 336, opus-5 292, sonnet-5 379, glm-5.3 389, glm-5.3-flash 386. 2장 점검 (1)~(6)을 똑같이 적용합니다.
  - R_s (**같은 행 수 대조**): 기본 + 7개 라벨마다 P0-sel로 고른 2장 행에서 |L_l|행을 `np.random.default_rng(3000 + s)`로 비복원 무작위 추출(라벨 순서는 2장 순서, rng 하나를 이어 씀).
- 실행: 6쌍 × 2시드 × 5표본(C, YF2, YF6, N, R) = 60회.
- **P0-sel (fable 판 고정)**: fable 4쌍(fable · glm-5.3, fable · flash, fable · opus-4-8, fable · sonnet-5) × 2시드 평균 쌍 AUC가 YF6 > YF2이면 F6_prop70, 아니면(같으면 포함) F2. 이후 Y*는 고른 판입니다. 이 선택은 본 fit의 Y0·Y1·YQ0과 R_s에 그대로 씁니다.
- **P0-a**: 6쌍 · 2시드 평균 쌍 AUC Δ(Y* − C) > 0.
- **P0-b** (음성 대조): 6쌍 · 2시드 평균 쌍 AUC Δ(R − N) > 0. 같은 행 수에서 S5가 고른 행이 저충실도 행보다 나은지 봅니다.
- **P0 = P0-a 그리고 P0-b.** 거짓이면 본 fit을 하지 않고 **기각**(P0 거짓)입니다. 짝 정확도, 쌍별·시드별 값, P0-sel 값은 판정과 별개로 모두 적습니다.
- 주의(미리 적음): P0-sel과 P0-a가 같은 실행을 씁니다. 두 판 중 큰 쪽을 고르므로 P0-a가 조금 낙관적일 수 있습니다. 그래서 YF2 − C와 YF6 − C를 둘 다 적습니다.
### 5.1 P0-c: 블렌드 SK 방향 점검 (fold 0, 2026-12-03 S1 지시로 실행 전 추가)

- 이유(v14-H3 교훈, `analysis_v14/H3_kimi_pool/result.md`): n-gram 단독 BA +0.0057, 쌍 AUC +0.0206이었지만 블렌드 SK Δ −0.0011이었습니다. 한 라벨 recall을 올린 만큼 짝 라벨을 그쪽으로 보냈습니다. 그래서 n-gram 단독 이득(P0-a·b)이 아니라 **블렌드 뒤 방향**을 본 fit 전에 싸게 봅니다.
- 순서: P0-a와 P0-b가 참일 때만 합니다(거짓이면 이미 기각). P0-sel로 고른 판으로 Y0을 prepare(캐시 `out/v14/H11/Y0/`, 본 실행이 그대로 다시 씀)하고, **fold 0만** fit합니다(`fit_bal(cache, R0, only_folds=[0])`, R5와 같은 경로). 결과는 `out/v14/H11/Y0/fold0_oof.npz`(본 OOF 파일과 따로).
- 섞은 n-gram: ng_mix = C0 OOF(`out/pool/ngram_oof_n5000_bal.npz`)에서 fold 0 행만 Y0 fold 0 OOF로 바꾼 것. Blend(ng_mix, LoRA v9, DeBERTa H4) → 블렌드 0.6 / 0.2 / 0.2 → 회사 게이트 → Sinkhorn(2,699행 전체, h1lib, 6장과 같음). 같은 계산을 C0로도 합니다.
- **P0-c 값** = fold 0 행에서 SK BA(ng_mix) − SK BA(C0). **P0-c: 값 ≥ 0**(참). 근사라서(T_ng는 ng_mix 전체로 다시 맞추고, fold 0 행의 게이트 LR은 fold 1~4의 C0 로짓으로 학습됨) 문턱을 0으로 둡니다. fold 0은 약 540행이라 지문 1개 ≈ BA 0.002입니다.
- 함께 적음(판정에 안 씀): fold 0의 M0·M2 Δ, 6쌍 상호 오답(SK) Δ, 7개 라벨 SK recall Δ, 바뀐 지문·고침·망침.
- 비용: prepare 약 8분 + fold 0 fit 약 6분(추정). 점검 작업에 넣습니다(10장).

- **최종 P0 = P0-a 그리고 P0-b 그리고 P0-c.** 하나라도 거짓이면 본 fit 없이 기각입니다.

- 사후 P0(본 fit 뒤, 판정에 안 씀): 18라벨 n-gram 단독 OOF에서 6쌍의 쌍 AUC(두 라벨 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC)와 같은 프롬프트 짝 정확도(v14-H3 5.1 정의), V11·C0·C1·Y0·Y1·YQ0.

## 6. 지표

- v14-H3 `design.md` 5.1과 같습니다: **SK (주)** = 게이트 + Sinkhorn OOF BA(ρ 0.35, n_iter 10, damping 0.5, h1lib), M0 = n-gram 단독, M1 = 블렌드, M2 = 게이트 뒤. 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py `BOOT`와 같은 표본), fold별 판 효과 부호. **G2 test 경로**: v14-H7 `sim_h7.py`(= v14-H3 `sim_h3k.py`)를 복사해 군만 V11 · C0 · C1 · Y0 · Y1 · YQ0으로. **Δ̄** = P 6개(m18, m12, m9, m6, m3, mvar) 시나리오 평균 판 효과 Δ의 평균, **P7 최솟값** = P 7개(+ imb) 시나리오 평균 판 효과 Δ의 최솟값.
- 쌍 표: 5장의 6쌍(게이트 뒤, SK, test 경로 m18)의 상호 오답, 두 recall, 쌍 AUC. 6쌍 합. 8쌍 표(v12 pair_table)와 8쌍 합, 전체 오답.
- 라벨: 7개 라벨 SK recall(판 효과 Δ), **손대지 않은 11개 라벨**(7개 밖) SK recall 평균의 판 효과 Δ.
- **짝 손실 표**(S1 지시, 부 지표, v14-H3 교훈): 6쌍마다 두 라벨의 SK recall Δ와 A→B, B→A 오답 수 Δ(게이트 뒤, SK, m18). 짝 라벨(glm-5.3, glm-5.3-flash, opus-4-8, sonnet-5 등)의 recall이 줄어 이득이 옮겨 가기만 했는지 봅니다. 한 줄 요약: "recall이 오른 라벨 수 / 내린 라벨 수(7개 중), 내린 라벨 Δ 합".
- 진단(판정에 안 씀): D1 2장 점검 단계별 행 수, 라벨·출처별 단어 수 평균, em dash 비율, 더한 행의 `prompt_canon`이 기본 표본 같은 라벨 프롬프트와 겹치는 비율. D3 표본·fit 정보(라벨별 행 수·행 가중치, 특성 수, liblinear 반복 수, fold별 분, 최대 메모리, T_ng). D4 C0 → Y0 고침·망침(SK), 그중 7개 라벨 정답 지문. D5 Y0 − V11(참고). D6 YQ0 − Y0, YQ0 − C0(SK, M2, Δ̄).

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

Δ는 4장 판 효과 Δ(두 시드 짝 평균)입니다. 문턱 +0.0040은 S1 지시값입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 5장 P0-a 그리고 P0-b 그리고 5.1 P0-c | 참 | 거짓이면 본 fit 없이 기각 |
| **C1 (주)** | Δ_SK, P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.0040**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C2** | G2 test 경로 P 6개 Δ̄ | **> 0** | 채택 조건 |
| **C3** | G2 test 경로 P 7개 시나리오 평균 Δ의 최솟값 | **≥ −0.0030** | 채택 조건 |
| C4 | Δ_SK(Y0 − C0) > 0 그리고 Δ_SK(Y1 − C1) > 0 | 참 | 채택 조건 |
| C5 (부) | 손대지 않은 11개 라벨 SK recall 평균 Δ | ≥ **−0.005** | 채택 조건 |

결론 규칙:
- **채택(LB 후보)**: P0와 C1 ~ C5 모두 참. → 9장 후보를 만들고 S1에 `worker_done`으로 올립니다.
- **기각**: P0 거짓, **또는** Δ_SK ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.
- 표본·fit·평가가 끝나지 못하면 판정하지 않고 `failed`로 보고합니다. Y1이 없으면 C4를 볼 수 없으므로 최대 보류입니다. YQ0이 없어도 판정에는 영향이 없습니다.
- 꼭 보고(조건 아님): 6쌍 상호 오답(게이트 뒤, SK, m18)과 쌍 AUC, 7개 라벨 recall(특히 fable-5), 6장 짝 손실 표, YQ0 − Y0.
- **쌍 AUC는 올랐는데 BA가 안 오르면**: "n-gram 단독 6쌍 평균 쌍 AUC Δ > 0이고 Δ_SK ≤ 0"을 한 줄로 적습니다.
- 가설의 부분 주장 "fable-5 · GLM 오답이 준다": fable · glm-5.3 + fable · flash SK 상호 오답 합의 판 효과 < 0이고 두 시드 짝 모두 줄면 "지지", ≥ 0이면 "지지 안 됨", 그 밖은 "불분명".

## 8. 라이선스와 대회 규칙 (외부 데이터)

| 항목 | 내용 |
|---|---|
| 데이터셋 | Kaggle `ystsuji/ntl-stage1-pool-union-meta`(공개, 판 3, 2026-12-02), 라이선스 **CC-BY-SA-4.0**. 로컬 `data/aug_pairs/ystsuji_pool_union/ntl_stage1_pool_union.parquet`, 메타 `out/aug_pairs/v14_meta/ystsuji/dataset-metadata.json` |
| 쓰는 부분 | `pool_origin == claude_code_gen`(작성자 자체 생성, `source` = `self/claude-code-cli`, 행 `pool_license` = "own generation (Claude Code subscription)")와 nlm_pool_v5 중 `maniceet/name-that-llm-openrouter-openai-generations`(행 `pool_license` = "MIT (nlm-matched-clean)", 원 출처 `dhruvtibarewal/nlm-matched-clean`) |
| 대회 규칙 6.a | 외부 데이터는 모든 참가자가 비용 없이 같은 조건으로 쓸 수 있게 공개된 것이어야 합니다. 이 데이터셋은 Kaggle 공개 데이터셋이라 해당합니다. 호스트 답변 #752084(2026-10-29): "Public community datasets on Kaggle (including those generated via the proxy) are fine to train on." |
| 대회 규칙 6.b | 우리 쪽 비용 $0(내려받기만). 생성 비용은 작성자 부담이라 우리 "합리적 비용" 판단과 무관합니다. Kaggle Benchmarks 프록시 생성분이 아닙니다(Claude Code CLI, OpenRouter). |
| 대회 규칙 4.a.2 | train 지문·프롬프트를 외부로 보내지 않습니다(내려받은 데이터만 씀). |
| 대회 규칙 5.b, 2.8 (재현성, 입상자 의무) | 데이터셋 이름·판·내려받은 날짜·파일 md5, 쓴 행의 원 `id` 목록(`add_rows.parquet`의 `src_id`), 필터(S5 F2, 2장 점검)를 기록합니다. |
| CC-BY-SA-4.0 의무 | **저작자 표시**: 노트북·Kaggle 데이터셋 README에 데이터셋 이름, 작성자 `ystsuji`, 라이선스, 링크를 적습니다. **동일조건(SA)**: 이 행을 담은 데이터셋을 공개하면 CC-BY-SA-4.0으로 공개해야 합니다. 커널용 Kaggle 데이터셋은 비공개로 만들고(배포 아님), 공개할 때는 CC-BY-SA-4.0을 붙입니다. 학습된 n-gram 모델·예측 파일에 SA가 미치는지는 해석이 갈립니다(추정: 학습 사용은 개작물 배포가 아님). 입상해 코드·데이터 공개 의무가 생기면 같은 라이선스로 공개합니다. |

## 9. 채택되면: v14 후보 (커널 준비까지만)

1. 비공개 Kaggle 데이터셋 `blkbeansoymilk/ntl-ystsuji-add-v14h11`(새로 만듦, 기본 비공개, `--public` 쓰지 않음): `add_rows_v14h11.parquet`(2장 행, 고른 fable 판; `text`, `model`, `origin`, `src_id`)과 README(8장 저작자 표시·라이선스·필터). 업로드는 expq `cpu` 작업.
2. 노트북 `name_that_llm_v14_H11.ipynb` = `name_that_llm_v11.ipynb`의 n-gram 셀 표본 줄 뒤에 추가 두 줄(3장 2번), 풀 가중치 한 줄을 3장 3번 식으로, 셀 0 머리말 한 줄. 생성 도구 `analysis_v14/H11_ystsuji_pool/make_v14_H11.py`(끝에 v11과 코드 셀 줄 단위 diff 출력). 다른 셀은 그대로.
3. 커널 폴더 `analysis_v14/H11_ystsuji_pool/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v14-h11`, `"is_private": true`, `dataset_sources`에 위 데이터셋 추가, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게), 노트북 사본(바이트까지 같음).
4. 로컬 점검: 후보 노트북 n-gram 셀을 `pool_oof.run_notebook`으로 감싸 뽑은 표본·fold 0 OOF = Y0(최대 절대 차이 ≤ 1e-6).
5. **커널 push·실행, 대회 제출은 하지 않습니다.** S1이 정합니다.

## 10. 비용과 실행

- CPU만. GPU·Colab·인터넷 없음.
- expq 작업 두 개(같은 로그 경로를 함께 쓰지 않음):
  1. **점검** `run_h11.sh check`: 2장 점검·`add_rows.parquet`, R0·R2~R5, 결정성, P0 60회(프로세스 4개), selftest, (P0-a·b 참이면) Y0 prepare + fold 0 fit + P0-c. 예상 약 45분. `est_mem_gb` 9.5, `est_cores` 4, `timeout_h` 3.
  2. **본 실행** `run_h11.sh` (최종 P0(a·b·c) 참일 때만 냄. `p0.json`의 최종 P0가 거짓이면 스크립트가 종료 코드 3으로 멈춤): prepare·fit Y0(점검 작업의 Y0 캐시가 있으면 prepare는 건너뜀) → Y1 → YQ0, 평가, 시뮬레이션. 예상: 군마다 prepare 약 8분 + fit 약 32분(v11-H9 96,403행 26분에서 행 수 비례, 추정) × 3 + 평가·시뮬레이션 약 15분 ≈ 2.3시간. 최대 메모리 추정 9GB(v11-H9 96,403행 8.01GB에서 비례) → `est_mem_gb` 9.5, `est_cores` 4, `timeout_h` 6.

## 11. 파일

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H11_ystsuji_pool/design.md`, S3 스펙 `spec_S3.md` |
| 코드(S3) | `h11_pool.py`(추가 행·점검·P0·prepare·fit, v14-H7 `h7_pool.py` 복사), `h11_eval.py`(`h7_eval.py` 복사), `sim_h11.py`(`sim_h7.py` 복사), `run_h11.sh` |
| 로그 | `analysis_v14/H11_ystsuji_pool/logs/` |
| 결과 요약 | `analysis_v14/H11_ystsuji_pool/result.md` (S3, 숫자는 로그에서 그대로, 판정은 S2) |
| 산출물(git 제외) | `out/v14/H11/` (`add_rows.parquet`, `lowfid_rows.parquet`, `input_1118/`, `samples/`, `Y0/`·`Y1/`·`YQ0/` 캐시와 OOF, `p0.json`, `scores.npz`, `sim_runs.csv`, `selftest/`) |
| 판정 | `EXPERIMENTS.md` "실험 14-H11" (S2) |
