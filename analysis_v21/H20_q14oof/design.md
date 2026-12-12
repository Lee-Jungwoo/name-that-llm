# v21-H20 design: A안 — q14v5 gauss prm도 정직 OOF 맞춤 (Kaggle T4 특징, 결과 전)

- 2026-12-13 03:3x KST. T1 v21-H20 (task task_4aad38d44feb, dispatch ctx_ba8df7aac4b3). 상위 S1(ctx_e33261833b1a).
- 근거: v21-H16 카드 3 PASS(경계, q8v5 쌓기 Δ +0.0032 [+0.0009, +0.0060]) → v21-H18 B안(q8v5만, 제출 59766705 채점 중) → H18 안정성 P0 **STABLE**(PC 03:16, 9b18998 문턱; S1 전달: m3 W0.073 Δ +0.0032 [+0.0007, +0.0059], 반복 20 중 85 % ≥ 0, W · cfg 변형 모두 참) → 문턱대로 A안.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 바로 아래 판은 Av734oof(H18, LB 대기). R48: H18 LB가 이 판 제출 전에 나오면 그 값을 4장에 덧붙인 뒤 진행합니다. H18 LB ≤ 0.732면 H18 design 4장대로 A안도 닫습니다.
- 외부 가중치: 새것 없음. A가 이미 쓰는 `dhruvtibarewal/nlm-l24-adapters-v5`(MIT; q14v5_f0..f4 · q14v5 · q8v5_f0..f4), `qwen-lm/qwen-3` 8b-base · 14b-base(Apache 2.0)를 읽기만 합니다.
- S1 03:3x: PC 판 H21(ctx_1513fa13e3f5)이 나란히 q14v5 OOF 특징을 셉니다. 이 카드는 Kaggle 판 설계 · 빌드까지 하고, **push는 S1이 정합니다**(Kaggle 칸이 H12 05:4x 뒤에 남).

## 1. 가설 · 바꾸는 요소
- 가설: A의 gauss 머리 가운데 몫이 큰 q14v5(0.70)도, in-sample 특징(full 어댑터로 읽은 train) 대신 정직 OOF 특징(각 행을 안 본 fold 어댑터 f_k로 읽음)으로 맞추면 test에서 덜 어긋나 LB가 오릅니다.
- **바꾸는 요소 하나**: Av734oof(H18)의 q14v5 prm 파일(in-sample → OOF). q8v5 prm(H18 OOF, PC)과 키 · cfg · T · Zte · 무게는 그대로입니다.

## 2. Kaggle 특징 커널 `ntl-v21-h20-q14oof` (H11 trpre 꼴, A featurize 그대로)
- 입력은 H11 K1과 같습니다(competition, adapters-v5, Qwen3 8B · 14B Base). ipynb `metadata.kaggle` T4 깨끗한 블록, 비공개, docker 고정 없음.
- 특징 코드 `feats_k.py`: A 셀 24 `l24_predict` featurize를 옮깁니다(H16 `feats_q8.py` 꼴). LAYERS 2..24, max_len 384, 첫 토큰 가림, 층별 LayerNorm(heads norms), fp16, 비유한 배치는 bf16로 다시, LoRA 병합(W += BA·scale) 뒤 되돌림, meta.json이 있으면 A처럼 머리 순서를 바꿉니다.
  - q14v5: keep 27, bs 8, `device_map='auto'`(T4 두 장에 나눔, A와 같음).
  - q8v5: keep 24, bs 16, cuda:0 한 장.
- 세는 행(순서 = 쓰임 우선):
  1. **q8v5_f0..f4: 자기 B0 fold 행만**(2,699행). 대리의 q8v5 OOF 항과 참고 점검(T4 OOF prm 대 H18 PC prm)에만 씁니다. 배포 prm은 H18 것을 그대로 둡니다.
  2. **q14v5_f0..f4: 자기 B0 fold 행**(2,699행) → 배포용 Zoof14.
  3. **q14v5 full: A 배치(길이 정렬, bs 8)에서 행 0 · 1이 든 배치만**(≤ 16행). anchor 점검용입니다.
  4. **대리용: q14v5_f0 · f1(필수), f2(시간 가드)의 나머지 행**(각 2,159 또는 2,160행). 시간 가드: f2는 노트북 시작부터 지난 시간 + 400 s ≤ 2,100 s일 때만 셉니다.
- full 전체 행(2,699행)은 세지 않습니다(브리프 "+ full 특징"과 다름). full 특징은 "in-sample prm 재현" 점검에만 쓰입니다. 그 길은 H11 K2에서 비트 단위로 같다고 확인했습니다. 대신 위 3번 anchor 점검과 아래 K0으로 코드 일치를 봅니다. 그렇게 아낀 약 440 s로 대리용 fold 어댑터 전체 행을 셉니다.
- 저장: Zoof14 float32(442 MB), Zoof8 float32(354 MB), 대리 f_k 나머지 행 float16(각 177 MB), heads(plain · centered), feats_info.json. 합 약 1.2 ~ 1.4 GB입니다. 서버에 받아 맞춘 뒤 특징은 바로 지웁니다.
- 끝 표시 `== H20 FEATS DONE ==`, 실패 `H20 FEATS FAIL`.
- **GPU 추정**: q8 올리기 + 2,699행 약 5분, q14 올리기 약 2분, q14 자기 행 440 s, 대리 2 ~ 3벌 × 351 s(H11 K1 0.163 s/행), 저장 1분. 합 약 0.45 ~ 0.55h(+ 노드 부팅). expq timeout 1.5h(대기 포함).

## 3. 점검 · 판정 (서버 CPU, `nice -n 10`, 결과 전 고정)
### 3.1 관문 (FAIL이면 멈추고 S1에 보고)
- **K0 코드 일치**: fold 어댑터 f_k 특징 × heads plain의 argmax가 저장된 B0 OOF 로짓(`out/v20/H7/kaushik_ref/judge_{q14v5,q8v5}/*_oof_B0.npz`)과 fold k 행에서 일치하는 비율이 **모든 fold, 두 판독기에서 ≥ 0.97**(H16 K0 문턱 그대로).
- **anchor**: full 어댑터 행 0 · 1 특징 대 H11 prm_q14v5 anchor max abs 차 **≤ 1e-3**(H11 K2 (a) 문턱).
- 참고(문턱 없음): T4 Zoof8로 맞춘 OOF prm 대 H18 PC OOF prm, train 2,699행 gauss argmax 일치. 0.99 아래면 result에 적고 S1에 알립니다.

### 3.2 대리 판정 `proxy_h20.py` (H16 gauss_oof · H18 gauss_stab 꼴)
- 데이터: load_base(L_A = B0 q14v5 · q8v5 · ll8v5 등가중, y ntl_eval 순서), 프롬프트 군집. 대리 fold K_P = 전체 행을 센 fold(f0 · f1 · (f2)).
- fold k ∈ K_P마다 I = fold ≠ k, H = fold == k:
  - p8 = fit(Zoof8[I])(q8 OOF, 공통 항). p14B = fit(Z14_fk[I])(in-sample, A 꼴 = 기준). p14C = fit(Zoof14[I])(후보). cfg = 셀 24(d 128 …), T1 = Tg = 3.
  - 평가: 반복 20번(시드 300 + 7r + k), 프롬프트마다 m = 3행, 그 묶음으로 gauss scores.
  - **기준 = L_A + 0.073·S8 + W14·S14B, 후보 = L_A + 0.073·S8 + W14·S14C**, W14 = 0.70 / 3.0 × 1/3 = **0.0778**(H16 W_G와 같은 A 비례 규칙: q14v5 gauss 0.70 / plain w 3.0 × L_A 몫 1/3).
- **PASS = 넷 모두**(H18 STABLE 꼴):
  - (i) 합친 Δ > 0이고 프롬프트 군집 bootstrap 95 % 아래 끝 > 0.
  - (ii) 반복별 Δ ≥ 0 비율 ≥ 0.70.
  - (iii) W14 × 0.5 · × 2 모두 Δ > 0.
  - (iv) q8 항을 뺀 쌓기(L_A + W14·S14)에서도 Δ > 0.
- (i)의 Δ ≤ 0이면 **FAIL**(A안 닫음, 커밋 안 함). 그 밖은 **WEAK**(커밋 안 함, S1 결정; 기본값 = H18 LB를 기다림).
- 참고(문턱 없음): gauss 단독 Δ, 기준 − L_A, fold별 Δ, 고침 · 망침.
- 대리 fold가 2개 아래면(시간 가드 · 실패) **미결** → 결정 요청.

## 4. PASS 뒤 빌드 · LB 문턱
- prm: `fit_prm.py`가 prm_q14v5_oof = gauss.fit(Zoof14, y(A 라벨 순서), prompt_id, 셀 24 cfg)를 맞추고 H11 꼴(anchor = Zoof14[[0,1]] · mx · sx · W · m · lam, dtype 같음)으로 씁니다(H18 oof_prm.py 꼴).
- 데이터셋 `blkbeansoymilk/ntl-v21-h20-oofprm2-ds`(새 비공개, CC0-1.0): H18 manifest + prm_q8v5_oof.npz(H18 바이트 그대로) + prm_q14v5_oof.npz. manifest q14v5 항목은 prm · prm_sha256 · info · `fit_src: oof` · fit_env만 바뀝니다. 키 둘은 H11 값 그대로입니다. **두 항목 모두 fit_src = oof**입니다.
- 커널 `blkbeansoymilk/ntl-v21-h20-oofprm2-av734`(Av734oof2): H18 kernel_Av734oof에서 셀 3 점검 슬러그 한 곳, kernel-metadata id · title · code_file · dataset_sources 한 항목만 바꿉니다. 셀 24 · 27은 바이트 같고 ipynb `metadata.kaggle`는 T4 블록입니다. FAST_COMMIT(GPU 약 0.1h) 끝 표시는 H18과 같습니다(`rows: [245586]`).
- 제출 요청서는 S1이 냅니다(12-13 UTC 칸).
- **LB 문턱(결과 전, S1 제출 1회)**: **≥ 0.736 채택 · > 0.734(= 0.735) v22 기준 교체 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음.**
- 읽기 한계: 채점 노드 키(torch 2.11.0+cu130 · transformers 5.20.2 · Tesla T4)가 다르면 live in-sample 길이라 Av734p20과 같은 바이트입니다(H18과 같음).

## 5. 장부 (R43) · 예산
- 채점 런 시간: prm 파일만 바뀌므로 Av734oof와 같습니다(train 패스 없음 0.167h 아낌 그대로). V1 덮개 변화 0 → 20 % 문턱과 무관합니다.
- 예산: Kaggle GPU ≤ 0.8h(특징 ≤ 0.6h + FAST_COMMIT 0.1h), 서버 CPU ≤ 1h(`nice -n 10`, 2스레드), 제출 0, 받기 ≤ 2 GB(df 먼저, 특징은 쓰고 바로 지움).
- 커널 코드 점검: 서버에 torch가 없어 scratchpad CPU venv(torch 2.15 cpu, transformers 5.27)에서 작은 무작위 Qwen3 설정 + 가짜 LoRA로 smoke합니다(행 고르기 · 병합 되돌림 · 저장 꼴 · 시간 가드).

## 6. PC 길 덧붙임 (05:2x, 결과 전; S1 05:15 "PC 결과가 먼저면 그것으로")
- Kaggle 칸 2가 Kaggle 쪽 대기라(q14oof 04:00 ~ 04:37 · q14oofb 04:38 ~ 04:56 QUEUED, probe6도 QUEUED) S1이 v21-H21 PC 판(run_pc21.sh)을 05:15에 띄웠습니다. **PC 끝 표시(`== H21 DONE PASS`)와 Kaggle q14oofc 가운데 먼저 나온 쪽을 씁니다.**
- PC 산출을 H20 꼴로 줄이기: `from_pc.py`(numpy만, PC venv에서 돎) — Zown_q14v5 = fold k 행 ← q14v5_f{k}, 대리 fold = 전체 행을 센 f0 · f1, Zown_q8v5 ← H21 시간 가드 q8 특징, anchor = full 행 0 · 1. 줄인 것(약 1.2 GB)만 서버로 옮깁니다.
- **관문 바꿈(PC 길만)**: anchor ≤ 1e-3(T4 대 T4 코드 일치 문턱)은 PC가 다른 GPU라 참고로만 적고, 대신 **H21 S1(PC full 특징 in-sample prm 대 H11 T4 prm, train argmax 일치 ≥ 0.995, `oof_prm14.json` pc_t4_check = PASS)** 을 관문으로 씁니다(H21 design 2장과 같음). K0(≥ 0.97)는 그대로 다시 잽니다.
- **q8 항이 없을 때**(H21 시간 가드로 q8 특징을 못 셈): 기준 · 후보 = L_A + W14·S14(in-sample / OOF)로 재고, 판정은 (i) · (ii) · (iii) 셋으로 합니다((iv)는 해당 없음). 판정 문턱 값은 3.2장 그대로입니다.
- 배포 prm은 `make_oof2.py --pc`가 PC Zoof14로 맞춥니다(H21 `oof_prm14.py`와 같은 gauss.fit · cfg · y 순서; 두 prm sha가 같은지 result에 적음). manifest fit_env = PC RTX 3060 fp16.
- 대리 fold는 PC 길에서 f0 · f1 둘입니다(f2는 자기 행만).
