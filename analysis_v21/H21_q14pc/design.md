# v21-H21 design: q14v5 정직 OOF 특징 · prm을 PC 3060에서 (fp16 두 층 묶음, 결과 전)

- 2026-12-13 03:3x KST. T1 v21-H21 (task task_5db208b29473, dispatch ctx_1513fa13e3f5). 상위 S1(ctx_e33261833b1a).
- 근거: v21-H18 안정성 STABLE → v21-H20 A안(q14v5 OOF prm). H20은 Kaggle 판(ctx_ba8df7aac4b3, push는 S1이 정함). 이 카드는 같은 산출물을 **PC에서** 만듭니다.
  - 막힌 까닭: q14v5는 Qwen3-14B-Base keep 27, fp16 24층(+embed)이 약 17GB라 3060 12GB에 한 번에 안 올라갑니다.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 바로 아래 판은 Av734oof(H18, LB 대기).
- 외부 가중치: `Qwen/Qwen3-14B-Base`(HF 공식, Apache 2.0, revision `0b0bd3732e2c374d483664439ea334928b65f304`, 8조각 29.55GB). 어댑터는 A가 이미 쓰는 `dhruvtibarewal/nlm-l24-adapters-v5`(MIT) q14v5_f0..f4 · q14v5(서버 `out/v20/H15/adapters_v5`, sha `adapters_q14v5.sha256`).
- 닫힌 길 grep(R73, hypotheses_v21 H1 ~ H20): PC 14B는 H18 줄에서 "17GB > 12GB"로 빠졌을 뿐 잰 적 없습니다. 8bit · NF4 · CPU 넘김(accelerate offload)은 쓰지 않습니다.

## 1. 바꾸는 요소 하나 · 방법
- **요소**: q14v5 특징을 세는 기계(T4×2 `device_map='auto'` 한 번 forward → PC 3060에서 층 묶음 둘로 나눈 forward). 수식 · dtype · 배치 · 병합 순서는 A 셀 24 `l24_predict` featurize 그대로입니다.
- `feats_q14.py`(H16 `feats_q8.py` 꼴, A 셀 24를 옮김):
  - 묶음 A = 층 0 ~ 11, 묶음 B = 층 12 ~ 23(둘 다 fp16, 약 7.9GB). 층 24 ~ 26은 LAYERS(최대 24)에 안 닿으므로 세지 않습니다(A의 hs[24]는 keep 27이라 final norm 전 값).
  - 둘 다 `AutoModel.from_pretrained`(num_hidden_layers 12)로 짓고, B는 조각 파일에서 층 12 ~ 23 무게를 이름 바꿔 덮어씁니다(bf16 → fp16 캐스트는 from_pretrained와 같음). embed는 CPU에서 찾아(gather, 정확) `inputs_embeds`로 넣습니다. 두 묶음 모두 `norm = Identity`.
  - 한 번에 한 묶음만 GPU에 둡니다. 행 묶음(≤ 896행)마다 A로 hs[2,4,6,8,12]를 풀링하고 hs[12] 전체(fp16, 바이트 그대로)를 CPU에 둡니다. 그다음 B로 바꿔 `inputs_embeds = hs[12]`로 hs[16,20,24]를 셉니다.
  - LoRA: A처럼 W += ((B@A)·scale).to(fp16)을 **GPU에서**, 어댑터 순서 f0 → f4 → full로 병합 · 되돌림합니다(무게 표류 순서도 A와 같음). 층 24 ~ 26 키는 건너뜁니다.
  - 비유한 배치는 A처럼 그 배치를 두 묶음 모두 bf16으로 다시 셉니다(`to(bf16)` → `to(fp16)`).
  - bs 8, max_len 384, 길이 정렬 배치, 첫 토큰 가림, 층별 LayerNorm(heads norms), `allow_fp16_reduced_precision_reduction = False`(A 셀 24와 같음).
- 세는 행(어댑터 순서 = A):
  - q14v5_f0 · f1: **전체 행**(자기 fold 행 + H20 대리용 나머지 행).
  - q14v5_f2 · f3 · f4: 자기 B0 fold 행.
  - q14v5 full: 전체 2,699행.
- 추가(시간 가드, 주 산출물 뒤): q8v5_f0..f4 자기 fold 행(H16 `feats_q8.py` 그대로) → H20 대리의 Zoof8.
- `oof_prm14.py`(H18 `oof_prm.py` 꼴): prm_q14v5_oof = gauss.fit(Zoof14, y(A 라벨 순서), prompt_id, 셀 24 cfg). H11 꼴(anchor = Zoof14[[0,1]] · mx · sx · W · m · lam)로 씁니다.

## 2. 문턱 (결과 전 고정)
- **S0 나눔 자기 점검(14B 전에)**: Qwen3-8B-Base + q8v5_f0, 48행, keep 24, no_final_norm. 한 번 forward(GPU에 다 올림) 대 12 + 12 나눔 forward의 특징 **max abs 차 ≤ 1e-4**(기대 0). FAIL이면 14B를 띄우지 않고 멈춥니다.
- **S1 PC 대 T4(주, H18 꼴)**: PC full 특징으로 맞춘 in-sample prm과 H11 T4 `prm_q14v5.npz`(sha `2dc295ca…`)로 train 2,699행을 점수 매깁니다(프롬프트 묶음, T 3, PC full 특징). gauss **argmax 일치 ≥ 0.995**.
- **S2 K0 코드 일치**: f_k 특징 × heads plain argmax 대 저장된 `judge_q14v5/q14v5_oof_B0.npz` 로짓, fold k 행에서 **모든 fold ≥ 0.97**(H16 K0 문턱).
- 참고(문턱 없음): PC full 행 0 · 1 대 T4 anchor max abs · 상대 L2. H20 anchor 관문은 ≤ 1e-3입니다. PC는 다른 GPU라 넘을 수 있고, 그래서 주 문턱은 S1입니다.
- **PASS = S0 ∧ S1 ∧ S2** → prm_q14v5_oof.npz를 H20 단계 4 입력으로 넘깁니다. 대리 판정(PASS 4조건)과 LB 문턱은 H20 design 3.2 · 4장 그대로이고, 판정은 S1이 합니다.
- S1 또는 S2 FAIL이면 PC prm은 쓰지 않습니다. H20 Kaggle 판으로 돌아갑니다.
- 8bit · NF4는 쓰지 않으므로 그 문턱은 없습니다.

## 3. 예산 · 시간 · 디스크
- PC 받기: 14B 29.55GB(승인 ≤ 30GB). 03:25 받기 시작 시 df 60 %, 끝나면 약 72 %로 추정(246G 디스크). run 스크립트는 df ≥ 75 %면 멈춥니다.
- PC GPU 추정: 14B 24층 약 7.9B 매개, H18 q8 실측(0.077 s/행 · 8B 24층)의 1.7배로 약 0.13 s/행.
  - 행 수 2,699(full) + 2,699(자기) + 2 × 2,160(대리) ≈ 9,700행 → 약 21분.
  - 묶음 바꾸기 약 20번 × 약 5 s, 올리기 2번 약 3분, S0 약 3분, q8 추가 약 4분.
  - 합 약 35분(추정). **상한 2.5h**(스크립트 HARD), 승인 3h 안.
- PC RAM: CPU 쪽 묶음 7.9GB + embed 1.6GB + hs[12] 묶음 ≤ 3.5GB + 프로세스 약 3GB ≈ 16GB < 23GB.
- 서버 CPU: 짧은 문법 점검만(`nice -n 10`).
- 삭제: q14 특징 npy(float32, 약 2.7GB)와 q8 특징(약 0.9GB)은 H20 대리가 쓰면 그 뒤에 지웁니다. 대리를 안 쓰기로 S1이 정하면 바로 지웁니다. 베이스 모델은 남깁니다.

## 4. 끝 표시
- PC `out/v21/H21/run.log`: `== H21 DONE <PASS|FAIL> …` / `== H21 FAIL: <까닭>`.
- 산출물 `out/v21/H21/{prm_q14v5_oof.npz,oof_prm14.json,selftest.json,feats_info.json}`, 특징 `out/v21/H21/feat/`.
