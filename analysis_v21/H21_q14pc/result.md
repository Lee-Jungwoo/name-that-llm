# v21-H21 result: 안 띄움 (H20 Kaggle 판이 먼저) — 설계 · 코드 · 입력 준비까지

- 2026-12-13 03:24 ~ 04:0x KST. T1 v21-H21 (task task_5db208b29473, dispatch ctx_1513fa13e3f5). design `23ee122`(결과 전 문턱 S0 · S1 · S2), build `80cbd0a`.
- **S1 04:0x 결정**: Kaggle 칸2가 비어 H20 Kaggle 판(q14v5 OOF 특징)을 먼저 냅니다. 그래서 이 PC 판은 **띄우지 않았습니다**. PC GPU 사용 0, 판정 입력 없음.
- 자원
  - PC 받기: Qwen3-14B-Base 29.55GB(HF 공식, rev `0b0bd37`, 03:27 ~ 03:36). df 60 % → 72 %.
  - PC CPU: smoke 몇 초.
  - 서버 CPU: 문법 점검만.
  - Kaggle GPU 0, 제출 0.

## 한 것
- `feats_q14.py`: A 셀 24 featurize를 12GB 카드용으로 옮겼습니다. Qwen3-14B-Base fp16을 층 0-11 / 12-23 두 묶음으로 나눠 한 번에 하나만 GPU에 둡니다.
  - 행 묶음마다 A 묶음의 hs[12]를 CPU에 둔 뒤, B 묶음에 `inputs_embeds`로 넣습니다. embed는 CPU에서 찾고, 두 묶음 모두 norm = Identity입니다(keep 27이라 hs[24]는 norm 전 값).
  - LoRA는 GPU에서 A 순서(f0 → f4 → full)대로 병합 · 되돌립니다. 층 24-26 키는 건너뜁니다.
  - 비유한 배치는 두 묶음 모두 bf16으로 다시 셉니다.
- `oof_prm14.py`: prm_q14v5_oof + S1(PC 대 T4 argmax ≥ 0.995) · S2(K0 ≥ 0.97).
- `run_pc21.sh`: GPU < 1.5GB 기다림, 상한 2.5h, df < 75 %. 단계는 S0 → 14B 특징 → prm → (시간 가드) q8v5 Zoof8입니다.
- **PC CPU smoke**(작은 무작위 Qwen3 27층 + 가짜 LoRA, 지움)
  - 나눔 대 한 번 forward max_abs **0.0**.
  - 여러 어댑터를 거친 full 대 full 하나만 0.0066. A와 같은 fp16 병합 표류이고, 되돌림이 안 되면 약 3이 나옵니다.
  - bf16 다시 길은 강제로 태워서 통과했습니다.
- PC 입력(남김):
  - `out/v20/H15/adapters_v5/q14v5*`(sha `adapters_q14v5.sha256` 일치).
  - `out/v21/H11/ds/prm_q14v5.npz`(sha `2dc295ca…` 일치).
  - `/home/linux/jw/models/Qwen3-14B-Base`(8조각 크기 점검 OK). **S1 지시로 지우지 않습니다.**

## 다시 쓸 때
- H20 Kaggle 판이 실패하거나 PC로 다시 셀 일이 생기면 바로 띄울 수 있습니다: `ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H21_q14pc/run_pc21.sh > /dev/null 2>&1 &'`.
- 예상 GPU 약 35분(추정, 실측 없음). 끝 표시는 `out/v21/H21/run.log`의 `== H21 DONE` / `== H21 FAIL`입니다.
- 특징 `out/v21/H21/feat`은 판정 뒤 지웁니다. S1 03:5x에 H23 FAIL로 "남김" 요청을 거뒀습니다. 스크립트 끝 줄의 "남김" 문구는 손으로 지울 것.

판정 입력: 없음(안 띄움, S1 04:0x — H20 Kaggle 판이 먼저).

## 삭제함
- PC smoke 산출물(`/home/linux/jw/h21smoke*`, 수 MB)과 서버 scratchpad. 큰 중간 파일은 없습니다(특징 안 만듦).
- 베이스 모델 Qwen3-14B-Base 28GB는 S1 지시로 남깁니다.
