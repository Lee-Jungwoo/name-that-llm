# v21-H57 결과: H55 q8v7 PC 판 고침 → 정직 OOF 재현 PASS(단독 0.6209), Bq 위 Δ 0.0000(nested 몫 0) → FAIL

판정 입력: q8v7 정직 OOF(GK 분할, 2,699행) 단독 BA 0.6209(저자 0.621, G1 [0.591, 0.651] 통과) | Bq 위 Δ **+0.0000** [0.0000, 0.0000] 2SD 0.0000, nested 몫 [0, 0, 0, 0, 0], 고침 0 / 망침 0 → **FAIL(Δ ≤ 0, design 2.3 문턱 그대로)** | 참고: B 위 −0.0033 [−0.0067, −0.0004] 고침 2 / 망침 11, lora24 가드 +0.0000, 낮은 확신 25 % +0.0000

- design `e889713`(결과 전, 문턱 = H55 design b349c8e · bd12de3 2.2 · 2.3 그대로). 고침 + R80 dry-run도 같은 커밋.
- 고침: `probe_l24.py` 적재를 v21-H16 feats_q8 꼴(device_map {'': cuda:0} 한 장치 · set_grad_enabled(False) · requires_grad_(False) · meta 0 · 장치 하나 · 층 수 · 병합 수 assert), `--embed_cpu 1` 거부. `run_pc55.sh` `--device cuda:0` · 이전 로그 .prev.
- R80 가짜 Qwen3 CPU dry-run PASS(`logs/tiny_dryrun.log`: 20/20, f0 = f1 최대 차 0.0018, 확률 합 오차 2.4e-7).

## PC 실행 (`logs/pc_run_q8v7.log`, `logs/pc_probe_q8v7.log`)
- S1이 11:49:56 띄움(git e889713), GPU 기다림 0분, 적재 `loaded on cuda:0, layers 24, dtype torch.float16` · `gpu0:10.5GB`, 최고 10.16 GiB.
- 20단위 모두(쿼터 4 × 어댑터 5), 단위 51 ~ 53 s(0.076 ~ 0.079 s/행), bf16 다시 0, 건너뛴 키 0. `== H55 PC DONE q8v7 20 quarters_full 4 stopped ''` 12:07:30, **탐침 17분**(GPU ≤ 0.35h, 승인 1.25h 안).
- 중간 점검(단위별, 자기 fold 행 섞임이라 학습 행 포함): 쿼터 0 f0 acc 0.7807 · 쿼터 1 f2 0.8133 · 쿼터 2 f1 0.8119 · 쿼터 3 f4 0.7908.

## 판정 사슬 (서버 CPU)
- `analysis_v20/H7_v5fold/judge.py` (`logs/judge_q8v7.log`): 공식 · B0 아님, **GK 일대일 · 차이 [0.1383, 0.1604, 0.1223, 0.1172, 0.1201] ≥ 0.1 · 순도 1.000 → "fold 다름 PASS(GK)"**, R은 순도 0.713 아님. OOF 2,699행 plain acc 0.6210.
- `measure_h55.py q8v7` (`analysis_v21/H55_foldoof/logs/measure_h55.log`, `measure_h55.json`): B 0.7109 · Bq 0.7309 재현.
  - 단독 0.6209, Bq와 일치 0.7336, 오류 φ 0.5749, Bq 틀림 · q8v7 맞음 117행(Bq 틀린 행 정확도 0.1612), 누수 경보 없음. B0 fold별 0.6019 · 0.6171 · 0.6278 · 0.6333 · 0.6241.
  - B 위: 몫 [0.7, 0, 0, 0, 0.1], 0.7109 → 0.7076, **−0.0033** [−0.0067, −0.0004], 고침 2 / 망침 11, f 0.0048.
  - **Bq 위: 몫 [0, 0, 0, 0, 0] → Δ 0.0000** — nested가 다섯 fold 모두 몫을 주지 않음. Gemini 4 · GLM 2 무리 Δ 0, 낮은 확신 25 % 0, lora24 가드 0.
- 읽기(추정): 같은 베이스(Qwen3-8B L24) q8v5 · q14v5가 이미 B 척추에 있어 q8v7은 새 정보가 없음 — H55 design 1절 반대 근거(같은 크기 · 계열 판독기 Bq 위 0 아래)와 같은 꼴. "≤ 9B LoRA24 공개 fold 어댑터" 갈래 중 Qwen 쪽은 닫음 제안; glm9v3(H24 Colab)은 다른 백본이라 별개.

## 삭제함
- 서버 `out/v21/H57/`(가짜 tiny 베이스 · 어댑터 40 MB + accelerate pylib 3.5 MB), 서버 `out/v21/H55/pc_in/q8v7_f0..f4` + `SHA256SUMS_q8v7`(5 × 116 MB = 580 MB), PC 같은 경로 580 MB(H55 design 3절 "PASS 아니면 지움"; PC df 66 → 65 %).
- 남김: `out/v21/H55/pc/q8v7_lp.npz`(1 MB) · `out/v21/H55/judge_q8v7/`(정직 OOF `q8v5_oof_GK.npz`, M 표, fold_GK.csv) · 로그. PC의 이전 FAIL 판 `*.prev1213-114956`(로그 · 빈 npz 1 MB)은 남김. glm9v3 어댑터는 H24가 씀.
