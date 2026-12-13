# v21-H57 design: H55 K1 q8v7 PC 판 고치기(meta tensor) → 정직 OOF — 결과 전 커밋

- T1 v21-H57 (task task_226ca0c486b2, dispatch ctx_452c693df540), 12-13 11:4x KST. 상위 S1 ctx_e33261833b1a.
- 가설 · 바꾸는 요소 · 비교 기준 · 문턱 = **v21-H55 design.md 2.2 · 2.3 그대로**(b349c8e · bd12de3, 결과 전 커밋). 이 T1은 실행물만 고침, 문턱 안 바꿈.
  - 재현 관문 G1: judge 분할 찾음 ∧ 그 분할 OOF 단독 BA ∈ [0.591, 0.651](저자 0.621 ± 0.03). 끝난 쿼터 < 2면 미결.
  - PASS = Bq(0.7309) 위 Δ ≥ 2 SD ∧ 95 % 구간 아래 > 0 ∧ 단독 ≤ 0.76 ∧ Bq + lora24 위 Δ > 0. 묶음 = 0 < Δ < 2 SD. FAIL = Δ ≤ 0.
- 외부 가중치: mathleteutd/ntl-two-stage-lora24-members-q8-glm9 `q8v7_f0..f4`(licence other = 베이스 Apache-2.0, sha256은 `out/v21/H55/pc_in/SHA256SUMS_q8v7`), 베이스 Qwen/Qwen3-8B-Base(Apache-2.0). H55와 같음.

## 1. FAIL 원인 (PC `out/v21/H55/pc/probe_q8v7.log`, 12-13 11:33)
- `probe_l24.py` ③ `--embed_cpu 1` → `device_map={'embed_tokens': 'cpu', 'layers': 0, 'norm': 0, 'rotary_emb': 0}` → accelerate hook `send_to_device`에서
  `NotImplementedError: Cannot copy out of meta tensor; no data!` (첫 배치 forward). 추정: 분할 device_map에서 체크포인트에 없는 버퍼(rotary `inv_freq` 등)가 meta로 남아
  층 hook 인자로 넘어감(transformers 5.24.1 · accelerate 1.16.0, PC).
- 같은 PC에서 잘 돈 길: v21-H16 `feats_q8.py` — `device_map={'': 'cuda:0'}` 한 장치, keep 24 fp16 적재 9.79 GiB(`analysis_v21/H16_pcprep/logs/p0_run_pc.log`).

## 2. 고침 (셈은 그대로, 적재만)
- `probe_l24.py`: 적재 = `AutoModel.from_pretrained(..., dtype=fp16, device_map={'': --device})`(기본 cuda:0), `torch.set_grad_enabled(False)`, `requires_grad_(False)`,
  적재 뒤 assert(meta 텐서 0 · 장치 하나 · 층 수 = keep), 어댑터마다 assert(병합 모듈 수 = keep 안 lora_A 키 수). `--embed_cpu 1`은 거부.
  임베딩이 GPU로 와서 `spans_devices` 거짓 → pipelined 대신 단순 배치 순회(A l24_predict의 한 장치 길과 같음).
- `run_pc55.sh`: `--embed_cpu 1` → `--device cuda:0`; 시작 때 이전 시도의 run/probe 로그 · npz를 `.prev<시각>`으로 옮김(끝 표시 혼동 막기).

## 3. R80 서버 CPU dry-run (`tiny_dryrun.py`, `logs/tiny_dryrun.log`)
- 가짜 작은 Qwen3(Qwen3-8B-Base config, hidden 64 · 28층, 진짜 토크나이저, 무작위 fp16) + 진짜 q8v7 키 꼴 가짜 어댑터 5개(0 ~ 27층 → 24 ~ 27 건너뜀 시험, labels 순서 섞음,
  f1 = f0 복사), 진짜 train.csv 앞 48행 · 4 쿼터 · `--device cpu`. accelerate 1.16.0(PC와 같은 판)은 `out/v21/H57/pylib`에만 설치(공용 venv 안 건드림).
- 결과: **PASS** — rc 0, `== H55 PROBE DONE 20/20`, LP 유한, 확률 합 오차 2.4e-7, f0 = f1 최대 차 0.0018(병합 되돌리기 OK), f0 ≠ f2 10.7, 건너뛴 키 기록,
  `loaded on cpu, layers 24`, `--embed_cpu 1` 거부. CPU 약 9분(nice 10).

## 4. 실행 · 시간 · 판정 사슬
- PC(S1이 띄움): `git pull` 뒤 `nohup bash analysis_v21/H55_foldoof/run_pc55.sh q8v7`. 어댑터는 11:03 판에서 이미 PC `out/v21/H55/pc_in/`(sha 통과). 시계 1.0h · 하드 1.25h.
  추정 34 ~ 45분 + 적재 3분(H55 2.1). 중간 점검 = 단위 20개 로그 줄.
- 서버: npz 받아 `analysis_v20/H7_v5fold/judge.py out/v21/H55/pc/q8v7_lp.npz out/v21/H55/judge_q8v7` → `measure_h55.py q8v7`, result는 H55 result.md 덧붙임 + 이 폴더 result.md.
- 자원: 서버 CPU 약 0.2h, PC GPU ≤ 1.25h, 제출 0. 삭제: 판정 입력 뒤 `out/v21/H57/`(tiny · pylib), PASS 아니면 pc_in q8v7 어댑터(H55 3절).
