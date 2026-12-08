# v18-H1 Colab 실행 절차 (S4용)

v16-H6 colab 도구를 복사해 이름·경로·베이스(Mistral-Nemo-Base-2407)·구조(L27A)를 고친 것입니다. 세션 이름 `ntl-v18h1`, 결과는 `out/v18/H1/`. `out/v15/`·`out/v16/`·`out/v17/`, `data/`에는 쓰지 않습니다. `pgv4-*` 세션은 건드리지 않습니다.
설계 `analysis_v18/H1_nemo12b/design.md`. 요청자: 실험 v18-H1 (dispatch ctx_dd7891fbe664, 상위 S1 ctx_e33261833b1a).

- **GPU: A100 > L4.** 기본은 A100. R15(A100 3연속 거절 또는 60분)이면 L4 VM 하나(`GPUS="L4"`, `STOP_H=min(2.0, 14 − T − 0.1)`), 끝나면 다시 A100. T4는 bf16 학습이라 안 씀.
- **design.md 14장(12-08 16:2x, S1 결정): VM 5 끝나면 새 VM을 잡지 않고 멈춤**(체크포인트 남김). 다시 열 조건: R30 Kaggle 읽기 탐침 ≤ 30분 + 계열 축 새 근거.
- **design.md 13장(12-08, S1 결정): R21′(L4는 T ≤ 7.5h까지)은 풀렸고 GPU 합 상한은 24h.** VM마다 A100 먼저(v17-H1 먼저), 거절이면 L4 2h. `14 − T`라고 적힌 곳은 모두 `24 − T`로 읽습니다.
- **R23 (design.md 12장)**: 곡선 점 5/8의 BA < 0.5307이면 30분 안에 멈추고 요청자에게 알림('약한 판독기', 이어 하지 않음, 받기는 함).
- **GPU 합 14시간 안**(모든 VM의 VM_START ~ 세션 종료, L4 포함). 12-07 S1 결정(design.md 11장): 10h → 14h, A100 가뭄 때는 L4로 계속(v17-H1이 A100을 잡으면 v17-H1 먼저, 이 카드는 쉼).

## 하는 일

| 단계 | 하는 일 | 예상 (추정) |
|---|---|---|
| 준비 | 베이스 `mistralai/Mistral-Nemo-Base-2407`(revision a4477a2f, safetensors 5개 24.5GB, HF 토큰 필요 없음)를 VM에서 받고 sha256 확인, 풀 115MB 올리기, 토큰화 | 약 15~25분 |
| 탐침 (첫 VM만) | P3(8x1, checkpointing 켬)·P2(4x2, 켬), 상한 21.0GiB(L4 호환) | A100 약 3분 |
| Stage 1 | 230,950행 x 1 epoch = 28,869스텝(앞 27층, lr 1e-4, warmup 10%), 30분마다 체크포인트, 곡선 8점 | A100 약 5.9시간 (L4 약 3.6배 느림) |
| Stage 2 | fold 0~4 (seed 42) + T9 fp16 일치 | A100 약 0.6~0.8시간 |

A100 VM 3개 정도(합 약 7.0~8.0시간, 추정).

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v18/H1/work`)

0. **앞 실험(v17-H1) A100 VM에서 바로 잇기(R7)**: 앞 실험 `CHAIN DONE`·받기 확인·그 fetcher·pinger 끔·STOP_AT까지 남은 ≥ 1.0h이면
   `colab exec -s <앞 세션> -f analysis_v18/H1_nemo12b/colab/vm_handover.py` → `HANDOVER OK` 확인(`DISK LOW`면 멈추고 알림) →
   1을 건너뛰고 2·3을 `SES=<앞 세션>`, `VM_START=<앞 VM_START>`, `STOP_H=3.7`, `H9_GPU_USED_H=-(넘긴 시각 − VM_START)/3600`로.
1. GPU 잡기: `S=$S GPUS="A100 A100" bash analysis_v18/H1_nemo12b/colab/get_gpu.sh` — 거절이면 10~15분 뒤 한 번 더(R7).
   **A100 3연속 거절 또는 60분이면(R15, R21)** `GPUS="L4"`로 L4 VM 하나. 잡힌 시각 `VM_START=$(date +%s)`와 GPU 종류를 queue.md에.
2. 받기·깨우기(VM마다 새로, 시작 전에 `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`):
   `REPO=$R S=$S VM_START=$VM_START setsid nohup bash analysis_v18/H1_nemo12b/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
   `S=$S SES=ntl-v18h1 setsid nohup bash analysis_v18/H1_nemo12b/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작:
   `REPO=$R S=$S VM_START=$VM_START STOP_H=<A100 min(3.7, 14 − T − 0.1) / L4 min(2.0, 14 − T − 0.1)> H9_GPU_USED_H=<T> bash analysis_v18/H1_nemo12b/colab/bootstrap.sh`
   (T = 앞 v18-H1 VM들의 GPU 합, 첫 VM은 0.) 정상 출력: `pool: ok ntl_open_pool.parquet 10d1c13b…`, (이어 하기면) `resume …: ok …`, `daemon started`, `started chain VM_START …`.
4. 지켜볼 줄 (`out/v18/H1/vmlogs/<VM_START>/chain.log`, `out/v18/H1/V18H1_<VM_START>.log`):
   - `베이스: 종료 코드 0 | T0 … safetensors 5개 sha256 …`, `V18H1 설정 … -> True`, `T2 백본 config: … 남긴 층 27 / Linear4bit 0 / LoRA 층 108 / 학습 파라미터 14,090,258 / 누락 키 0 / 남는 키 118 … -> True`
   - `T5b Nemo 토크나이저 … -> True`, `T5 train 2,699행: … 잘린 지문 1개 … -> True` (다르면 `== V18H1 FAIL ==`로 멈춤)
   - 첫 VM: `[probe] P3 …`, `[probe] P2 …`, `[probe] 고른 설정: P3 …`(예상, 최대 약 18.6~19.2GiB). `V18H1 탐침: 21.0GiB 안 후보 없음 …`이 나오면 **이 카드는 A100 전용**(L4로 밀지 않음)이라 요청자에게 한 줄 알려 주세요.
   - `[stage1] V18H1 lr 갱신 1/28869: …`, `H9 시간 예상 | … | GPU 합 예상 …h (예산 10.0h …)` — 코드 표시는 10.0h 그대로라 `== V18H1 BUDGET WARN ==`는 이제 기록만(design.md 11장). 상한은 위 14h 절차
   - 곡선 점마다 `V18H1 곡선 점 j/8 … (참고 H11 같은 지점 …) -> 계속`. `V18H1 발산 점검 … 기록만 하고 계속`은 정상.
   - `T4 Stage 1 …`, fold마다 `stage2-fold<k>-s42: fold <k> 단독 BA …`, `합친 OOF BA …`, `T9 fp16 일치 …`
   - 끝: `== V18H1 TRAIN DONE ==`, chain.log `== CHAIN DONE: {'BASE': 'DONE', 'TRAIN': 'DONE'} ==`
   - **`== V18H1 L4 NO ==`(chain.log `'TRAIN': 'L4NO'`)**: L4 VM인데 탐침이 A100 상한으로 고른 카드. 학습하지 않았으니 세션 닫고 A100을 기다려 같은 절차(체크포인트 그대로).
   - **`== V18H1 DIVERGE STOP ==`·`== V18H1 CURVE STOP ==`(종료 코드 6), `== V18H1 FAIL ==`, `== V18H1 BASE FAIL ==`, `CUDA out of memory`, chain.log `== CHAIN FAIL: … ==`는 이어 하지 말고** 받기 확인(곡선·gpu json·로그) 뒤 세션 종료, 요청자에게 알림. (L4에서 OOM이면 기본값: 다음은 A100만.)
5. 이어 하기 (`== V18H1 STOP ==` / `== CHAIN STOP: …`, 또는 VM이 STOP_AT 전에 사라졌을 때):
   - `$R/out/v11/H4/smoke/venv/bin/python analysis_v18/H1_nemo12b/colab/check_resume.py out/v18/H1 out/v18/H1/V18H1_<VM_START>.log` → `RESUME OK …`/`RESUME NONE …`(WAIT이면 1~2분 뒤 다시).
   - `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료, GPU 합 T 갱신. **14 − T < 0.5이면 새 VM을 잡지 말고 알림**(미결, 체크포인트 남김).
   - 새 VM에서 1~3(A100 우선, 같은 bootstrap.sh).
6. 산출물 (fetcher가 받음, `out/v18/H1/`): `ntl_lora_v18h1_oof.npz`, `ntl_lora_v18h1_fold<k>_s42.pt`(5개), `ntl_lora_v18h1_stage1.pt`, `ntl_lora_v18h1_stage1_ckpt.pt`(이어 하기용),
   `ntl_lora_v18h1_stage1_val.jsonl`, `v18h1_stage1_choice.json`, `probe.json`, `v18h1_gpu.json`, `v18h1_fp16_check.npz`, `V18H1_<VM_START>.log`, `vmlogs/`, `fetch.log`.
7. 끝나면 fold 어댑터 5개·`ntl_lora_v18h1_oof.npz`·`v18h1_fp16_check.npz`가 받아졌는지 확인하고 `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 종료. VM별 GPU 종류·시간을 알려 주세요.
