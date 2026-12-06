# v16-H6 Colab 실행 절차 (S4용)

v16-H3 colab 도구를 복사해 이름·경로·베이스(Mistral-7B-v0.3)·예산(10시간)을 고친 것입니다(곡선 출구 CURVE STOP 줄을 더함). 세션 이름 `ntl-v16h6`, 결과는 `out/v16/H6/`. `out/v15/`, `data/`에는 쓰지 않습니다.
`pgv4-*` 세션은 건드리지 않습니다. GPU는 **A100만**(L4는 메모리는 되지만 Stage 1만 약 22시간이라 GPU 합 10시간 안에 못 끝냄, T4는 bf16 학습이라 안 씀). **GPU 합 10시간 안**(모든 VM의 VM_START ~ 세션 종료).
설계 `analysis_v16/H6_family2/design.md`. 요청자: 실험 v16-H6 (dispatch ctx_30d546214e34, 상위 S1 ctx_e33261833b1a).

## 하는 일

| 단계 | 하는 일 | 예상 (추정) |
|---|---|---|
| 준비 | 베이스 `mistralai/Mistral-7B-v0.3`(revision caa1feb0, safetensors 3개 14.5GB, HF 토큰 필요 없음)를 VM에서 받고 sha256 확인, 풀 115MB 올리기, 토큰화 | 약 15~20분 |
| 탐침 (첫 VM만) | 마이크로 배치 8 후보 2개(P3 checkpointing 켬, P5 끔) | A100 약 2분 |
| Stage 1 | 230,950행 x 1 epoch = 28,869스텝(앞 24층, lr 1e-4, warmup 10%), 30분마다 체크포인트, 곡선 8점 | A100 약 5.1~5.9시간 |
| Stage 2 | fold 0~4 (seed 42) + T9 fp16 일치 | A100 약 0.6~0.8시간 |

VM이 약 4시간마다 끊기므로 A100 VM 2~3개를 이어 합니다(합 약 6.3~7.6시간, 추정).

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v16/H6/work`)

0. (12-07 덧붙임, design.md 10장) **H11 A100 VM에서 바로 잇기(R7)**: H11 CHAIN DONE·받기 확인·H11 fetcher·pinger 끔·STOP_AT까지 남은 ≥ 1.0h이면 `colab exec -s <H11 세션> -f analysis_v16/H6_family2/colab/vm_handover.py`(`HANDOVER OK`, `DISK LOW`면 멈춤) 뒤 1을 건너뛰고 2·3을 `SES=<H11 세션>`, `VM_START=<H11 VM_START>`, `STOP_H=3.7`, `H9_GPU_USED_H=-(넘긴 시각 − VM_START)/3600`로. **A100 3연속 거절 또는 60분이면(R15, 12-07 06:5x 고침)** L4 VM 하나 `GPUS="L4"`, `STOP_H=min(2.0, 10 − T − 0.1)`로 같은 절차, 끝나면 다시 A100.

1. GPU 잡기: `S=$S GPUS="A100 A100" bash analysis_v16/H6_family2/colab/get_gpu.sh` — 거절이면 10~15분 뒤 한 번 더(R7). 그래도 없으면 **L4로 내려가지 말고** 기다리고 요청자에게 알려 주세요.
   잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠(queue.md에도, GPU 종류도).
2. 받기·깨우기(VM마다 새로, 시작 전에 `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`):
   `REPO=$R S=$S VM_START=$VM_START setsid nohup bash analysis_v16/H6_family2/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
   `S=$S SES=ntl-v16h6 setsid nohup bash analysis_v16/H6_family2/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작:
   `REPO=$R S=$S VM_START=$VM_START STOP_H=<min(3.7, 10 − T − 0.1)> H9_GPU_USED_H=<T> bash analysis_v16/H6_family2/colab/bootstrap.sh`
   (T = 앞 v16-H6 VM들의 GPU 합, 첫 VM은 0. 환경 변수 이름 `H9_*`는 H9 도구 그대로입니다.)
   정상 출력: `pool: ok ntl_open_pool.parquet 10d1c13b…`, (이어 하기면) `resume …: ok …`, `daemon started`, `started chain VM_START …`.
4. 지켜볼 줄 (`out/v16/H6/vmlogs/<VM_START>/chain.log`, `out/v16/H6/V16H6_<VM_START>.log`):
   - `베이스: 종료 코드 0 | T0 …`, `V16H6 설정 … -> True`, `T2 백본 config: … Linear4bit 0 / LoRA 층 96 / 학습 파라미터 10,878,994 … -> True`
   - `T5b Mistral 토크나이저 … -> True`, `T5 train 2,699행: … 잘린 지문 9개 … -> True`(다르면 `== V16H6 FAIL ==`로 멈춤)
   - 첫 VM: `[probe] 고른 설정: …`(P3일 것), `[stage1] H9 epoch 1 배치 순서 해시 …`(토크나이저가 달라 H9 값과 다름, 기록만),
     `[stage1] V16H6 lr 갱신 1/28869: 몸통 3.4650e-08 / 머리 1.7325e-07 (lr 0.0001, warmup 2886스텝 = 10.0%)`. 이어 하기: `[stage1] 체크포인트에서 이어 하기: …`, `H9 epoch 1 배치 순서 해시 … (체크포인트 …)`
   - `H9 시간 예상 | … | GPU 합 예상 …h (예산 10.0h 안)` — **`== V16H6 BUDGET WARN ==`가 나오면 요청자에게 알려 주세요(학습은 계속)**
   - 곡선 점마다 `V16H6 곡선 점 j/8 … -> 계속` (기록, 학습 EMA 구간 평균 포함). `V16H6 발산 점검 … 기록만 하고 계속`은 정상(학습 계속)
   - `T4 Stage 1 …`, fold마다 `stage2-fold<k>-s42: fold <k> 단독 BA …`, `합친 OOF BA …`, `T9 fp16 일치 …`
   - 끝: `== V16H6 TRAIN DONE ==`, chain.log `== CHAIN DONE: {'BASE': 'DONE', 'TRAIN': 'DONE'} ==`
   - **`== V16H6 DIVERGE STOP ==`(발산, 종료 코드 6), `== V16H6 CURVE STOP ==`(R1′ 곡선 출구, 50% 점, 종료 코드 6), `== V16H6 FAIL ==`, `== V16H6 BASE FAIL ==`, `CUDA out of memory`, chain.log `== CHAIN FAIL: … ==`가 나오면 이어 하지 말고** 받기 확인(곡선·gpu json·로그) 뒤 세션을 종료하고 요청자에게 알려 주세요.
5. 이어 하기 (`== V16H6 STOP ==` / `== CHAIN STOP: {… 'TRAIN': 'STOP'}`, 또는 VM이 STOP_AT 전에 사라졌을 때):
   - 세션을 닫기 전에 받아 둔 체크포인트가 마지막 것인지 확인:
     `$R/out/v11/H4/smoke/venv/bin/python analysis_v16/H6_family2/colab/check_resume.py out/v16/H6 out/v16/H6/V16H6_<VM_START>.log`
     끝 줄이 `RESUME OK …` 또는 `RESUME NONE …`이면 됩니다. `RESUME WAIT`면 1~2분 뒤 다시(VM이 이미 사라졌으면 그대로 진행, 받아 둔 마지막 체크포인트에서 이어 함).
   - `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료, GPU 합 T 갱신. **10 − T < 0.5이면 새 VM을 잡지 말고 요청자에게 알려 주세요**(미결, 체크포인트 남김).
   - 새 VM(A100)에서 1~3 (같은 bootstrap.sh, `STOP_H=min(3.7, 10 − T − 0.1)`, `H9_GPU_USED_H=T`).
6. 산출물 (fetcher가 받음, `out/v16/H6/`): `ntl_lora_v16h6_oof.npz`, `ntl_lora_v16h6_fold<k>_s42.pt`(5개), `ntl_lora_v16h6_stage1.pt`,
   `ntl_lora_v16h6_stage1_ckpt.pt`(이어 하기용), `ntl_lora_v16h6_stage1_val.jsonl`, `v16h6_stage1_choice.json`, `v16h6_gpu.json`, `v16h6_fp16_check.npz`, `V16H6_<VM_START>.log`, `vmlogs/`, `fetch.log`.
7. 끝나면 fetch.log에 fold 어댑터 5개가 있는지, `ntl_lora_v16h6_oof.npz`·`v16h6_fp16_check.npz`가 받아졌는지 확인하고 `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 종료.
   VM별 GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.
