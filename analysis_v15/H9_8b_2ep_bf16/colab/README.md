# v15-H9 Colab 실행 절차 (S4용)

v15-R9b colab 도구를 복사해 고친 것입니다. 세션 이름 `ntl-v15h9`, 결과는 `out/v15/H9/`. `out/v15/H3/`, `data/`에는 쓰지 않습니다.
`pgv4-*` 세션은 건드리지 않습니다. GPU는 **A100 → L4**(T4는 쓰지 않음: bf16 학습). **GPU 합 20시간 안**(모든 VM의 VM_START ~ 세션 종료).
설계 `analysis_v15/H9_8b_2ep_bf16/design.md`. 요청자: 재는 일 v15-R9b → v15-H9 (dispatch ctx_feb888ad0288).

## 하는 일

| 단계 | 하는 일 | 예상 (추정) |
|---|---|---|
| 준비 | 베이스 `Qwen/Qwen3-8B-Base`(revision 49e3418f, 약 16GB)를 VM에서 받고 sha256 확인, 풀 115MB 올리기, 토큰화 | 약 15~20분 |
| 탐침 (첫 VM만) | 마이크로 배치 6후보 | A100 약 3분 |
| Stage 1 | 230,950행 x 2 epoch = 57,738스텝, 30분마다 체크포인트, 곡선 16점 | A100 약 5~7시간, L4 약 18~22시간 |
| Stage 2 | fold 0~4 (seed 42) + T9 fp16 일치 | A100 약 0.5시간 |

VM이 약 4시간마다 끊기므로 VM 2~3개(A100)를 이어 합니다.

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v15/H9/work`)

1. GPU 잡기: `S=$S GPUS="A100 A100 L4 L4" bash analysis_v15/H9_8b_2ep_bf16/colab/get_gpu.sh` — 시도마다 출력 원문이 `$S/logs/gpu_tries.log`에 남습니다.
   잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠(queue.md에도, GPU 종류도).
2. 받기·깨우기(VM마다 새로, 시작 전에 `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`):
   `REPO=$R S=$S VM_START=$VM_START setsid nohup bash analysis_v15/H9_8b_2ep_bf16/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
   `S=$S SES=ntl-v15h9 setsid nohup bash analysis_v15/H9_8b_2ep_bf16/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작:
   `REPO=$R S=$S VM_START=$VM_START STOP_H=<min(3.7, 20 − T − 0.1)> H9_GPU_USED_H=<T> bash analysis_v15/H9_8b_2ep_bf16/colab/bootstrap.sh`
   (T = 앞 H9 VM들의 GPU 합, 첫 VM은 0. 요청자가 "epoch 1로"라고 알리면 `H9_STOP_AFTER_EP1=1`을 붙임.)
   정상 출력: `pool: ok ntl_open_pool.parquet 10d1c13b…`, (이어 하기면) `resume …: ok …`, `daemon started`, `started chain VM_START …`.
4. 지켜볼 줄 (`out/v15/H9/vmlogs/<VM_START>/chain.log`, `out/v15/H9/H9_<VM_START>.log`):
   - `베이스: 종료 코드 0 | T0 …`, `H9 설정 … -> True`, `T2 백본 config: … Linear4bit 0 / LoRA 층 72 … -> True`
   - 첫 VM: `[probe] 고른 설정: …`, 이어 하기: `[stage1] 체크포인트에서 이어 하기: …`, `H9 epoch 1 배치 순서 해시 … (체크포인트 …)`
   - `H9 시간 예상 | … | GPU 합 예상 …h (예산 20h 안)` — **`== H9 BUDGET WARN ==`가 나오면 요청자에게 알려 주세요(학습은 계속)**
   - `H9 epoch 1 끝 | …`, `== H9 DECISION R1 ==` / `== H9 DECISION R2 ==`(나와도 학습은 계속, 요청자에게 알려 주세요)
   - `T4 Stage 1 …`, fold마다 `stage2-fold<k>-s42: fold <k> 단독 BA …`, `합친 OOF BA …`, `T9 fp16 일치 …`
   - 끝: `== H9 TRAIN DONE ==`, chain.log `== CHAIN DONE: {'BASE': 'DONE', 'TRAIN': 'DONE'} ==`
   - **`== H9 FAIL ==`, `== H9 BASE FAIL ==`, `CUDA out of memory`가 나오면 이어 하지 말고 세션을 종료하고 요청자에게 알려 주세요.**
5. 이어 하기 (`== H9 STOP ==` / `== CHAIN STOP: {… 'TRAIN': 'STOP'}`, 또는 VM이 STOP_AT 전에 사라졌을 때):
   - 세션을 닫기 전에 받아 둔 체크포인트가 마지막 것인지 확인:
     `$R/out/v11/H4/smoke/venv/bin/python analysis_v15/H9_8b_2ep_bf16/colab/check_resume.py out/v15/H9 out/v15/H9/H9_<VM_START>.log`
     끝 줄이 `RESUME OK …` 또는 `RESUME NONE …`이면 됩니다. `RESUME WAIT`면 1~2분 뒤 다시(VM이 이미 사라졌으면 그대로 진행, 받아 둔 마지막 체크포인트에서 이어 함).
   - `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료, GPU 합 T 갱신. **20 − T < 0.5이면 새 VM을 잡지 말고 요청자에게 알려 주세요.**
   - 새 VM에서 1~3 (같은 bootstrap.sh, `STOP_H=min(3.7, 20 − T − 0.1)`, `H9_GPU_USED_H=T`).
6. 산출물 (fetcher가 받음, `out/v15/H9/`): `ntl_lora_v15h9_oof.npz`, `ntl_lora_v15h9_fold<k>_s42.pt`(5개), `ntl_lora_v15h9_stage1.pt`, `ntl_lora_v15h9_stage1_ep1.pt`,
   `ntl_lora_v15h9_stage1_ckpt.pt`(이어 하기용), `ntl_lora_v15h9_stage1_val.jsonl`, `h9_stage1_choice.json`, `h9_gpu.json`, `h9_fp16_check.npz`, `H9_<VM_START>.log`, `vmlogs/`, `fetch.log`.
7. 끝나면 fetch.log에 fold 어댑터 5개가 있는지, `ntl_lora_v15h9_oof.npz`·`h9_fp16_check.npz`가 받아졌는지 확인하고 `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 종료.
   **단, A100 VM이면 세션을 닫지 말고 같은 VM에서 H11을 바로 시작(S1 msg_c71a476c77d7). H9 GPU 시간은 VM_START ~ H9 받기 확인 시각까지. L4 VM이면 위대로 세션 종료(H11은 L4에 올리지 않음).**
   VM별 GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.
