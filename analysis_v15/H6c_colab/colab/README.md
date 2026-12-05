# 실험 v15-H6c Colab 실행 절차 (S4용)

v15-R10 colab 도구를 복사해 고친 것입니다(체크포인트 되돌리기는 v14-H48 방식, 조각 이름은 R13 판). 세션 이름 `ntl-v15h6c`, 결과는 `out/v15/H6c/`.
`out/v15/H6/`(PC 사본), `out/v12/`, `data/`에는 쓰지 않습니다(읽기만). `pgv4-*` 세션은 건드리지 않습니다.
요청자: 실험 v15-H6c (dispatch ctx_f65ee9dc9f76). 설계 `analysis_v15/H6c_colab/design.md`.

## 하는 일

| MODE | 하는 일 | 예상 (A100, 추정) |
|---|---|---|
| `p0` | 베이스 `Qwen/Qwen3-14B-Base`(공식 원본, revision 0b0bd373, 29.5GB)를 VM에서 받고 sha256 확인 → PC 체크포인트 2,374/5,623스텝에서 Stage 1 이어 하기(예산 A 44,984행) → Stage-1만 fold 0 로짓 → Stage 2 fold 0 시드 42 | VM 1개 약 2.1시간 (베이스 받기·확인 약 0.3시간 포함) |
| `main` | (P0 통과 뒤 요청자가 따로 요청) 풀 전체 230,950행 Stage 1 처음부터 → Stage 2 fold 0~4 | VM 4~6개 이어 하기, 합 약 18시간 (30시간 승인 안) |

GPU: **A100 우선, 안 되면 L4, 둘 다 거절이면 T4** (사용자 12-06). 잡을 때의 출력(거절 문구 포함)을 그대로 남깁니다.

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v15/H6c/work`)

1. GPU 잡기 (n = 이 MODE의 VM 번호, 1부터):
   `mkdir -p $S out/v15/H6c/vmlogs; GPUS="A100 A100 L4 L4 T4" bash analysis_v15/H6c_colab/colab/get_gpu.sh 2>&1 | tee -a out/v15/H6c/vmlogs/get_gpu_<MODE>_vm<n>.log`
   잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠(queue.md에도, GPU 종류도).
2. 받기·깨우기 시작(VM마다 새로):
   `REPO=$R MODE=<MODE> S=$S nohup bash analysis_v15/H6c_colab/colab/fetcher.sh > $S/fetcher_<MODE>.out 2>&1 &`
   `S=$S nohup bash analysis_v15/H6c_colab/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작:
   `REPO=$R S=$S VM_START=$VM_START bash analysis_v15/H6c_colab/colab/bootstrap.sh <MODE>` (STOP_H 기본 3.7; `main`이면 요청서의 `NTL_CFG`를 함께)
   - 정상 출력: `train_h6c_run.py` md5, vm_setup의 GPU 이름·torch·transformers·bitsandbytes 판, `open pool: ok ntl_open_pool.parquet 10d1c13b…`,
     (p0 VM 1) `체크포인트 2374 / 5623 스텝, epoch 0 bi 4748 …`, `resume ntl_lora_v15h6_stage1_ckpt.pt: ok … d3ed4c7c…`, `resume probe.json (f373b66e): 1`,
     `daemon started`, VM 파일 목록, `started chain MODE <MODE> VM_START …`.
4. 지켜볼 줄 (`out/v15/H6c/vmlogs/chain.log`, `out/v15/H6c/<MODE>.log`, `vmlogs/base.log`):
   - `T0 베이스 Qwen/Qwen3-14B-Base revision 0b0bd373…: safetensors 8개 sha256, … PC 설계 2.1절과 같음`
   - `H6c 정밀도: GPU NVIDIA A100… capability (8, 0) -> autocast torch.bfloat16, GradScaler False`
   - `T1 … -> True`, `T2 백본 config: … 원래 층 40 / 남긴 층 18 / Linear4bit 126 / LoRA 층 72 / 학습 파라미터 10,154,002 / … 남는 키 243 … -> True`, `T3 … 44,984행 … True -> True`, `T5 … -> True`
   - (p0 VM 1) `[stage1] H6c 이어 하기 점검 켬: 스텝 2374부터 50스텝 …`, `[stage1] 체크포인트에서 이어 하기: 2374/5623 스텝 (epoch 0, 마이크로 배치 4748부터)`,
     `[stage1] T6 … -> True`, `[stage1] H6c 이어 하기 10스텝째 …` 다섯 줄, **`H6c 이어 하기 점검: … -> 맞음`**
   - 112스텝마다 `[stage1] <k>/5623 loss …`, 703스텝마다 `[stage1-val] …`, 30분마다 `[stage1] 체크포인트 저장: …`
   - p0 끝: `[stage1] 완료: 5623스텝` → `Stage-1만 fold 0 단독 BA …` → `H6c seed 42 fold 0 시작` → `stage2-fold0-s42: fold 0 단독 BA …` → `== H6c P0 GPU DONE ==` → chain.log `== CHAIN DONE: {'p0': 'DONE'} ==`
   - **멈추고 요청자에게 알릴 것**: `== H6c RESUME MISMATCH ==`(chain `MISMATCH`), `== H6c FAIL ==`, `CUDA out of memory`, `T0 실패`, T1~T8의 AssertionError, Traceback. 이때는 이어 하지 말고 세션을 끝내고(아래 7) 로그 끝 30줄을 붙여 요청자에게 보내 주세요.
5. VM이 `== H6c VM STOP ==`(chain `== CHAIN STOP ==`)으로 끝났거나 VM이 일찍 사라졌을 때 (정상, 이어 하기):
   - `out/v15/H6c/fetch.log`에 마지막 `fetched run_<MODE>__ntl_lora_v15h6_stage1_ckpt.pt.<mtime>` 줄(또는 fold 가중치)이 있는지 보고, 받은 체크포인트의 스텝 확인:
     `out/v11/H4/smoke/venv/bin/python -c "import torch; c = torch.load('out/v15/H6c/run_<MODE>/ntl_lora_v15h6_stage1_ckpt.pt', map_location='cpu', weights_only=False); print(c['step'], '/', c['n_steps'])"`
     STOP으로 멈췄으면 `<MODE>.log`의 마지막 `[stage1] 체크포인트 저장: <k>/…`의 k와 같아야 합니다(다르면 1~2분 더 기다려 fetcher가 받게 함).
   - `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료(종료 시각을 적어 VM GPU 시간 계산), `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`.
   - 새 VM에서 1~3을 같은 MODE(와 같은 NTL_CFG)로 다시. bootstrap이 앞 VM의 로그를 `vmlogs/*_vm<n>.*`로 옮기고 체크포인트·곡선·probe·fold 파일을 되돌려 놓습니다.
   - p0는 VM 1에서 끝날 것으로 봅니다. p0 GPU 합이 **6.0시간**을 넘게 될 VM은 잡지 말고 요청자에게 알려 주세요.
6. 산출물 (fetcher가 받음, `out/v15/H6c/`): `run_<MODE>/ntl_lora_v15h6_stage1_ckpt.pt`(약 122MB), `…_stage1.pt`, `…_stage1_val.jsonl`, `…_stage1only_fold0.npz`(p0),
   `…_fold<k>_s42.pt`, `…_oof_fold<k>_s42.npz`, `h6_gpu_<MODE>.json`, `h6_p0_fold0_logits.npz`·`h6_p0_L42.npz`(p0), `oof.npz`(main), `<MODE>.log`, `vmlogs/`, `fetch.log`.
7. 끝나면(DONE) fetch.log·폴더에 위 산출물이 다 있는지 확인하고 `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 종료. VM별 GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 요청자에게 알려 주세요.

같은 VM에서 bootstrap을 다시 돌리면(올리기 실패 등) 그때까지의 로그가 `vmlogs/*_vm<N>.*`로 한 번 더 옮겨집니다(번호만 하나 밀림, 해는 없음).
