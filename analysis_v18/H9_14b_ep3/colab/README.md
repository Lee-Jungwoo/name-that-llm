# 실험 v18-H9 (14B 셋째 epoch) Colab 실행 절차 (S4용)

**v18-H9**: v17-H1 도구를 복사해 이름만 바꿨습니다(tag v18h9, 산출 `out/v18/H9/`, 세션 `ntl-v18h9`). v17-H1과 다른 점은 **시작 가중치 = V17H1 Stage 1 끝 `out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt`(md5 2870ce63…)**, 시작 점검 기대 1.0191/0.6222, 배치 seed 44, Stage 1 끝 상한 1.0191뿐입니다. 아래 본문은 v17-H1 판을 v18-H9 값으로 고친 것입니다(표시 줄 문구 `v17-H1 …`·`H11 발산 점검 …`·`== H8 … ==`는 학습 코드가 그대로 찍음).

**v17-H1 판 설명 (design.md)**: v16-H4·v15-H11 도구를 복사해 이름만 바꿨습니다(tag v18h9, 산출 `out/v18/H9/`, 세션 `ntl-v18h9`, fold 파일 `_s42`). 학습 사본 `train_v18h9_run.py`는 H11 사본에서 **시작 가중치(H11 Stage 1 끝 `out/v15/H11/run_main/ntl_lora_v15h11_stage1.pt`)와 lr(5e-5, warmup 5%)만** 바꾼 것이고, bootstrap이 H8 → H8b → H11(make_h11_run.py) → v17-H1(make_v17h1_run.py) 순서로 다시 만들어 같은지 봅니다.
본문의 표시 줄(`H11 발산 점검 …`, `== H8 … ==`)은 학습 코드가 그대로 찍는 문구라 바꾸지 않았습니다. `vm_handover.py`는 /content/out·run·dl을 `*_prev_<시각>`으로 옮깁니다(지우지 않음).

- 쓰기: `out/v18/H9/`만. `out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt`(md5 2870ce63…)·`probe.json`(md5 a6b4f076…)은 bootstrap이 **읽어서 VM에 올리기만** 합니다(이 실험의 Stage 1 가중치·체크포인트가 아직 없을 때만).
- 요청자: 실험 v18-H9 (v17-H1 워커, dispatch ctx_65b8f2a49fa6, 터미널 term_c45dbaa3). 설계 `analysis_v18/H9_14b_ep3/design.md`.
- H11과 다른 점: **탐침을 하지 않습니다**(H11 probe.json = P3 8 x 1, checkpointing 켬을 그대로). Stage 1 예산 8.0시간을 코드에 넣어 두어 **NTL_CFG는 주지 않습니다.** H3m 비교 곡선 줄(`H8 곡선 점검 …`)은 나오지 않습니다.

## 하는 일

| MODE | 하는 일 | 예상 (추정) |
|---|---|---|
| `main` | 베이스 받기·확인 → (첫 VM) 시작 가중치 읽기·시작 점검 → 풀 전체 Stage 1 셋째 epoch → Stage 2 fold 0~4 → fp16 점검<br>- 베이스: `Qwen/Qwen3-14B-Base` 공식 원본, revision 0b0bd373, 29.5GB. VM에서 받고 sha256 확인<br>- 탐침 없음: H11 probe.json 복사<br>- Stage 1: 230,950행, bf16, 메모리 상한 없음<br>- Stage 2: fold 0~4 시드 42<br>- fp16 추론 점검: fold 0 | A100 VM 3개, 합 약 8.3시간(추정)<br>GPU 합 한도 **10시간** |

GPU: **모든 VM A100만** (`GPUS="A100 A100"`). L4는 쓰지 않습니다(design.md 4장: H11과 같은 27층 bf16, 배치 설정이 A100 탐침 결과).
- **T4는 쓰지 않습니다.** bf16 연산 장치가 없고 메모리가 16GB뿐입니다.
- 넷 다 거절되면 그 차례는 넘기고 다음에 다시 시도해 주세요.
- 잡을 때의 출력은 거절 문구까지 그대로 남깁니다.
- 이어 하는 VM도 A100이어야 합니다. 배치 설정(checkpointing 끔 포함)은 첫 VM 것을 그대로 씁니다. 둘 다 거절이면 그 차례는 넘기고 다음에 다시 시도합니다.

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v18/H9/work`)

0. (같은 VM 잇기 R7, 앞 실험(v16-H6 등)이 A100 VM에서 끝났고 남은 시간(VM_START + 3.7h − 지금)이 1.0h 이상일 때만) 앞 실험의 받기를 확인하고 그 fetcher·pinger를 끈 뒤,
   같은 세션에서 `colab exec -s <앞 세션> -f analysis_v18/H9_14b_ep3/colab/vm_handover.py`. 그다음 1을 건너뛰고 2·3을 `SES=<앞 세션>`, `VM_START=<그 VM의 VM_START>`로. v18-H9 GPU 시간은 넘긴 시각부터. 앞이 Mistral이면 14B 베이스는 새로 받습니다(약 3분).
1. GPU 잡기 (n = VM 번호, 1부터):
   `mkdir -p $S out/v18/H9/vmlogs; GPUS="A100 A100" bash analysis_v18/H9_14b_ep3/colab/get_gpu.sh 2>&1 | tee -a out/v18/H9/vmlogs/get_gpu_main_vm<n>.log`
   - 잡힌 시각을 `VM_START=$(date +%s)`로 적어 둡니다. queue.md에도 GPU 종류와 함께 적습니다.
2. 받기·깨우기 시작(VM마다 새로):
   - `REPO=$R MODE=main S=$S nohup bash analysis_v18/H9_14b_ep3/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &`
   - `S=$S nohup bash analysis_v18/H9_14b_ep3/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작:
   - `REPO=$R S=$S VM_START=$VM_START bash analysis_v18/H9_14b_ep3/colab/bootstrap.sh main`
   - STOP_H 기본값은 3.7입니다. NTL_CFG는 주지 않습니다(모든 VM).
   - (첫 VM) `init ntl_lora_v17h1_stage1.pt: ok … 2870ce63…`, `init probe.json (V17H1): 1`
   - 정상 출력:
     - `train_v18h9_run.py` md5
     - vm_setup의 GPU 이름·torch·transformers 판
     - `open pool: ok ntl_open_pool.parquet 10d1c13b…`
     - (VM 2부터) `체크포인트 <k> / <n> 스텝 …`, `resume … ok`
     - `daemon started`, VM 파일 목록, `started chain MODE main VM_START …`
4. 지켜볼 줄 (`out/v18/H9/vmlogs/chain.log`, `out/v18/H9/main.log`):
   - `T0 베이스 Qwen/Qwen3-14B-Base revision 0b0bd373…: safetensors 8개 sha256 … 같음`
   - `H6c 정밀도: GPU NVIDIA A100… -> autocast torch.bfloat16, GradScaler False, 백본 가중치 torch.bfloat16 (H8: 양자화 없음)`
   - `T7 … 메모리 상한 없음(H8), 탐침 한도 …GiB`
   - `T2 … Linear4bit 0 / LoRA 층 108 / 학습 파라미터 14,974,994 … -> True`
   - `H8 백본 가중치 dtype … ['torch.bfloat16']`
   - `T3 Stage 1 데이터 (full): 230,950행 … 행 md5 = H3m 58d29eed… True -> True`
   - (VM 1) `v17-H1: 탐침 안 함, … probe.json (md5 a6b4f076…)를 … 복사해 씀`, `탐침 결과를 씁니다(…): P3 마이크로 배치 8 x 누적 1, checkpointing True`
   - (VM 1) `v17-H1 시작 가중치 …/out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt (md5 2870ce63…): fold 0 540행 검증 손실 약 1.019 | BA 약 0.622 | … -> True` (False면 AssertionError로 멈춤 → 요청자에게)
   - `[stage1] H6c 배치 순서 해시: seed 44 …`
   - 112스텝 안팎마다 `[stage1] <k>/<n> loss …`
   - 12.5%마다 `[stage1-val] …`
     - 50% 전 점(12.5·25·37.5%)은 기록만(R17). `… 50% 전은 기록만` 줄이 나와도 정상
     - 점마다 `H11 발산 점검 점 j/8 … -> 계속` (아니면 CURVE STOP)
   - 30분마다 `[stage1] 체크포인트 저장: …`
   - 끝: `[stage1] 완료` → `v17-H1 Stage 1 끝 점검: fold 0 검증 손실 … vs 앞 epoch 끝 1.0191 -> Stage 2로 계속` → `H6c seed 42 fold <k> 시작` / `stage2-fold<k>-s42: fold <k> 단독 BA …` × 5 → `합친 OOF BA …` → `H8 fp16 추론 점검 …` → `== H8 MAIN GPU DONE ==` → chain.log `== CHAIN DONE: {'main': 'DONE'} ==`
   - **멈추고 요청자에게 알릴 것**:
     - `== H8 CURVE STOP ==`(chain `CURVE_STOP`): 발산(점 4부터) 또는 `v17-H1 Stage 1 끝 검증 손실 … > 앞 epoch 끝 1.0191`(Stage 2 안 함, 실패 기준)
     - `== H8 BUDGET STOP ==`(chain `BUDGET_STOP`)
     - `== H8 FAIL ==`, `CUDA out of memory`, `T0 실패`, T1~T8의 AssertionError, Traceback

     이때는 이어 하지 말고 세션을 끝낸 뒤(아래 7), 로그 끝 30줄을 붙여 요청자에게 보내 주세요.
5. VM이 `== H8 VM STOP ==`(chain `== CHAIN STOP ==`)으로 끝났거나 VM이 일찍 사라졌을 때 (정상, 이어 하기):
   - `out/v18/H9/fetch.log`에 마지막 `fetched run_main__ntl_lora_v18h9_stage1_ckpt.pt.<mtime>` 줄(또는 fold 가중치)이 있는지 봅니다.
   - 받은 체크포인트의 스텝을 확인합니다:
     `out/venv_torch/venv/bin/python -c "import torch; c = torch.load('out/v18/H9/run_main/ntl_lora_v18h9_stage1_ckpt.pt', map_location='cpu', weights_only=False); print(c['step'], '/', c['n_steps'], c['frac'])"`
     - STOP으로 멈췄으면 `main.log`의 마지막 `[stage1] 체크포인트 저장: <k>/…`의 k와 같아야 합니다. 다르면 1~2분 더 기다려 fetcher가 받게 합니다.
   - `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료(종료 시각을 적어 VM GPU 시간 계산), `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`.
   - 새 VM에서 1~3을 다시 합니다. bootstrap이 앞 VM의 로그를 `vmlogs/*_vm<n>.*`로 옮기고, 체크포인트·곡선·probe·fold 파일을 되돌려 놓습니다.
   - **VM마다 GPU 시간(VM_START ~ 세션 종료)을 요청자에게 알려 주세요.** 합 10시간이 한도이고, 요청자가 셉니다.
6. 산출물 (fetcher가 받음, `out/v18/H9/`):
   - `run_main/` 아래:
     - `ntl_lora_v18h9_stage1_ckpt.pt`(약 122MB), `…_stage1.pt`, `…_stage1_val.jsonl`, `…_stage1_rows.npz`
     - `…_fold<k>_s42.pt`(5개, Kaggle 추론용), `…_oof_fold<k>_s42.npz`, `probe.json`
   - `out/v18/H9/` 바로 아래: `v18h9_gpu_main.json`, `oof.npz`, `h8_fp16_check.npz`, `main.log`, `vmlogs/`, `fetch.log`
7. 끝나면(DONE):
   - fetch.log와 폴더에 위 산출물이 다 있는지 확인합니다. 특히 fold 가중치 5개와 oof.npz입니다.
   - `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션을 종료합니다.
   - VM별 GPU 종류와 GPU 시간을 요청자에게 알려 주세요.

같은 VM에서 bootstrap을 다시 돌리면(올리기 실패 등) 그때까지의 로그가 `vmlogs/*_vm<N>.*`로 한 번 더 옮겨집니다. 번호만 하나 밀리고 해는 없습니다.
