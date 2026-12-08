# 실험 v18-H4 Colab 이어 하기 실행 절차 (S4용)

**v18-H4**: PC(RTX 3060)에서 Stage 1 10,802/17,185스텝(62.9%)까지 돈 Qwen3-14B-Base 앞 27층 **nf4** LoRA 판독기(풀 D 137,473행)를 Colab에서 **같은 nf4 설정으로 이어** 끝냅니다. 설계 `analysis_v18/H4_14b_data/design.md` 맨 아래 "덧붙임 (12-09, 결과 전): PC → Colab 이어 하기". 도구는 v18-H9 colab/ 복사(세션 `ntl-v18h4`, 산출 `out/v18/H4/`).

- 학습 사본 `analysis_v18/H4_14b_data/train_h4v18c_run.py`는 bootstrap이 `make_h4v18c_run.py`로 PC 코드(`train_h4v18.py` md5 20360d93…)에서 다시 만들어 같은지 봅니다.
- 쓰기: `out/v18/H4/`만. PC 로그 `h4v18_gpu_main.log`는 건드리지 않습니다. 첫 bootstrap이 PC 파일을 `out/v18/H4/pc_backup/`에 복사해 둡니다.
- 요청자: 실험 v18-H4 이어 하기 (T1, task task_1f1a3dd80776, dispatch ctx_1d1303068784, 터미널 term_ce640a86).
- **탐침을 하지 않습니다**(PC probe.json P2 4 x 2 그대로). **NTL_CFG는 주지 않습니다**(bootstrap이 거절).

## GPU
- **L4** (`GPUS="L4 L4"`). A100도 같은 bf16 경로라 되지만 A100은 다른 카드 몫입니다.
- **T4는 쓰지 않습니다.** 코드가 bf16(sm ≥ 8)을 assert하고, fp16으로 바꾸면 이어 하기가 아니게 됩니다(design 덧붙임).
- VM마다 `STOP_H=2.0`(기본). 더 긴 VM(최대 3.7)을 줄 수 있으면 `STOP_H`를 그만큼 주면 됩니다(준비 몫이 줄어듦).
- 최대 GPU 메모리 약 8.1GiB(PC 실측), 코드 상한 10.5GiB.

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v18/H4/work`)

0. (같은 VM 잇기, 앞 카드(예: v18-H9 L4)가 14B VM에서 끝났고 받기 확인·그 fetcher·pinger를 끈 뒤, 남은 시간 ≥ 1.0h일 때만)
   `mkdir -p $S out/v18/H4/vmlogs; timeout 200 ~/.local/bin/colab exec -s <앞 세션> -f analysis_v18/H4_14b_data/colab/vm_handover.py --timeout 180 2>&1 | tee out/v18/H4/vmlogs/handover_vm<n>.log` → "HANDOVER OK".
   그다음 1을 건너뛰고 2·3을 `SES=<앞 세션>`, `VM_START=<그 VM의 VM_START>`, `STOP_H=<그 VM 남은 몫>`으로. 14B 베이스는 그 VM에 이미 있으면 다시 받지 않습니다(.h6c_sha_ok). v18-H4 GPU 시간은 넘긴 시각부터.
1. GPU 잡기 (n = VM 번호, 1부터):
   `mkdir -p $S out/v18/H4/vmlogs; GPUS="L4 L4" bash analysis_v18/H4_14b_data/colab/get_gpu.sh 2>&1 | tee -a out/v18/H4/vmlogs/get_gpu_main_vm<n>.log; VM_START=$(date +%s)`
2. 받기·깨우기 (VM마다 새로):
   - `REPO=$R MODE=main S=$S nohup bash analysis_v18/H4_14b_data/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &`
   - `S=$S nohup bash analysis_v18/H4_14b_data/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작: `STOP_H=2.0 REPO=$R S=$S VM_START=$VM_START bash analysis_v18/H4_14b_data/colab/bootstrap.sh main`
   - 정상 출력: `train_h4v18c_run.py` md5, (VM 1) `PC 파일 복사: …/pc_backup/`, vm_setup의 GPU·torch·transformers·**bitsandbytes 판**, `풀 D: ok h4v18_stage1_pool.parquet a489cd39…`, `체크포인트 <k> / 17185 스텝 …`, `resume … ok`, `daemon started`, `started chain MODE main VM_START …`
4. 지켜볼 줄 (`out/v18/H4/vmlogs/chain.log`, `out/v18/H4/main.log`):
   - `T0 베이스 Qwen/Qwen3-14B-Base revision 0b0bd373…: safetensors 8개 sha256 … 같음`
   - `H4c 정밀도: GPU NVIDIA L4 capability (8, 9) -> autocast torch.bfloat16 …`, `T2 … Linear4bit 189 / LoRA 층 108 / 학습 파라미터 14,974,994 … -> True`, `T3 … 137,473행 … -> True`
   - `탐침 결과를 씁니다(…probe.json): P2 마이크로 배치 4 x 누적 2 …`
   - **(VM 1만) `H4c 이어 하기 점검: 체크포인트 스텝 10802 가중치, fold 0 540행 검증 손실 … | BA … | … -> 맞음`** → 이 줄은 바로 요청자에게 알려 주세요.
   - `[stage1] 체크포인트에서 이어 하기: <k>/17185 스텝 …`, `[stage1] H4c 배치 순서 해시: …`(VM마다 같은 값)
   - 344스텝 안팎마다 `[stage1] <k>/17185 loss …`, 곡선 점 6·7·8(스텝 12,889 · 15,037 · 17,185)에서 `[stage1-val] …`·`[H4v18 곡선] 점 j/8 … 멈춤 규칙: 계속` → 점마다 요청자에게.
   - 30분마다 `[stage1] 체크포인트 저장: …`
   - 끝: `[stage1] 완료` → `H4c seed 42 fold <k> 시작` / `stage2-fold<k>-s42: fold <k> 단독 BA …` × 5 → `합친 OOF BA …` → `Stage 2 fold 0 BA …` → `== H4v18 MAIN GPU DONE ==` → chain.log `== CHAIN DONE: {'main': 'DONE'} ==`
   - **멈추고 요청자에게 알릴 것** (이어 하지 말고 세션 종료(7), 로그 끝 30줄):
     - `== H4v18 RESUME MISMATCH ==` (chain `RESUME_MISMATCH`): 첫 VM 이어 하기 점검 |차이| > 0.02
     - `== H4v18 DIVERGE STOP ==` / `== H4v18 CURVE STOP ==` (chain `CURVE_STOP`)
     - `== H4v18 FAIL ==`, `STAGE1 미완료`, `CUDA out of memory`, `T0 실패`, AssertionError(T4 GPU의 "bf16 GPU를 전제" 포함), Traceback
5. VM이 `== H4v18 VM STOP ==`(chain `== CHAIN STOP ==`)으로 끝났거나 VM이 일찍 사라졌을 때 (정상, 이어 하기):
   - `out/v18/H4/fetch.log`에 마지막 `fetched run_main__ntl_lora_v18h4_stage1_ckpt.pt.<mtime>` 줄(또는 Stage 1·fold 가중치)이 있는지 봅니다.
   - 체크포인트 스텝 확인: `out/venv_torch/venv/bin/python -c "import torch; c = torch.load('out/v18/H4/run_main/ntl_lora_v18h4_stage1_ckpt.pt', map_location='cpu', weights_only=False); print(c['step'], '/', c['n_steps'], c['frac'])"` → `main.log`의 마지막 `[stage1] 체크포인트 저장: <k>/…`의 k와 같아야 합니다. 다르면 1~2분 더 기다립니다.
   - `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료(종료 시각 기록), `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`.
   - 새 VM에서 1~3을 다시 합니다. bootstrap이 앞 VM 로그를 `vmlogs/*_vm<n>.*`로 옮기고 체크포인트(또는 Stage 1 가중치)·곡선·probe·fold 파일을 되돌려 놓습니다.
   - **VM마다 GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 요청자에게 알려 주세요.** 상한은 요청자가 첫 VM 실측으로 셈해 알립니다(그 전에는 VM 1개씩).
6. 산출물 (fetcher가 받음, `out/v18/H4/`): `run_main/`의 `ntl_lora_v18h4_stage1_ckpt.pt`(약 180MB), `…_stage1.pt`, `…_stage1_val.jsonl`, `…_stage1only_fold0.npz`, `…_fold<k>_s42.pt` 5개, `…_oof_fold<k>_s42.npz` 5개, `H4c_resume_check.json`; `out/v18/H4/`의 `h4v18_gpu_main.json`, `oof.npz`, `main.log`, `vmlogs/`, `fetch.log`.
7. 끝나면(DONE): fold 가중치 5개와 oof.npz를 받았는지 확인 → `touch $S/run/STOP_FETCH $S/run/STOP_PING` → 세션 종료 → VM별 GPU 종류·시간을 요청자에게.
