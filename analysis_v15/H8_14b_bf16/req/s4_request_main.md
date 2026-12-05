요청자: 실험 v15-H8 (dispatch:ctx_f65ee9dc9f76, 이전 이름 v15-H6c를 S1이 바꿈, 사용자 결정 U3)
종류: colab
실행물: analysis_v15/H8_14b_bf16/train_h8_run.py (python 스크립트, 노트북 아님). 도구 analysis_v15/H8_14b_bf16/colab/ (get_gpu.sh, bootstrap.sh main, fetcher.sh, pinger.sh), 절차 analysis_v15/H8_14b_bf16/colab/README.md
줄: U3의 줄 A(14B 앞 18층 본 학습). 빈 줄이 먼저 나면 그 줄로 바로(GPU를 놀리지 않게). 지금 도는 v15-H6c P0(줄 B, L4)는 그 VM 안에서 끝나는 데까지만 두고 nf4 VM은 더 잡지 않음.
GPU: **A100 우선, 안 되면 L4. T4는 쓰지 않음**(bf16 14B, design.md 0·4장). `GPUS="A100 A100 L4 L4"`. 잡을 때 출력(거절 문구 포함)을 out/v15/H8/vmlogs/get_gpu_main_vm<n>.log에 그대로. 넷 다 거절이면 그 차례는 넘기고 다음에 다시.
STOP_H: 3.7 (VM마다). 이어 하는 VM은 A100·L4 어느 쪽이든 됨.
명령 (저장소 루트, R=$PWD, S=$R/out/v15/H8/work):
  1) mkdir -p $S out/v15/H8/vmlogs; GPUS="A100 A100 L4 L4" bash analysis_v15/H8_14b_bf16/colab/get_gpu.sh 2>&1 | tee -a out/v15/H8/vmlogs/get_gpu_main_vm<n>.log ; VM_START=$(date +%s)
  2) REPO=$R MODE=main S=$S nohup bash analysis_v15/H8_14b_bf16/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &
     S=$S nohup bash analysis_v15/H8_14b_bf16/colab/pinger.sh > /dev/null 2>&1 &
  3) REPO=$R S=$S VM_START=$VM_START bash analysis_v15/H8_14b_bf16/colab/bootstrap.sh main      (STOP_H 기본 3.7, NTL_CFG 없음)
하는 일: Qwen/Qwen3-14B-Base(공식 원본, revision 0b0bd373)를 VM에서 받고 sha256 확인 → 앞 18층 bf16(양자화 없음, 메모리 상한 없음) → 첫 VM 탐침(P1~P7) → 풀 전체 230,950행 Stage 1 1 epoch → Stage 2 fold 0~4 시드 42 → fold 0 fp16 추론 점검. 30분 체크포인트, VM 이어 하기.
외부 가중치: Qwen/Qwen3-14B-Base 공식 원본(범용 사전학습 모델)뿐. 남이 학습한 가중치·어댑터 없음. PC·H6c nf4 체크포인트도 안 씀.
예상(추정): A100이면 VM 2~3개, GPU 합 약 7~8시간 / L4이면 VM 5개, 약 16~18시간. **GPU 합 한도 20시간**(S1). VRAM: 백본 bf16 약 12.6GiB + 활성값(탐침이 GPU 전체의 90% 안에서 고름).
산출물: out/v15/H8/ (run_main/ 체크포인트·Stage 1·fold 0~4 가중치·조각·곡선·probe.json, oof.npz, h8_gpu_main.json, h8_fp16_check.npz), 로그: out/v15/H8/main.log, out/v15/H8/vmlogs/chain.log, base.log, fetch.log
완료 판정: chain.log "== CHAIN DONE: {'main': 'DONE'} ==" (main.log "== H8 MAIN GPU DONE ==")
이어 할 멈춤: "== H8 VM STOP ==" (README 5: 받은 체크포인트 스텝 확인 → 세션 종료 → 새 VM에서 1~3)
정상 알림만: "== H8 BUDGET FRAC 0.7 ==" (예산 때문에 Stage 1 앞 70%로 자동 시작, 계속 진행. 요청자에게만 알림)
실패·멈춤 판정: "== H8 CURVE STOP ==" (chain CURVE_STOP), "== H8 BUDGET STOP ==" (chain BUDGET_STOP), "== H8 FAIL ==", "CUDA out of memory", "T0 실패", Traceback → 이어 하지 말고 세션 종료, 요청자에게 로그 끝 30줄
VM마다: GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 요청자(ctx_f65ee9dc9f76)에게. 합 20시간에 닿을 VM은 잡기 전에 요청자에게 먼저.
