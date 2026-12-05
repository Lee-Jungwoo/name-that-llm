요청자: 실험 v15-H6c (dispatch:ctx_f65ee9dc9f76)
종류: colab
실행물: analysis_v15/H6c_colab/train_h6c_run.py (python 스크립트, 노트북 아님) — 도구 analysis_v15/H6c_colab/colab/ (get_gpu.sh, bootstrap.sh MODE=p0, fetcher.sh, pinger.sh), 절차 analysis_v15/H6c_colab/colab/README.md
순서: **R14(T4, 도는 중) → R9b → H6c** (겹치지 않음, 한 세션씩). R14가 끝났을 때 R9b 요청이 아직 queue.md에 없으면 GPU를 놀리지 말고 H6c를 먼저 해 주세요.
GPU: **A100 우선, 안 되면 L4, 둘 다 거절이면 T4** (사용자 12-06). `GPUS="A100 A100 L4 L4 T4"`, 잡을 때 출력(거절 문구)을 out/v15/H6c/vmlogs/get_gpu_p0_vm<n>.log에 그대로.
명령 (저장소 루트, R=$PWD, S=$R/out/v15/H6c/work):
  1) GPUS="A100 A100 L4 L4 T4" bash analysis_v15/H6c_colab/colab/get_gpu.sh 2>&1 | tee -a out/v15/H6c/vmlogs/get_gpu_p0_vm1.log ; VM_START=$(date +%s)
  2) REPO=$R MODE=p0 S=$S nohup bash analysis_v15/H6c_colab/colab/fetcher.sh > $S/fetcher_p0.out 2>&1 &
     S=$S nohup bash analysis_v15/H6c_colab/colab/pinger.sh > /dev/null 2>&1 &
  3) REPO=$R S=$S VM_START=$VM_START bash analysis_v15/H6c_colab/colab/bootstrap.sh p0      (STOP_H 기본 3.7, NTL_CFG 없음)
하는 일: 베이스 Qwen/Qwen3-14B-Base(공식 원본, revision 0b0bd373, 29.5GB)를 VM에서 받고 sha256 확인 → PC가 멈춘 Stage 1 체크포인트(2,374/5,623스텝, md5 d3ed4c7c…)에서 이어 하기 → Stage-1만 fold 0 → Stage 2 fold 0 시드 42.
외부 가중치: Qwen/Qwen3-14B-Base(Qwen 공식 원본 범용 사전학습 모델) + 그것에서 우리가 PC에서 학습한 Stage 1 이어 하기 파일. 남이 학습한 가중치·어댑터 없음.
예상: GPU 시간 약 2.1시간(A100, 추정: 준비·베이스 받기 0.3 + Stage 1 남은 3,249스텝 약 1.4 + Stage 2 0.3), VM 1개. VRAM: 상한 10.5GiB(PC 실측 최대 6.3GiB). P0 GPU 승인 합 6시간(넘을 VM은 잡지 말고 알림).
산출물: out/v15/H6c/ (run_p0/ 체크포인트·Stage 1·fold 0 가중치·곡선, h6_p0_fold0_logits.npz, h6_p0_L42.npz, h6_gpu_p0.json), 로그: out/v15/H6c/p0.log, out/v15/H6c/vmlogs/chain.log, base.log, fetch.log
완료 판정: chain.log "== CHAIN DONE: {'p0': 'DONE'} ==" (p0.log "== H6c P0 GPU DONE ==") / 이어 할 멈춤: "== H6c VM STOP ==" (README 5) / 실패 판정: "== H6c RESUME MISMATCH ==", "== H6c FAIL ==", "CUDA out of memory", "T0 실패", Traceback → 이어 하지 말고 세션 종료, 요청자에게 로그 끝 30줄
끝나면: VM별 GPU 종류·GPU 시간(VM_START ~ 세션 종료)을 요청자(ctx_f65ee9dc9f76)에게.
