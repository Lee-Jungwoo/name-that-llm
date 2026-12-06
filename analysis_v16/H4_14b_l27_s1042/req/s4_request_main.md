요청자: 실험 v16-H4 (준비: v15-H11 워커 dispatch:ctx_7691d3040f35, 상위 S1 ctx_e33261833b1a, S1 msg_d3884bed4a74)
종류: colab
순서: **v15-H11 다음**(Colab 동시 1세션). H11이 발산 멈춤(`== H8 CURVE STOP ==`)으로 끝나면 이 요청은 거둠(S1). 시작 조건: v16-H4 CPU smoke 통과(analysis_v16/H4_14b_l27_s1042/logs/smoke_cpu.log "### v16-H4 SMOKE 통과", 요청자가 알림).
실행물: analysis_v16/H4_14b_l27_s1042/train_h4_run.py (python 스크립트, md5 5da438795706bb72a64a63d92d39a2a1 = H11 2판 train_h11_run.py(md5 b50e700c, 발산 멈춤은 학습 EMA도 오를 때만)에서 seed 42 → 1042만, 설계 analysis_v16/H4_14b_l27_s1042/design.md). 도구 analysis_v16/H4_14b_l27_s1042/colab/ (get_gpu.sh, bootstrap.sh main, fetcher.sh, pinger.sh, vm_handover.py), 절차 colab/README.md
GPU: **모든 VM A100만**(`GPUS="A100 A100"`, H11과 같은 까닭: 27층 bf16 약 18GiB, 이어 하는 VM이 probe.json 설정을 씀). 둘 다 거절이면 10~15분 뒤 다시 시도, 세 번 연속 거절이면 요청자에게 알림. L4·T4에 올리지 않음.
**같은 VM 잇기(S8 R7)**: H11이 A100 VM에서 끝나고(`== CHAIN DONE: {'main': 'DONE'} ==` + H11 받기 확인 + H11 fetcher·pinger 끔) 그 VM의 남은 시간(그 VM_START + 3.7h − 지금) ≥ 1.0h이면 세션을 놓지 말고 같은 VM에서 H4 VM 1:
  0) mkdir -p $S out/v16/H4/vmlogs; H4_START=$(date +%s); timeout 200 ~/.local/bin/colab exec -s <그 세션> -f analysis_v16/H4_14b_l27_s1042/colab/vm_handover.py --timeout 180 2>&1 | tee out/v16/H4/vmlogs/handover_vm1.log  → "HANDOVER OK", GPU 메모리 ~0
  2) SES=<그 세션> REPO=$R MODE=main S=$S nohup bash analysis_v16/H4_14b_l27_s1042/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &  ;  SES=<그 세션> S=$S nohup bash analysis_v16/H4_14b_l27_s1042/colab/pinger.sh > /dev/null 2>&1 &
  3) NTL_CFG='{"main_budget_h": 11.0}' SES=<그 세션> REPO=$R S=$S VM_START=<그 VM의 VM_START> bash analysis_v16/H4_14b_l27_s1042/colab/bootstrap.sh main
  H4 GPU 시간 = H4_START ~ 세션 종료. 남은 시간이 모자라면 새 A100 VM에서 아래 1~3.
STOP_H: 3.7 (VM마다). VM 이어 하기(`== H8 VM STOP ==`이면 README 5대로 새 A100 VM에서 같은 명령).
GPU 합: **12시간 안**(H11과 같게, S1 msg_078e1868a621 기본값 적용; 추정 약 9시간: H11 VM 1 실측 0.882초/스텝 기준 학습 약 7.8h + VM 준비). **모든 VM에서 bootstrap 앞에 `NTL_CFG='{"main_budget_h": 11.0}'`**(VM 1 탐침이 Stage 1 예산 9.852h를 probe.json에 적음, 코드·md5 그대로). VM마다 GPU 종류와 GPU 시간을 요청자에게. 합 12시간에 닿을 VM은 잡기 전에 요청자에게 먼저.
세션 이름: ntl-v16h4 (같은 VM 잇기일 때만 앞 세션 이름)
명령 (새 VM, 저장소 루트, R=$PWD, S=$R/out/v16/H4/work):
  1) mkdir -p $S out/v16/H4/vmlogs; GPUS="A100 A100" bash analysis_v16/H4_14b_l27_s1042/colab/get_gpu.sh 2>&1 | tee -a out/v16/H4/vmlogs/get_gpu_main_vm<n>.log ; VM_START=$(date +%s)
  2) REPO=$R MODE=main S=$S nohup bash analysis_v16/H4_14b_l27_s1042/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &
     S=$S nohup bash analysis_v16/H4_14b_l27_s1042/colab/pinger.sh > /dev/null 2>&1 &
  3) NTL_CFG='{"main_budget_h": 11.0}' REPO=$R S=$S VM_START=$VM_START bash analysis_v16/H4_14b_l27_s1042/colab/bootstrap.sh main      (STOP_H 기본 3.7)
하는 일: Qwen/Qwen3-14B-Base(공식 원본, revision 0b0bd373)를 VM에서 받고 sha256 확인(같은 VM에서 이미 확인했으면 안 받음) → 앞 27층 bf16(LoRA q·k·v·o 108개) → 첫 VM 탐침 → 풀 전체 230,950행 Stage 1 1 epoch(lr 1e-4, warmup 10%, **seed 1042**) → Stage 2 fold 0~4 **시드 1042** → fold 0 fp16 추론 점검. 30분 체크포인트.
외부 가중치: Qwen/Qwen3-14B-Base 공식 원본(범용 사전학습 모델)뿐. 처음부터 우리 데이터로 LoRA 학습. 남이 학습한 가중치·어댑터 없음, H11 체크포인트도 안 씀.
산출물: out/v16/H4/ (run_main/ 체크포인트·Stage 1·fold 0~4 가중치(_s1042)·조각·곡선·probe.json, oof.npz, h4_gpu_main.json, h8_fp16_check.npz), 로그: out/v16/H4/main.log, out/v16/H4/vmlogs/chain.log, base.log
완료 판정: chain.log "== CHAIN DONE: {'main': 'DONE'} ==" (main.log "== H8 MAIN GPU DONE ==")
이어 할 멈춤: "== H8 VM STOP ==" (README 5)
정상 알림만(멈추지 않음): 25%·50% 점 "H8 곡선 점검 점 2/8·4/8 … 기록만 하고 계속" 또는 "… -> 계속", 점마다 "H11 발산 점검 점 j/8 … -> 계속"(문구는 H11 코드 그대로) — 25%·50% 점 줄을 요청자에게 알림.
실패·멈춤 판정: "== H8 CURVE STOP == H11 발산 …", "== H8 BUDGET STOP ==", "== H8 FAIL ==", "CUDA out of memory", "T0 실패", Traceback → 이어 하지 말고 세션 종료, 요청자에게 로그 끝 30줄
