요청자: 실험 v17-H1 (v15-H11 워커 term_c45dbaa3, dispatch ctx_65b8f2a49fa6, 상위 S1 ctx_e33261833b1a; S8 반성 6회 3.2·R19)
종류: colab
순서: **v16-H6 다음(대기 1)**. v16-H4(둘째 시드)는 대기 2(S1). Colab 동시 1세션. 시작 조건: v17-H1 CPU smoke 통과(analysis_v17/H1_14b_ep2/logs/smoke_cpu.log "### v17-H1 SMOKE 통과", 요청자가 알림).
실행물: analysis_v17/H1_14b_ep2/train_v17h1_run.py (python 스크립트, md5 5139221fcc9449a5afb1a3c74b1f77f1 = H11 2판 train_h11_run.py(md5 b50e700c)에서 **시작 가중치(H11 Stage 1 끝 out/v15/H11/run_main/ntl_lora_v15h11_stage1.pt, md5 6b21c110…)와 lr 5e-5·warmup 5%**만, 설계 analysis_v17/H1_14b_ep2/design.md). 도구 analysis_v17/H1_14b_ep2/colab/ (get_gpu.sh, bootstrap.sh main, fetcher.sh, pinger.sh, vm_handover.py), 절차 colab/README.md
GPU: **모든 VM A100만**(`GPUS="A100 A100"`, H11과 같은 27층 bf16, 배치 설정이 H11 A100 탐침 결과). 둘 다 거절이면 10~15분 뒤 다시 시도, 세 번 연속 거절이면 요청자에게 알림. L4·T4에 올리지 않음(R15 L4 밀기 예외: 14B 27층).
**같은 VM 잇기(S8 R7)**: v16-H6이 A100 VM에서 끝나고(H6 CHAIN DONE + H6 받기 확인 + H6 fetcher·pinger 끔) 그 VM의 남은 시간(그 VM_START + 3.7h − 지금) ≥ 1.0h이면 세션을 놓지 말고 같은 VM에서 v17-H1 VM 1:
  0) mkdir -p $S out/v17/H1/vmlogs; V17_START=$(date +%s); timeout 200 ~/.local/bin/colab exec -s <그 세션> -f analysis_v17/H1_14b_ep2/colab/vm_handover.py --timeout 180 2>&1 | tee out/v17/H1/vmlogs/handover_vm1.log  → "HANDOVER OK", GPU 메모리 ~0
  2) SES=<그 세션> REPO=$R MODE=main S=$S nohup bash analysis_v17/H1_14b_ep2/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &  ;  SES=<그 세션> S=$S nohup bash analysis_v17/H1_14b_ep2/colab/pinger.sh > /dev/null 2>&1 &
  3) SES=<그 세션> REPO=$R S=$S VM_START=<그 VM의 VM_START> bash analysis_v17/H1_14b_ep2/colab/bootstrap.sh main
  v17-H1 GPU 시간 = V17_START ~ 세션 종료. 앞이 Mistral이라 14B 베이스는 새로 받음(약 3분). 남은 시간이 모자라면 새 A100 VM에서 아래 1~3.
STOP_H: 3.7 (VM마다). VM 이어 하기(`== H8 VM STOP ==`이면 README 5대로 새 A100 VM에서 같은 명령). **NTL_CFG는 주지 않음**(Stage 1 예산 8.0h가 코드에 있음, 탐침 안 함).
GPU 합: **10시간 안**(S1; 추정 약 8.3h = Stage 1 7.07h + Stage 2·합치기·fp16 0.77h + VM 준비·끝 버림). VM마다 GPU 종류와 GPU 시간을 요청자에게. 합 10시간에 닿을 VM은 잡기 전에 요청자에게 먼저.
세션 이름: ntl-v17h1 (같은 VM 잇기일 때만 앞 세션 이름)
명령 (새 VM, 저장소 루트, R=$PWD, S=$R/out/v17/H1/work):
  1) mkdir -p $S out/v17/H1/vmlogs; GPUS="A100 A100" bash analysis_v17/H1_14b_ep2/colab/get_gpu.sh 2>&1 | tee -a out/v17/H1/vmlogs/get_gpu_main_vm<n>.log ; VM_START=$(date +%s)
  2) REPO=$R MODE=main S=$S nohup bash analysis_v17/H1_14b_ep2/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &
     S=$S nohup bash analysis_v17/H1_14b_ep2/colab/pinger.sh > /dev/null 2>&1 &
  3) REPO=$R S=$S VM_START=$VM_START bash analysis_v17/H1_14b_ep2/colab/bootstrap.sh main      (STOP_H 기본 3.7)
하는 일: Qwen/Qwen3-14B-Base(공식 원본, revision 0b0bd373)를 VM에서 받고 sha256 확인 → 앞 27층 bf16(LoRA q·k·v·o 108개) → (첫 VM) bootstrap이 올린 H11 Stage 1 끝 가중치를 읽고 fold 0 540행 시작 점검(H11 끝 손실 1.0999·BA 0.5741 ±0.02) → H11 probe.json 그대로(탐침 없음) → 풀 전체 230,950행 Stage 1 한 epoch 더(lr 5e-5, warmup 5%, 배치 seed 43) → Stage 1 끝 검증 손실 ≤ 1.0999일 때만 Stage 2 fold 0~4 시드 42 → fold 0 fp16 추론 점검. 30분 체크포인트.
외부 가중치: Qwen/Qwen3-14B-Base 공식 원본(범용 사전학습 모델)과 우리가 우리 데이터로 처음부터 학습한 v15-H11 Stage 1 가중치(out/v15/H11, 우리 것)뿐. 남이 학습한 가중치·어댑터·임베딩 없음.
산출물: out/v17/H1/ (run_main/ 체크포인트·Stage 1·fold 0~4 가중치(_s42)·조각·곡선·probe.json, oof.npz, v17h1_gpu_main.json, h8_fp16_check.npz), 로그: out/v17/H1/main.log, out/v17/H1/vmlogs/chain.log, base.log
완료 판정: chain.log "== CHAIN DONE: {'main': 'DONE'} ==" (main.log "== H8 MAIN GPU DONE ==")
이어 할 멈춤: "== H8 VM STOP ==" (README 5)
정상 알림만(멈추지 않음): 첫 VM "v17-H1 시작 가중치 … -> True" 줄, 점마다 "[stage1-val] …"·"H11 발산 점검 점 j/8 … -> 계속"(50% 전 점은 기록만, R17) — 50%·100% 점 줄과 "v17-H1 Stage 1 끝 점검 …" 줄을 요청자에게 알림.
실패·멈춤 판정: "== H8 CURVE STOP ==" (발산, 또는 "v17-H1 Stage 1 끝 검증 손실 … > H11 끝 1.0999: Stage 2를 하지 않습니다"), "v17-H1 시작 점검 실패", "== H8 BUDGET STOP ==", "== H8 FAIL ==", "CUDA out of memory", "T0 실패", Traceback → 이어 하지 말고 세션 종료, 요청자에게 로그 끝 30줄
