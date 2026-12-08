요청자: 실험 v18-H9 (v17-H1 워커 term_c45dbaa3, dispatch ctx_65b8f2a49fa6, 상위 S1; S1 msg_2713d2f89c07, 사용자 결정 12-12 Colab 세션 제한 풂)
종류: colab
보내는 사람·때: **S1이 S4에 보냄**(12-12(토) 00:00 KST부터 동시 세션 허용, 또는 그 전에 ntl- Colab 줄이 비면). 이 파일은 요청서로 커밋만 함.
시작 조건: v18-H9 CPU smoke 통과(analysis_v18/H9_14b_ep3/logs/smoke_cpu.log "### v18-H9 SMOKE 통과", 요청자가 알림). 입력 out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt(md5 2870ce631362d9044d1a2746fd5719e4)·probe.json(md5 a6b4f076b4d1a776f3c314eb58e21993)이 서버에 있을 것(bootstrap이 md5 확인).
실행물: analysis_v18/H9_14b_ep3/train_v18h9_run.py (python 스크립트, md5 fe6750bbfa0ae9031113a2d0f96af58c = v17-H1 train_v17h1_run.py(md5 5139221f)에서 **시작 가중치(V17H1 Stage 1 끝)·시작 점검 기대(1.0191/0.6222)·배치 seed 44·Stage 1 끝 상한 1.0191**과 이름·경로만, 설계 analysis_v18/H9_14b_ep3/design.md). 도구 analysis_v18/H9_14b_ep3/colab/ (get_gpu.sh, bootstrap.sh main, fetcher.sh, pinger.sh, vm_handover.py), 절차 colab/README.md
GPU: **모든 VM A100만**(`GPUS="A100 A100"`, v17-H1과 같은 27층 bf16, 배치 설정이 A100 탐침 결과). 둘 다 거절이면 10~15분 뒤 다시 시도, 세 번 연속 거절이면 요청자에게 알림. L4·T4에 올리지 않음(R15 L4 밀기 예외: 14B 27층).
**같은 VM 잇기(S8 R7, 해당할 때만)**: 앞 카드가 A100 VM에서 끝나고(CHAIN DONE + 받기 확인 + 앞 fetcher·pinger 끔) 그 VM의 남은 시간(그 VM_START + 3.7h − 지금) ≥ 1.0h이면 세션을 놓지 말고 같은 VM에서 v18-H9 VM 1:
  0) mkdir -p $S out/v18/H9/vmlogs; V18_START=$(date +%s); timeout 200 ~/.local/bin/colab exec -s <그 세션> -f analysis_v18/H9_14b_ep3/colab/vm_handover.py --timeout 180 2>&1 | tee out/v18/H9/vmlogs/handover_vm1.log  → "HANDOVER OK", GPU 메모리 ~0
  2) SES=<그 세션> REPO=$R MODE=main S=$S nohup bash analysis_v18/H9_14b_ep3/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &  ;  SES=<그 세션> S=$S nohup bash analysis_v18/H9_14b_ep3/colab/pinger.sh > /dev/null 2>&1 &
  3) SES=<그 세션> REPO=$R S=$S VM_START=<그 VM의 VM_START> bash analysis_v18/H9_14b_ep3/colab/bootstrap.sh main
  v18-H9 GPU 시간 = V18_START ~ 세션 종료. 앞이 14B가 아니면 14B 베이스는 새로 받음(약 3분).
STOP_H: 3.7 (VM마다). VM 이어 하기(`== H8 VM STOP ==`이면 README 5대로 새 A100 VM에서 같은 명령). **NTL_CFG는 주지 않음**(Stage 1 예산 8.0h가 코드에 있음, 탐침 안 함).
GPU 합: **10시간 안**(S1; 추정 약 8.4h = v17-H1 실측 8.36h, VM 3개). VM마다 GPU 종류와 GPU 시간을 요청자에게. 합 10시간에 닿을 VM은 잡기 전에 요청자에게 먼저.
세션 이름: ntl-v18h9 (같은 VM 잇기일 때만 앞 세션 이름). 12-12부터 다른 ntl- 세션과 동시에 돌 수 있음; 팀원 [?] 세션은 건드리지 않음.
명령 (새 VM, 저장소 루트, R=$PWD, S=$R/out/v18/H9/work):
  1) mkdir -p $S out/v18/H9/vmlogs; GPUS="A100 A100" bash analysis_v18/H9_14b_ep3/colab/get_gpu.sh 2>&1 | tee -a out/v18/H9/vmlogs/get_gpu_main_vm<n>.log ; VM_START=$(date +%s)
  2) REPO=$R MODE=main S=$S nohup bash analysis_v18/H9_14b_ep3/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &
     S=$S nohup bash analysis_v18/H9_14b_ep3/colab/pinger.sh > /dev/null 2>&1 &
  3) REPO=$R S=$S VM_START=$VM_START bash analysis_v18/H9_14b_ep3/colab/bootstrap.sh main      (STOP_H 기본 3.7)
하는 일: Qwen/Qwen3-14B-Base(공식 원본, revision 0b0bd373)를 VM에서 받고 sha256 확인 → 앞 27층 bf16(LoRA q·k·v·o 108개) → (첫 VM) bootstrap이 올린 V17H1 Stage 1 끝 가중치를 읽고 fold 0 540행 시작 점검(V17H1 끝 손실 1.0191·BA 0.6222 ±0.02) → V17H1 probe.json 그대로(탐침 없음) → 풀 전체 230,950행 Stage 1 셋째 epoch(lr 5e-5, warmup 5%, 배치 seed 44) → Stage 1 끝 검증 손실 ≤ 1.0191일 때만 Stage 2 fold 0~4 시드 42 → fold 0 fp16 추론 점검. 30분 체크포인트.
외부 가중치: Qwen/Qwen3-14B-Base 공식 원본(범용 사전학습 모델)과 우리가 우리 데이터로 학습한 V17H1 Stage 1 가중치(out/v17/H1, H11 → V17H1, 우리 것)뿐. 남이 학습한 가중치·어댑터·임베딩 없음.
산출물: out/v18/H9/ (run_main/ 체크포인트·Stage 1·fold 0~4 가중치(_s42)·조각·곡선·probe.json, oof.npz, v18h9_gpu_main.json, h8_fp16_check.npz), 로그: out/v18/H9/main.log, out/v18/H9/vmlogs/chain.log, base.log
완료 판정: chain.log "== CHAIN DONE: {'main': 'DONE'} ==" (main.log "== H8 MAIN GPU DONE ==")
이어 할 멈춤: "== H8 VM STOP ==" (README 5)
정상 알림만(멈추지 않음): 첫 VM "v17-H1 시작 가중치 … -> True" 줄, 점마다 "[stage1-val] …"·"H11 발산 점검 점 j/8 … -> 계속"(50% 전 점은 기록만, R17; lr을 다시 올리므로 처음 점이 1.0191보다 높은 것은 정상일 수 있음) — 50%·100% 점 줄과 "v17-H1 Stage 1 끝 점검 … vs 앞 epoch 끝 1.0191 …" 줄을 요청자에게 알림.
실패·멈춤 판정: "== H8 CURVE STOP ==" (발산, 또는 "v17-H1 Stage 1 끝 검증 손실 … > 앞 epoch 끝 1.0191: Stage 2를 하지 않습니다" = 실패 기준), "v17-H1 시작 점검 실패", "== H8 BUDGET STOP ==", "== H8 FAIL ==", "CUDA out of memory", "T0 실패", Traceback → 이어 하지 말고 세션 종료, 요청자에게 로그 끝 30줄
