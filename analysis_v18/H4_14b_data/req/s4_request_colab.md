요청자: 실험 v18-H4 이어 하기 (T1, task task_1f1a3dd80776, dispatch ctx_1d1303068784, 터미널 term_ce640a86, 상위 S1; 스펙 out/orchestration/spec_T1_v18_H4colab.md)
종류: colab
순서: **대기 4** (S1: 12-12 00:00 전에는 ntl- 1세션을 v18-H9 L4가 씀 → 12-12 00:00 세션 제한이 풀리면 나란히. 그 전에 세션이 비는 틈(예: v18-H9 끝)이 있으면 먼저 돌려도 됨).
시작 조건: CPU smoke 통과(expq h4c_smoke, analysis_v18/H4_14b_data/logs/smoke_cpu_h4c.log "### H4c SMOKE 통과"). 입력은 서버 out/v18/H4/ (PC 체크포인트 run_main/ntl_lora_v18h4_stage1_ckpt.pt md5 32d74760…, 10,802/17,185스텝; probe.json md5 10c5f26f…; 풀 D md5 a489cd39…; bootstrap이 md5 확인).
실행물: analysis_v18/H4_14b_data/train_h4v18c_run.py (md5 69572c6d45ec82e8bb3358d6efbff679; make_h4v18c_run.py가 PC train_h4v18.py md5 20360d93…에서 만듦: 경로·VM STOP·첫 VM 이어 하기 점검만 더함, 학습 식·nf4 그대로). 도구 analysis_v18/H4_14b_data/colab/ (get_gpu.sh, bootstrap.sh main, fetcher.sh, pinger.sh, vm_handover.py), 절차 colab/README.md. 설계 analysis_v18/H4_14b_data/design.md 맨 아래 덧붙임(결과 전, 커밋 9ffe366).
GPU: **L4** (`GPUS="L4 L4"`). nf4 + bf16(PC와 같음). **T4 안 씀**(bf16 assert; fp16이면 이어 하기가 아님). A100은 다른 카드 몫(쓰여도 같은 경로).
같은 VM 잇기(해당할 때): 앞 카드가 14B L4 VM에서 끝나고(CHAIN DONE + 받기 확인 + 앞 fetcher·pinger 끔) 남은 시간 ≥ 1.0h이면 README 0(vm_handover.py) 뒤 같은 세션에서 VM 1 (14B 베이스를 다시 받지 않음).
STOP_H: **2.0** (VM마다, S1 "VM 2h 단위"). 더 긴 VM(≤ 3.7)이 되면 그만큼 줘도 됨. **NTL_CFG 주지 않음**(bootstrap이 거절). VM STOP이면 README 5대로 새 VM에서 같은 명령.
GPU 합: **첫 VM 실측 초/스텝으로 요청자가 셈 × 1.2를 상한으로 정해 알림**(추정 약 26h; 30h 넘으면 S1 결정 요청, 기본값 계속). 그 알림 전에는 VM 1개만. VM마다 GPU 종류·GPU 시간을 요청자에게.
세션 이름: ntl-v18h4 (같은 VM 잇기일 때만 앞 세션 이름). 팀원 [?] 세션은 건드리지 않음.
명령 (새 VM, 저장소 루트, R=$PWD, S=$R/out/v18/H4/work):
  1) mkdir -p $S out/v18/H4/vmlogs; GPUS="L4 L4" bash analysis_v18/H4_14b_data/colab/get_gpu.sh 2>&1 | tee -a out/v18/H4/vmlogs/get_gpu_main_vm<n>.log ; VM_START=$(date +%s)
  2) REPO=$R MODE=main S=$S nohup bash analysis_v18/H4_14b_data/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &
     S=$S nohup bash analysis_v18/H4_14b_data/colab/pinger.sh > /dev/null 2>&1 &
  3) STOP_H=2.0 REPO=$R S=$S VM_START=$VM_START bash analysis_v18/H4_14b_data/colab/bootstrap.sh main
하는 일: Qwen/Qwen3-14B-Base(공식 원본, revision 0b0bd373)를 VM에서 받고 sha256 확인 → 앞 27층 nf4(LoRA q·k·v·o 108개) → PC probe.json(P2 4 x 2) → (VM 1) PC 체크포인트 가중치로 fold 0 540행 이어 하기 점검(PC 62.5% 점 1.2032 / 0.5426 ±0.02) → 풀 D Stage 1 남은 6,383스텝(곡선 점 6·7·8, 멈춤 규칙 설계 7장) → Stage 2 fold 0~4 시드 42 → oof.npz. 30분 체크포인트, VM 끝 10분 전 체크포인트로 멈춤.
외부 가중치: 없음 — Qwen/Qwen3-14B-Base 공식 원본(범용 사전학습 모델, revision 0b0bd373)과 우리가 우리 데이터로 학습한 v18-H4 PC 체크포인트뿐. 남이 학습한 가중치·어댑터·임베딩 없음.
산출물: out/v18/H4/ (run_main/ 체크포인트·Stage 1·fold 0~4 가중치(_s42)·조각·곡선·H4c_resume_check.json, oof.npz, h4v18_gpu_main.json), 로그 out/v18/H4/main.log, out/v18/H4/vmlogs/chain.log, base.log
완료 판정: chain.log "== CHAIN DONE: {'main': 'DONE'} ==" (main.log "== H4v18 MAIN GPU DONE ==")
이어 할 멈춤: "== H4v18 VM STOP ==" (README 5)
요청자에게 바로 알릴 정상 줄: VM 1 "H4c 이어 하기 점검: … -> 맞음" 줄과 vm_setup 패키지 판 줄, 첫 VM 끝의 마지막 "[stage1] <k>/17185 loss … | <분>" 줄들(초/스텝 셈), 곡선 점 6·7·8 "[H4v18 곡선] …" 줄, "Stage 2 fold 0 BA …".
실패·멈춤 판정: "== H4v18 RESUME MISMATCH ==", "== H4v18 DIVERGE STOP ==", "== H4v18 CURVE STOP ==", "== H4v18 FAIL ==", "STAGE1 미완료", "CUDA out of memory", "T0 실패", AssertionError, Traceback → 이어 하지 말고 세션 종료, 요청자에게 로그 끝 30줄
