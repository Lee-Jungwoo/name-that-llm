요청자: 실험 v18-H9 (v17-H1 워커 term_c45dbaa3, dispatch ctx_65b8f2a49fa6, 상위 S1; S1 msg_2713d2f89c07, **L4 판 S1 msg_2744da7c5b63·S8 반성 12회 4.1**, design.md 12장)
**2판(L4 판)**: 1판(A100만, 17:32부터 Bad Gateway로 시작 못 함)을 이것으로 바꿉니다.
종류: colab
보내는 사람·때: 요청자가 S4에 보냄(S1 지시: 지금 L4로).
시작 조건: v18-H9 L4 판 CPU smoke 통과(expq v18_h9_smoke-2, logs/smoke_cpu.log "### v18-H9 SMOKE 통과", 요청자가 알림). 입력 out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt(md5 2870ce631362d9044d1a2746fd5719e4)·probe.json(md5 a6b4f076b4d1a776f3c314eb58e21993)(bootstrap이 md5 확인).
실행물: analysis_v18/H9_14b_ep3/train_v18h9_run.py (python 스크립트, md5는 smoke 통과 알림에 적음; v17-H1 train_v17h1_run.py(md5 5139221f)에서 시작 가중치(V17H1 Stage 1 끝)·시작 점검 기대(1.0191/0.6222)·배치 seed 44·Stage 1 끝 상한 1.0191 + **L4 판: 순서 배치 8(A100 8x1 = L4 4x2 같은 순서·스텝), L4 탐침 P2 ≤ 21GiB(probe_l4.json), A100↔L4 체크포인트 이어 하기**, 설계 analysis_v18/H9_14b_ep3/design.md 12장). 도구 analysis_v18/H9_14b_ep3/colab/ (get_gpu.sh, bootstrap.sh main, fetcher.sh, pinger.sh, vm_handover.py), 절차 colab/README.md
GPU: **L4** (`GPUS="L4"`). bf16 그대로. A100이 잡히면 그 VM은 **v18-H8 27B가 먼저**(S1, R20). 12-12 00:00 전 ntl- 1세션이므로: v18-H9 L4 VM마다 2h 경계에서 끝나면 다음 VM을 잡기 전에 27B용 A100을 먼저 시도하고, 잡히면 27B, 아니면 v18-H9 L4 VM을 다음으로(기본값: 넘긴다). v18-H9를 A100에 올리는 것은 27B가 끝난 뒤(같은 체크포인트로 이어짐, `GPUS="A100"`). T4에는 올리지 않음.
**같은 VM 잇기(S8 R7, 해당할 때만)**: 앞 카드가 VM에서 끝나고(CHAIN DONE + 받기 확인 + 앞 fetcher·pinger 끔) 그 VM의 남은 시간(그 VM_START + STOP_H − 지금) ≥ 1.0h이면 세션을 놓지 말고 같은 VM에서 v18-H9 VM 1:
  0) mkdir -p $S out/v18/H9/vmlogs; V18_START=$(date +%s); timeout 200 ~/.local/bin/colab exec -s <그 세션> -f analysis_v18/H9_14b_ep3/colab/vm_handover.py --timeout 180 2>&1 | tee out/v18/H9/vmlogs/handover_vm1.log  → "HANDOVER OK", GPU 메모리 ~0
  2) SES=<그 세션> REPO=$R MODE=main S=$S nohup bash analysis_v18/H9_14b_ep3/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &  ;  SES=<그 세션> S=$S nohup bash analysis_v18/H9_14b_ep3/colab/pinger.sh > /dev/null 2>&1 &
  3) STOP_H=<그 VM 남은 몫> SES=<그 세션> REPO=$R S=$S VM_START=<그 VM의 VM_START> bash analysis_v18/H9_14b_ep3/colab/bootstrap.sh main
  v18-H9 GPU 시간 = V18_START ~ 세션 종료. 앞이 14B가 아니면 14B 베이스는 새로 받음(약 3분).
STOP_H: **2.0** (VM마다, S1: 2h 단위로 끊어 체크포인트). VM 이어 하기(`== H8 VM STOP ==`이면 README 5대로 새 VM에서 같은 명령). **NTL_CFG는 주지 않음**(L4 탐침·Stage 1 예산은 코드가 정함).
GPU 합: **상한은 첫 L4 VM 탐침 뒤 요청자가 정해 알림**(design 12.2: L4 예상 × 1.2, 30h 넘으면 S1 결정 요청 — 기본값 L4로 Stage 1만, A100 잡히면 이어 함). 그 알림 전에는 첫 L4 VM 하나만. VM마다 GPU 종류와 GPU 시간을 요청자에게.
세션 이름: ntl-v18h9 (같은 VM 잇기일 때만 앞 세션 이름). 12-12부터 다른 ntl- 세션과 동시에 돌 수 있음; 팀원 [?] 세션은 건드리지 않음.
명령 (새 VM, 저장소 루트, R=$PWD, S=$R/out/v18/H9/work):
  1) mkdir -p $S out/v18/H9/vmlogs; GPUS="L4" bash analysis_v18/H9_14b_ep3/colab/get_gpu.sh 2>&1 | tee -a out/v18/H9/vmlogs/get_gpu_main_vm<n>.log ; VM_START=$(date +%s)
  2) REPO=$R MODE=main S=$S nohup bash analysis_v18/H9_14b_ep3/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &
     S=$S nohup bash analysis_v18/H9_14b_ep3/colab/pinger.sh > /dev/null 2>&1 &
  3) STOP_H=2.0 REPO=$R S=$S VM_START=$VM_START bash analysis_v18/H9_14b_ep3/colab/bootstrap.sh main
하는 일: Qwen/Qwen3-14B-Base(공식 원본, revision 0b0bd373)를 VM에서 받고 sha256 확인 → 앞 27층 bf16(LoRA q·k·v·o 108개) → (첫 VM) bootstrap이 올린 V17H1 Stage 1 끝 가중치를 읽고 fold 0 540행 시작 점검(V17H1 끝 손실 1.0191·BA 0.6222 ±0.02) → **L4 VM이면 L4 탐침(P2 4 x 2, 최대 ≤ 21GiB, 첫 L4 VM만, probe_l4.json), A100 VM이면 V17H1 probe.json(P3 8 x 1)** → 풀 전체 230,950행 Stage 1 셋째 epoch(lr 5e-5, warmup 5%, 배치 seed 44) → Stage 1 끝 검증 손실 ≤ 1.0191일 때만 Stage 2 fold 0~4 시드 42 → fold 0 fp16 추론 점검. 30분 체크포인트.
외부 가중치: Qwen/Qwen3-14B-Base 공식 원본(범용 사전학습 모델)과 우리가 우리 데이터로 학습한 V17H1 Stage 1 가중치(out/v17/H1, H11 → V17H1, 우리 것)뿐. 남이 학습한 가중치·어댑터·임베딩 없음.
산출물: out/v18/H9/ (run_main/ 체크포인트·Stage 1·fold 0~4 가중치(_s42)·조각·곡선·probe.json, oof.npz, v18h9_gpu_main.json, h8_fp16_check.npz), 로그: out/v18/H9/main.log, out/v18/H9/vmlogs/chain.log, base.log
완료 판정: chain.log "== CHAIN DONE: {'main': 'DONE'} ==" (main.log "== H8 MAIN GPU DONE ==")
이어 할 멈춤: "== H8 VM STOP ==" (README 5)
정상 알림만(멈추지 않음): **첫 L4 VM의 "v18-H9 L4: P2 4 x 2 | 최대 …GiB | … s/스텝 … L4 예상 Stage 1 …h … | Stage 1 예산 …" 줄(바로 요청자에게, 상한 셈)**, 첫 VM "v17-H1 시작 가중치 … -> True" 줄, 점마다 "[stage1-val] …"·"H11 발산 점검 점 j/8 … -> 계속"(50% 전 점은 기록만, R17; lr을 다시 올리므로 처음 점이 1.0191보다 높은 것은 정상일 수 있음) — 50%·100% 점 줄과 "v17-H1 Stage 1 끝 점검 … vs 앞 epoch 끝 1.0191 …" 줄을 요청자에게 알림.
실패·멈춤 판정: "v18-H9 L4 탐침 멈춤"(P2 > 21GiB 또는 OOM), "== H8 CURVE STOP ==" (발산, 또는 "v17-H1 Stage 1 끝 검증 손실 … > 앞 epoch 끝 1.0191: Stage 2를 하지 않습니다" = 실패 기준), "v17-H1 시작 점검 실패", "== H8 BUDGET STOP ==", "== H8 FAIL ==", "CUDA out of memory", "T0 실패", Traceback → 이어 하지 말고 세션 종료, 요청자에게 로그 끝 30줄
