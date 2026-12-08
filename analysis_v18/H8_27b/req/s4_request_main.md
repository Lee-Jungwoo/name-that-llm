**보냄 12-08 (T1 task_b02cb20cb227, dispatch ctx_52aa363212d6). 시작 조건 충족: R27 고침(반성 11회 4.1, 27B는 B0로 막지 않음) + R30 읽기 탐침 통과(비공개 데이터셋 첫 읽기 26.90GB 환산 2.4분, design 11장).**

요청자: 실험 v18-H8 실행 (dispatch:ctx_52aa363212d6, term_f1767389, 상위 S1 ctx_e33261833b1a; 앞 설계 T1 ctx_19d3ce388928)
종류: colab
외부 가중치: Qwen/Qwen3.8-27B 공식 원본(개발사 post-trained 범용 모델, Base 판 없음 — S1 msg_58b21b4b9578 승인), revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0, Apache-2.0. 조각 1~9번과 16번(norm)만 받고 HF LFS sha256 대조. 처음부터 우리 데이터로 LoRA·머리 학습. 남이 학습한 가중치·어댑터·Kaggle 사본 없음.
순서: **다음 A100 VM**(반성 11회 3.3(나): v18-H1 Nemo는 VM 5 뒤 멈춤, 다음 A100은 v18-H8). A100이 안 잡히는 동안 L4는 이 일에 쓰지 않음. Colab 동시 1세션(ntl- 하나). 팀원 세션(이름 없는 [?]·pgv4-*)은 절대 건드리지 않음.
실행물: analysis_v18/H8_27b/train_h8x_run.py (md5 188aa2364785d499ceea0036dac3172f, make_h8x_run.py가 H11 2판 b50e700c…에서 만듦). 도구 analysis_v18/H8_27b/colab/ (get_gpu.sh, bootstrap.sh main, fetcher.sh, pinger.sh, vm_get_base.py, ../prep_text_ckpt.py), 절차 analysis_v18/H8_27b/colab/README.md
GPU: **모든 VM A100만**(`GPUS="A100 A100"`). L4·T4 안 씀(design 4.1: 앞 32층 bf16 가중치 25.05GiB, P4도 26.0GiB > L4 한도 19.8GiB, R21 예외). 둘 다 거절이면 10~15분 뒤 다시(R7·R15), 세 번 연속 거절이면 요청자에게.
STOP_H: 3.7 (VM마다). VM 이어 하기(`== H8 VM STOP ==`이면 README 5대로 새 A100 VM에서 같은 명령).
GPU 합: **16시간 안**(S1 승인 msg_58b21b4b9578, 코드 한도 main_budget_h 14.0). 추정 12.8~13.9h, VM 4개(design 4.2). VM마다 GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 요청자에게. 합 16시간에 닿을 VM은 잡기 전에 요청자에게 먼저.
세션 이름: ntl-v18h8
명령 (저장소 루트, R=$PWD, S=$R/out/v18/H8/work):
  1) mkdir -p $S out/v18/H8/vmlogs; GPUS="A100 A100" bash analysis_v18/H8_27b/colab/get_gpu.sh 2>&1 | tee -a out/v18/H8/vmlogs/get_gpu_main_vm<n>.log ; VM_START=$(date +%s)
  2) REPO=$R MODE=main S=$S nohup bash analysis_v18/H8_27b/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &
     S=$S nohup bash analysis_v18/H8_27b/colab/pinger.sh > /dev/null 2>&1 &
  3) REPO=$R S=$S VM_START=$VM_START bash analysis_v18/H8_27b/colab/bootstrap.sh main      (STOP_H 기본 3.7, NTL_CFG 없음)
하는 일: VM 설치(transformers ≥ 5.24, flash-linear-attention, causal-conv1d) → 공식 조각 10개(31.8GB, 1~9번 + norm이 든 16번) 받기·sha256 → 앞 32층 텍스트 몸통 뽑기(원본 조각은 VM에서 지움) → bf16 LoRA(q·k·v·o + in_proj_qkv·in_proj_z·out_proj 104개, 학습 파라미터 20,611,090) → 첫 VM 탐침 → 풀 전체 230,950행 Stage 1 1 epoch(lr 1e-4, warmup 10%) → Stage 2 fold 0~4 시드 42 → fold 0 fp16 추론 점검. 30분 체크포인트.
산출물: out/v18/H8/ (run_main/ 체크포인트·Stage 1·fold 0~4 가중치·조각·곡선·probe.json, oof.npz, h8x_gpu_main.json, h8_fp16_check.npz), 로그 out/v18/H8/main.log, vmlogs/chain.log·base.log, fetch.log
완료 판정: chain.log "== CHAIN DONE: {'main': 'DONE'} ==" (main.log "== H8 MAIN GPU DONE ==")
이어 할 멈춤: "== H8 VM STOP ==" (README 5)
요청자에게 알릴 줄(멈추지 않음): vm_setup "H8x 빠른 길 fla …"(없으면 알림), main.log "H8x 선형 어텐션 빠른 길: {…}", "[probe] 고른 설정"(s/스텝·최대 GiB), 12.5%마다 "[stage1-val] …", 50% 점 "H8x R1′ 50% 출구 … -> 계속", 62.5% 점 "H8 곡선 점검 점 5/8 … -> 계속".
실패·멈춤: "== H8 CURVE STOP ==" (R1′ 점 4 BA < 점 1 + 0.04, R23 점 5 BA < 0.5307, 또는 발산), "== H8 BUDGET STOP ==" (탐침 예상 x 1.10 > 14.0h — 빠른 길이 안 깔린 경우 등), "== H8 FAIL ==", "T0 실패", "CUDA out of memory", Traceback → 이어 하지 말고 세션 종료(체크포인트 보존), 요청자에게 로그 끝 30줄.
