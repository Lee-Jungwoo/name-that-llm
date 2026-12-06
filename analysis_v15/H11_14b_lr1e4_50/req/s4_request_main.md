**12-06 10:5x 바뀐 판(design.md 10장, S1 msg_97f99375b325): 14B 앞 27층, 곡선은 기록만·발산 멈춤, GPU 합 10시간. 09:58 요청(18층 판)을 이 판으로 바꿈. 같은 세션 이름·같은 순서(H9 다음).**
요청자: 실험 v15-H11 (dispatch:ctx_7691d3040f35, 상위 S1 ctx_e33261833b1a)
종류: colab
순서: **v15-H9 다음**(Colab 동시 1세션, 사용자 12-06). H9 VM이 끝나 자리가 비고 H9가 다음 VM을 바로 잡지 않을 때만 시작. H9를 멈추지 않음.
실행물: analysis_v15/H11_14b_lr1e4_50/train_h11_run.py (python 스크립트, md5 2f914f626364e74131de4b05ae36c894, design 10장 커밋 5a826dc). 도구 analysis_v15/H11_14b_lr1e4_50/colab/ (get_gpu.sh, bootstrap.sh main, fetcher.sh, pinger.sh), 절차 analysis_v15/H11_14b_lr1e4_50/colab/README.md
GPU: **모든 VM A100만**(`GPUS="A100 A100"`). L4·T4는 쓰지 않음(design.md 4·10.4장: 27층 bf16 가중치만 약 18GiB, S1 승인 msg_4ac5482666b8). 둘 다 거절이면 10~15분 뒤 다시 시도(S1 msg_4ac5482666b8). 세 번 연속 거절이면 요청자에게 알림. 잡을 때 출력(거절 문구 포함)을 out/v15/H11/vmlogs/get_gpu_main_vm<n>.log에 그대로.
STOP_H: 3.7 (VM마다). VM 이어 하기(`== H8 VM STOP ==`이면 README 5대로 새 A100 VM에서 같은 명령).
GPU 합: **10시간 안**(추정 A100 VM 3개 약 8시간). VM마다 GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 요청자에게. 합 10시간에 닿을 VM은 잡기 전에 요청자에게 먼저.
세션 이름: ntl-v15h11
명령 (저장소 루트, R=$PWD, S=$R/out/v15/H11/work):
  1) mkdir -p $S out/v15/H11/vmlogs; GPUS="A100 A100" bash analysis_v15/H11_14b_lr1e4_50/colab/get_gpu.sh 2>&1 | tee -a out/v15/H11/vmlogs/get_gpu_main_vm<n>.log ; VM_START=$(date +%s)
  2) REPO=$R MODE=main S=$S nohup bash analysis_v15/H11_14b_lr1e4_50/colab/fetcher.sh > $S/fetcher_main.out 2>&1 &
     S=$S nohup bash analysis_v15/H11_14b_lr1e4_50/colab/pinger.sh > /dev/null 2>&1 &
  3) REPO=$R S=$S VM_START=$VM_START bash analysis_v15/H11_14b_lr1e4_50/colab/bootstrap.sh main      (STOP_H 기본 3.7, NTL_CFG 없음)
하는 일: Qwen/Qwen3-14B-Base(공식 원본, revision 0b0bd373)를 VM에서 받고 sha256 확인 → **앞 27층** bf16(LoRA q·k·v·o 108개, 학습 파라미터 14,974,994) → 첫 VM 탐침(checkpointing 켬/끔) → 풀 전체 230,950행 Stage 1 1 epoch(lr 1e-4, warmup 10%, H8b와 같음) → Stage 2 fold 0~4 시드 42 → fold 0 fp16 추론 점검. 30분 체크포인트.
외부 가중치: Qwen/Qwen3-14B-Base 공식 원본(범용 사전학습 모델)뿐. 처음부터 우리 데이터로 LoRA 학습. 남이 학습한 가중치·어댑터 없음, H8·H8b 체크포인트도 안 씀.
산출물: out/v15/H11/ (run_main/ 체크포인트·Stage 1·fold 0~4 가중치·조각·곡선·probe.json, oof.npz, h11_gpu_main.json, h8_fp16_check.npz), 로그: out/v15/H11/main.log, out/v15/H11/vmlogs/chain.log, base.log, fetch.log
완료 판정: chain.log "== CHAIN DONE: {'main': 'DONE'} ==" (main.log "== H8 MAIN GPU DONE ==")
이어 할 멈춤: "== H8 VM STOP ==" (README 5: 받은 체크포인트 스텝 확인 → 세션 종료 → 새 A100 VM에서 1~3)
정상 알림만(멈추지 않음): 25%·50% 점 "H8 곡선 점검 점 2/8·4/8 … 기록만 하고 계속" 또는 "… -> 계속", 점마다 "H11 발산 점검 점 j/8 … -> 계속" — 25%·50% 점 줄을 요청자에게 알림.
실패·멈춤 판정: "== H8 CURVE STOP == H11 발산 …" (chain CURVE_STOP; 검증 손실 NaN·두 점 연속 오름·50% > 25%), "== H8 BUDGET STOP ==" (chain BUDGET_STOP), "== H8 FAIL ==", "CUDA out of memory", "T0 실패", Traceback → 이어 하지 말고 세션 종료, 요청자에게 로그 끝 30줄
