요청자: 재는 일 v15-R9b (dispatch:ctx_feb888ad0288)
종류: colab
제목: v15 R9b 다시 요청 — SEEDS(REF 없음): H3m Stage 2 seed 2042 → 3042 → 4042(각 fold 0~4), A100 > L4 > T4, GPU 합 6시간 안(VM 1 0.1461시간 포함 → 남은 5.8539시간)
승인: S1 msg_466e3c0e4df4 — VM 1 REF는 배치 순서 해시만 다름(손실 차이 −0.005/−0.003, grad 3.46%) → 결과 뒤 예외로 "가까움" 처리, SEEDS로 이어 감(design.md 9장, 커밋 bf84886). 사용자 결정 12-06: A100 우선, 안 되면 L4, 둘 다 거절이면 T4. pgv4-*는 건드리지 않음.
외부 가중치: Qwen/Qwen3-8B-Base(공식 원본, revision 49e3418f, VM에서 받고 sha256 확인) + 우리 H3m Stage 1(md5 9087ff0e…). 남이 학습한 가중치 없음.
명령: (저장소 루트 R, S=$R/out/v15/R9b/work; 절차는 analysis_v15/R9b_h3m_seed3/colab/README.md, 단 3번 CHAIN만 SEEDS)
  1. `S=$S GPUS="A100 A100 L4 L4 T4 T4" bash analysis_v15/R9b_h3m_seed3/colab/get_gpu.sh` → VM_START, GPU 종류를 queue.md에.
  2. fetcher·pinger (README 2번).
  3. `REPO=$R S=$S VM_START=<값> STOP_H=3.7 R9B_FOLD_MIN=<A100·L4: 22, T4: 50> bash analysis_v15/R9b_h3m_seed3/colab/bootstrap.sh SEEDS`
     (재현 점검 없이 seed 2042부터. SEEDS.log에 "R9b REF: 이 실행에서는 하지 않음" 줄이 나와야 함.)
  4. 지켜볼 줄: SEEDS.log "R9b 정밀도: …", "T3b … (기대 9087ff0e…)", fold마다 "stage2-fold<k>-s<seed>: fold <k> 단독 BA …", 시드마다 "R9b seed <seed> 합친 OOF BA …", 끝 "== R9b TRAIN DONE ==".
     실패("== R9b FAIL ==", "== R9b BASE FAIL ==", "CUDA out of memory")면 이어 하지 말고 세션 종료 후 알려 주세요.
  5. 이어 하기("== R9b STOP ==" 또는 VM 조기 소멸): GPU 합 T(VM 1 0.1461 + 이후 VM들)에서 6.0 − T < 0.35 + fold 하나(A100·L4 0.37, T4 0.65시간)이면 새 VM을 잡지 말고 알려 주세요.
     잡을 때는 `STOP_H=<min(3.7, 6.0 − T − 0.1)> R9B_FOLD_MIN=<위와 같음> bootstrap.sh SEEDS` (받아 둔 fold 가중치·조각을 되돌려 놓으므로 끝난 fold는 다시 학습하지 않음).
  6. 끝: chain.log "== CHAIN DONE: {'BASE': 'DONE', 'SEEDS': 'DONE'} ==", fetch.log에 fold 가중치 15개, out/v15/R9b/ntl_lora_v15r9b_s{2042,3042,4042}_oof.npz 확인, 세션 종료, VM별 GPU 종류·시간 보고.
예상(L4 실측 1.613초/스텝 → fold 약 17.5분 + 예측): 15 fold 약 4.6시간 → VM 2개(VM 2 STOP_H 3.7로 약 11 fold, VM 3 약 4 fold), 합 약 5.3시간(VM 1 포함). A100이면 VM 1개로 끝날 것(추정).
산출물·로그·완료 판정: 첫 요청서(analysis_v15/R9b_h3m_seed3/req/s4_request.md)와 같음. VM 1 로그는 out/v15/R9b/SEEDS_vm1_ref.log, vmlogs_vm1/로 옮겨 둠(새 VM이 SEEDS.log·vmlogs를 덮어써도 됨).
