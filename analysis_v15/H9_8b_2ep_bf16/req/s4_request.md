요청자: 재는 일 v15-R9b → **v15-H9** (dispatch:ctx_feb888ad0288, term_6bcb2a1c-99b2-4779-a829-90ca623af5fe)
종류: colab (긴 학습, VM 이어 하기)
제목: v15-H9 — Qwen3-8B-Base 앞 18층 bf16, Stage 1 풀 전체 2 epoch(57,738스텝) + Stage 2 fold 0~4, A100 > L4, GPU 합 20시간 안
승인: S1 msg_9d16fa4e4392(사용자 결정 U3: A100 bf16 학습, 예산 A P0 없음), 결과 전 규칙 수정 msg_af1aa8526980, 요청서 지금 보내기 msg_8b31f2489dd5. 설계 analysis_v15/H9_8b_2ep_bf16/design.md(커밋 10bb283, 7f76d95).
외부 가중치: Qwen/Qwen3-8B-Base 공식 원본(revision 49e3418f, VM에서 받고 sha256 확인)만. H3m Stage 1도 쓰지 않음(처음부터). 남이 학습한 가중치 없음.
GPU: A100 > L4 (T4는 쓰지 않음: bf16 학습). pgv4-*는 건드리지 않음.
절차: analysis_v15/H9_8b_2ep_bf16/colab/README.md 그대로 (세션 ntl-v15h9, S=$R/out/v15/H9/work).
  1. get_gpu.sh (GPUS="A100 A100 L4 L4")
  2. fetcher.sh(VM_START 필요)·pinger.sh
  3. `REPO=$R S=$S VM_START=<값> STOP_H=3.7 H9_GPU_USED_H=0 bash analysis_v15/H9_8b_2ep_bf16/colab/bootstrap.sh`
  4. 지켜볼 줄과 실패 시 멈춤: README 4번. `== H9 BUDGET WARN ==`, `== H9 DECISION R1 ==`, `== H9 DECISION R2 ==`는 학습이 계속되니 세션은 그대로 두고 요청자에게만 알려 주세요.
  5. 이어 하기: README 5번 (check_resume.py로 받은 체크포인트 확인 → 세션 종료 → 새 VM, STOP_H=min(3.7, 20 − T − 0.1), H9_GPU_USED_H=T). 20 − T < 0.5이면 새 VM을 잡지 말고 알려 주세요.
예상(추정): A100 Stage 1 0.30~0.45초/스텝 → 전체 약 6~9시간, VM 2~3개. L4면 Stage 1만 18~22시간이라 첫 VM의 "H9 시간 예상" 줄에서 20시간을 넘으면 BUDGET WARN이 나옵니다(그때 S1 결정, 기본값은 epoch 1로 Stage 2).
smoke: CPU smoke v15_h9_smoke_cpu2가 아직 도는 중(A·B 통과). 실패하면 요청자가 바로 VM 멈춤을 요청합니다(S1 msg_8b31f2489dd5).
산출물·완료: README 6·7번. VM별 GPU 종류·시간을 알려 주세요.
**VM 4부터 (S1 msg_c71a476c77d7, S8 반성 3회 R7):** A100 두 번 → 거절이면 10~15분 뒤 한 번 더 → 그다음 L4. **A100이면 H9가 끝난 뒤(`== H9 TRAIN DONE ==` + README 7번 받기 확인) 세션을 놓지 말고 같은 VM에서 H11(ctx_7691d3040f35)을 바로 시작**, H9의 GPU 시간은 VM_START ~ H9 끝(받기 확인) 시각까지로 셈. L4면 H9만 L4로 하고 H11은 L4에 올리지 않음.
