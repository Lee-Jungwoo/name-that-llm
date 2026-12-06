**보내지 않음(준비만).** 오케스트레이터 msg_12b5bcbf61ac: 12-04 결정(기대 +0.007 미만은 단독으로 안 띄움)으로 v16-H3은 띄우지 않습니다. S1이 사용자 OK를 받으면 이 본문을 그대로 S4(ctx_ea59e09f0ee3)에 보내고 `out/orchestration/requests.md`에 한 줄 적습니다.

---
요청자: 실험 v16-H3 (dispatch:ctx_51f887ce6fd0, term_3bd0e0ea-c091-4956-aec1-3eda2ef49682; 상위 S1 ctx_e33261833b1a)
종류: colab (긴 학습, VM 이어 하기)
제목: v16-H3 — Qwen3-8B-Base 앞 24층 bf16 + 공개 설정 묶음(lr 1e-4·warmup 10%), Stage 1 풀 전체 1 epoch(28,869스텝) + Stage 2 fold 0~4, **A100만**, GPU 합 8시간 안
승인: S1 (사용자 OK 받은 뒤 S1 메시지 id를 여기에), 설계 analysis_v16/H3_8b_l24_pub/design.md(커밋 dd38105).
외부 가중치: Qwen/Qwen3-8B-Base 공식 원본(revision 49e3418f, VM에서 받고 safetensors 5개 sha256 확인 = v15-H9와 같음)만. H3m·H9 가중치도 쓰지 않음(처음부터). 남이 학습한 가중치·어댑터 없음.
GPU: **A100 > (L4 안 씀)**. L4는 24층 1 epoch Stage 1만 약 17시간(H9 L4 실측 1.587초/스텝 x 24/18, 추정)이라 GPU 합 8시간 안에 못 끝냅니다. A100 거절이면 10~15분 뒤 한 번 더(R7), 그래도 없으면 L4로 내려가지 말고 기다리며 요청자에게 알려 주세요. T4 안 씀(bf16 학습). pgv4-*는 건드리지 않음.
절차: analysis_v16/H3_8b_l24_pub/colab/README.md 그대로 (세션 ntl-v16h3, S=$R/out/v16/H3/work).
  1. get_gpu.sh (GPUS="A100 A100")
  2. fetcher.sh(VM_START 필요)·pinger.sh
  3. `REPO=$R S=$S VM_START=<값> STOP_H=3.7 H9_GPU_USED_H=0 bash analysis_v16/H3_8b_l24_pub/colab/bootstrap.sh`  (STOP_H는 3.7 이하; 다음 VM은 min(3.7, 8 − T − 0.1))
  4. 지켜볼 줄과 실패 시 멈춤: README 4번. `== V16H3 BUDGET WARN ==`는 학습이 계속되니 세션은 그대로 두고 요청자에게만 알려 주세요. `== V16H3 DIVERGE STOP ==`(발산)·`== V16H3 FAIL ==`·OOM은 이어 하지 말고 세션 종료 뒤 알려 주세요.
  5. 이어 하기: README 5번 (check_resume.py → 세션 종료 → 새 A100 VM, STOP_H=min(3.7, 8 − T − 0.1), H9_GPU_USED_H=T). 8 − T < 0.5이면 새 VM을 잡지 말고 알려 주세요.
예상(추정): 탐침이 P3(8x1 checkpointing 켬)을 고를 것(P5는 24층에서 약 38GiB > 상한 34GiB), 0.49~0.58초/스텝 → Stage 1 3.9~4.7시간 + 곡선 0.1 + Stage 2·T9 0.55 + VM 준비 0.3 x 2 → **A100 약 5~6시간, VM 2개**. GPU 합 8시간 안.
smoke: CPU smoke(expq v16_h3_smoke_cpu, logs/smoke_cpu.log) 통과 뒤에만 보냄.
산출물·완료: README 6·7번. VM별 GPU 종류·시간을 알려 주세요.
