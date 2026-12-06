**보내지 않음(준비만).** S1이 조건(H11 50% 점·결과, 사용자 동의) 뒤에 지시하면 "---" 아래 본문을 그대로 S4(ctx_ea59e09f0ee3)에 보내고 `out/orchestration/requests.md`에 한 줄 적습니다(승인 줄에 S1 메시지 id). CPU smoke(`logs/smoke_cpu.log`) 통과 뒤에만 보냅니다.

---
요청자: 실험 v16-H6 (dispatch:ctx_30d546214e34, term_b3e0d98c-b1bd-42a7-a743-ca29221470b9; 상위 S1 ctx_e33261833b1a)
종류: colab (긴 학습, VM 이어 하기)
제목: v16-H6 — Mistral-7B-v0.3 base 앞 24층 bf16 echo 판독기(lr 1e-4·warmup 10%), Stage 1 풀 전체 1 epoch(28,869스텝) + Stage 2 fold 0~4, **A100만**, GPU 합 10시간 안
승인: S1 (<S1 메시지 id>), 설계 analysis_v16/H6_family2/design.md(커밋 76cbd1c), 코드 c27aa62, Colab 도구·smoke 통과 0c814bf.
외부 가중치: mistralai/Mistral-7B-v0.3 base 공식 원본만(Mistral AI, Apache-2.0, HF revision caa1feb0e54d415e2df31207e5f4e273e33509b1, gated 아님 → HF 토큰 필요 없음). VM에서 받고 safetensors 3개 sha256 확인(vm_get_base.py). Instruct판·남의 어댑터·GGUF·남이 학습한 가중치 없음. LoRA·머리는 처음부터.
GPU: **A100 > (L4 안 씀)**. 메모리 셈(design.md 4장): A100 40GB에서 P5(checkpointing 끔)는 약 48GiB라 넘고 P3(켬) 약 13~15GiB로 들어감. L4 24GB도 P3 메모리는 들어가지만 Stage 1만 약 22시간(H9 L4 1.587초/스텝 x 계산량 1.71배, 추정)이라 GPU 합 10시간 안에 못 끝냄. A100 거절이면 10~15분 뒤 한 번 더(R7), 그래도 없으면 L4로 내려가지 말고 기다리며 요청자에게 알려 주세요. T4 안 씀(bf16 학습). pgv4-*는 건드리지 않음.
절차: analysis_v16/H6_family2/colab/README.md 그대로 (세션 ntl-v16h6, S=$R/out/v16/H6/work).
  1. get_gpu.sh (GPUS="A100 A100")
  2. fetcher.sh(VM_START 필요)·pinger.sh
  3. `REPO=$R S=$S VM_START=<값> STOP_H=3.7 H9_GPU_USED_H=0 bash analysis_v16/H6_family2/colab/bootstrap.sh`  (STOP_H는 3.7 이하; 다음 VM은 min(3.7, 10 − T − 0.1))
  4. 지켜볼 줄과 실패 시 멈춤: README 4번. `== V16H6 BUDGET WARN ==`는 학습이 계속되니 세션은 그대로 두고 요청자에게만 알려 주세요. `V16H6 발산 점검 … 기록만 하고 계속`은 정상입니다. `== V16H6 DIVERGE STOP ==`(발산)·`== V16H6 CURVE STOP ==`(R1′ 곡선 출구)·`== V16H6 FAIL ==`·`== V16H6 BASE FAIL ==`·OOM은 이어 하지 말고 세션 종료 뒤 알려 주세요.
  5. 이어 하기: README 5번 (check_resume.py → 세션 종료 → 새 A100 VM, STOP_H=min(3.7, 10 − T − 0.1), H9_GPU_USED_H=T). 10 − T < 0.5이면 새 VM을 잡지 말고 알려 주세요.
예상(추정): 탐침이 P3을 고를 것, 약 0.63~0.74초/스텝 → Stage 1 5.1~5.9시간 + 곡선·T9 0.25 + Stage 2 0.5~0.6 + VM 준비 0.3 x 2~3(베이스 14.5GB 받기 포함) → **A100 약 6.3~7.6시간, VM 2~3개**. GPU 합 10시간 안.
smoke: CPU smoke(expq v16_h6_smoke_cpu, logs/smoke_cpu.log) 통과.
산출물·완료: README 6·7번 (`out/v16/H6/`). VM별 GPU 종류·시간을 알려 주세요.
