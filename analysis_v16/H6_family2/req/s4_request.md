**보냄 12-07 04:4x** (새 T1 "실험 v16-H6 실행" task_bd096ccc3e0b, S1 지시 = S8 반성 5회 ②·R7·R15). "---" 아래 본문을 S4(term_79aa506d)에 보내고 `out/orchestration/requests.md`에 한 줄 적었습니다. 앞 판(준비만)은 git 이력 e58a7f4.

---
요청자: 실험 v16-H6 실행 (dispatch:ctx_c90790c053f5, term_1e46e2c3-be0b-417e-8f8e-28ac3c75eba3; 상위 S1 ctx_e33261833b1a)
종류: colab (긴 학습, VM 이어 하기)
제목: v16-H6 — Mistral-7B-v0.3 base 앞 24층 bf16 echo 판독기(lr 1e-4·warmup 10%), Stage 1 풀 전체 1 epoch(28,869스텝) + Stage 2 fold 0~4, **A100**(A100 3연속 거절 또는 60분이면 L4 2h, R15), GPU 합 10시간 안
승인: S1 (task_bd096ccc3e0b 지시, S8 반성 5회 ②·R7·R15), 설계 analysis_v16/H6_family2/design.md(커밋 76cbd1c, 운영 덧붙임 10장 712c350), 코드 c27aa62, Colab 도구·smoke 통과 0c814bf.
순서: **Colab 줄에서 v15-H11 다음**(v16-H4는 보류 그대로). H11이 먼저입니다.
외부 가중치: mistralai/Mistral-7B-v0.3 base 공식 원본만(Mistral AI, Apache-2.0, HF revision caa1feb0e54d415e2df31207e5f4e273e33509b1, gated 아님 → HF 토큰 필요 없음). VM에서 받고 safetensors 3개 sha256 확인(vm_get_base.py). Instruct판·남의 어댑터·GGUF·남이 학습한 가중치 없음. LoRA·머리는 처음부터.
GPU: **A100**(예외: 아래 R15 L4 밀기). 메모리 셈(design.md 4장): A100 40GB에서 P5(checkpointing 끔)는 약 48GiB라 넘고 P3(켬) 약 13~15GiB로 들어감. L4 24GB도 P3 메모리는 들어가지만 Stage 1만 약 22시간(H9 L4 1.587초/스텝 x 계산량 1.71배, 추정)이라 GPU 합 10시간 안에 못 끝냄. A100 거절이면 10~15분 뒤 한 번 더(R7), 그래도 없으면 L4로 내려가지 말고 15분 간격으로 A100을 다시 시도합니다(R15 예외만). T4 안 씀(bf16 학습). pgv4-*는 건드리지 않음.
**R7 같은 VM 잇기 (H11 VM이 A100일 때)**: H11 `== CHAIN DONE` + H11 받기 확인(README 7번) + H11 fetcher·pinger 끔 + 그 VM STOP_AT까지 남은 시간 ≥ 1.0h이면 세션을 놓지 말고:
  a. `colab exec -s <H11 세션> -f analysis_v16/H6_family2/colab/vm_handover.py` → `HANDOVER OK` 확인(H11의 /content/out·run·dl을 *_h11로 옮김, 지우지 않음). `DISK LOW`가 찍히면 이어 가지 말고 알려 주세요.
  b. 넘긴 시각 `H6_START=$(date +%s)`를 queue.md에 적고, 아래 1번(GPU 잡기)을 건너뛰고 2·3번을 `SES=<H11 세션>`, `VM_START=<H11 VM_START>`, `STOP_H=3.7`, `H9_GPU_USED_H=$(python3 -c "print(round(-($H6_START-<H11 VM_START>)/3600,3))")`(H11 몫을 시간 예상에서 빼는 음수)로.
  c. H6 GPU 시간 = H6_START ~ 세션 종료. 남은 시간 < 1.0h이거나 L4이면 세션을 닫고 새 A100 VM에서 1번부터.
**R15 L4 밀기 (A100 가뭄, 12-07 06:5x 고침, S7 msg_afd11c8c8902)**: A100이 **3연속 거절되거나 A100 대기가 60분**이 되면(H11이 A100을 기다리는 중이어도), L4 VM 하나로 H6을 밉니다: `GPUS="L4"`, `STOP_H=min(2.0, 10 − T − 0.1)`, 그 밖은 같은 절차(첫 VM이면 탐침이 L4에서 P3을 고름; 이어 하기면 probe.json 그대로, 배치 8 x 1 그대로). 그 VM이 `== V16H6 STOP ==`로 끝나면 README 5번대로 받기 확인(check_resume) → 세션 종료 → **다시 A100 시도(H11 먼저)**. 다시 3연속 거절이나 60분이면 같은 규칙으로 다음 L4. VM 사이 대기 동안 queue.md 상태 칸은 "running(VM N A100 대기)". 메모리 셈: design.md 10.2(L4 상한 18.73GiB, P3 약 13~15GiB, 약 2.7초/스텝, 2h에 약 2,100~2,300스텝).
절차: analysis_v16/H6_family2/colab/README.md 그대로 (세션 ntl-v16h6, S=$R/out/v16/H6/work).
  1. get_gpu.sh (GPUS="A100 A100")
  2. fetcher.sh(VM_START 필요)·pinger.sh
  3. `REPO=$R S=$S VM_START=<값> STOP_H=3.7 H9_GPU_USED_H=0 bash analysis_v16/H6_family2/colab/bootstrap.sh`  (STOP_H는 3.7 이하; 다음 VM은 min(3.7, 10 − T − 0.1))
  4. 지켜볼 줄과 실패 시 멈춤: README 4번. `== V16H6 BUDGET WARN ==`는 학습이 계속되니 세션은 그대로 두고 요청자에게만 알려 주세요. `V16H6 발산 점검 … 기록만 하고 계속`은 정상입니다. `== V16H6 DIVERGE STOP ==`(발산)·`== V16H6 CURVE STOP ==`(R1′ 곡선 출구)·`== V16H6 FAIL ==`·`== V16H6 BASE FAIL ==`·OOM은 이어 하지 말고 세션 종료 뒤 알려 주세요.
  5. 이어 하기: README 5번 (check_resume.py → 세션 종료 → 새 A100 VM, STOP_H=min(3.7, 10 − T − 0.1), H9_GPU_USED_H=T). 10 − T < 0.5이면 새 VM을 잡지 말고 알려 주세요. (L4 VM이면 STOP_H=min(2.0, 10 − T − 0.1).)
예상(추정): 탐침이 P3을 고를 것, 약 0.63~0.74초/스텝 → Stage 1 5.1~5.9시간 + 곡선·T9 0.25 + Stage 2 0.5~0.6 + VM 준비 0.3 x 2~3(베이스 14.5GB 받기 포함) → **A100 약 6.3~7.6시간, VM 2~3개**. GPU 합 10시간 안.
smoke: CPU smoke(expq v16_h6_smoke_cpu, logs/smoke_cpu.log) 통과.
곡선: 곡선 점은 기록만(R17). `V16H6 곡선 점 4/8`(50%)이 나오면 요청자에게 한 줄 알려 주세요.
산출물·완료: README 6·7번 (`out/v16/H6/`). VM별 GPU 종류·시간을 알려 주세요.
