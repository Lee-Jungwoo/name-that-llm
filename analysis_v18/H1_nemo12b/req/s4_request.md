"---" 아래 본문을 S4(term_79aa506d-fc51-433e-988d-e8c01148f7b5)에 보내고 `out/orchestration/requests.md`에 한 줄 적습니다(smoke 통과 뒤).

---
요청자: 실험 v18-H1 (dispatch:ctx_dd7891fbe664, term_bedf165c-2e47-44fd-9c0d-add3087a3e47; 상위 S1 ctx_e33261833b1a)
종류: colab (긴 학습, VM 이어 하기)
제목: v18-H1 — Mistral-Nemo-Base-2407 12B 앞 27층 bf16 echo 판독기(lr 1e-4·warmup 10%), Stage 1 풀 전체 1 epoch(28,869스텝) + Stage 2 fold 0~4, **A100 > L4**(R15·R21: 이 카드는 L4에 들어감), GPU 합 10시간 안
승인: S1 (task_ebbec6fb7120 지시, S8 반성 7회 3.3·R20·R21·R22), 설계 analysis_v18/H1_nemo12b/design.md(결과 전 커밋 9be2471), 코드·smoke·Colab 도구 커밋 fc2d7d5 (CPU smoke 34/34 통과, expq v18_h1_smoke_cpu 55분).
**순서: Colab 줄 대기 2** — v17-H1(14B 둘째 epoch, 대기 1) 다음, v16-H4(14B 둘째 시드, 대기 3)보다 앞.
외부 가중치: mistralai/Mistral-Nemo-Base-2407 base 공식 원본만(Mistral AI·NVIDIA, Apache-2.0, HF revision a4477a2f977929a969745b69bbd62e03043551a5, gated 아님 → HF 토큰 필요 없음). VM에서 safetensors 5개(24.5GB) 받고 sha256 확인(vm_get_base.py). Instruct판·남의 어댑터·GGUF·남이 학습한 가중치 없음. LoRA·머리는 처음부터.
GPU: **A100 우선**. 거절이면 10~15분 뒤 한 번 더(R7). **R15·R21: A100 3연속 거절 또는 A100 대기 60분이면 L4 VM 하나**(`GPUS="L4"`, `STOP_H=min(2.0, 10 − T − 0.1)`), 끝나면 다시 A100. v17-H1(14B, L4 불가)이 A100을 기다리는 가뭄 동안에도 이 카드를 L4로 밀 수 있습니다(그때 이 카드가 L4 VM을 쓰고, A100이 잡히면 v17-H1 먼저). T4 안 씀(bf16). pgv4-* 건드리지 않음.
  메모리 셈(design.md 4.1): 탐침 후보 P3(8x1, checkpointing 켬, 예상 최대 약 18.6~19.2GiB)·P2(4x2, 켬, 약 16.8~17.2GiB), 상한 21.0GiB(L4 22.03GiB 호환). 탐침이 `V18H1 탐침: 21.0GiB 안 후보 없음 …`을 찍으면 이 카드는 A100 전용입니다(L4 VM이면 학습 전에 `== V18H1 L4 NO ==`로 멈춤 → 세션 닫고 A100 대기).
**R7 같은 VM 잇기 (v17-H1 VM이 A100일 때)**: v17-H1 `CHAIN DONE` + 그 받기 확인 + 그 fetcher·pinger 끔 + 그 VM STOP_AT까지 남은 ≥ 1.0h이면 세션을 놓지 말고:
  a. `colab exec -s <앞 세션> -f analysis_v18/H1_nemo12b/colab/vm_handover.py` → `HANDOVER OK`(앞 /content/out·run·dl을 *_prev로 옮김, 지우지 않음). `DISK LOW`(< 35GB)면 이어 가지 말고 알려 주세요.
  b. 넘긴 시각 `H1_START=$(date +%s)`를 queue.md에 적고, README 1번을 건너뛰고 2·3번을 `SES=<앞 세션>`, `VM_START=<앞 VM_START>`, `STOP_H=3.7`, `H9_GPU_USED_H=$(python3 -c "print(round(-($H1_START-<앞 VM_START>)/3600,3))")`로.
  c. 이 카드 GPU 시간 = H1_START ~ 세션 종료. 남은 < 1.0h이면 세션을 닫고 새 VM에서 1번부터.
절차: analysis_v18/H1_nemo12b/colab/README.md 그대로 (세션 ntl-v18h1, S=$R/out/v18/H1/work).
  1. get_gpu.sh (GPUS="A100 A100"; R15·R21이면 GPUS="L4")
  2. fetcher.sh(VM_START 필요)·pinger.sh
  3. `REPO=$R S=$S VM_START=<값> STOP_H=<A100 3.7 / L4 min(2.0, 10 − T − 0.1)> H9_GPU_USED_H=<T> bash analysis_v18/H1_nemo12b/colab/bootstrap.sh`
  4. 지켜볼 줄과 실패 시 멈춤: README 4번. `== V18H1 BUDGET WARN ==`는 학습이 계속되니 세션은 그대로 두고 요청자에게만 알려 주세요. `V18H1 발산 점검 … 기록만 하고 계속`은 정상. `== V18H1 DIVERGE STOP ==`·`== V18H1 CURVE STOP ==`·`== V18H1 FAIL ==`·`== V18H1 BASE FAIL ==`·OOM은 이어 하지 말고 세션 종료 뒤 알려 주세요. `== V18H1 L4 NO ==`는 세션 닫고 A100 대기.
  5. 이어 하기: README 5번 (check_resume.py → 세션 종료 → 새 VM, STOP_H=min(3.7, 10 − T − 0.1), H9_GPU_USED_H=T). 10 − T < 0.5이면 새 VM을 잡지 말고 알려 주세요.
예상(추정): 탐침이 P3을 고를 것, A100 약 0.73초/스텝 → Stage 1 약 5.9시간 + Stage 2·곡선·T9 약 0.9 + VM 준비 0.35 x 3(베이스 24.5GB 받기 포함) → **A100 약 7.0~8.0시간, VM 3개**. L4는 약 2.6초/스텝(VM 하나 2h ≈ 2,300스텝). GPU 합 10시간 안.
smoke: CPU smoke(expq v18_h1_smoke_cpu, analysis_v18/H1_nemo12b/logs/smoke_cpu.log) 34/34 통과(전체 크기 T2 기대 14,090,258·탐침 상한·L4 NO 경로 포함).
곡선: 곡선 점은 기록만(R17). `V18H1 곡선 점 4/8`(50%)이 나오면 요청자에게 한 줄 알려 주세요.
산출물·완료: README 6·7번 (`out/v18/H1/`). VM별 GPU 종류·시간을 알려 주세요.

---
**바꿈 12-07 19:0x (S1 msg_38d206a11495 결정 (b), 결과 전, design.md 11장)**: GPU 합 상한 **10h → 14h**. A100 가뭄(3연속 거절 또는 60분) 때는 v18-H1을 L4 VM으로 계속 이음(`STOP_H=min(2.0, 14 − T − 0.1)`), A100이 잡히면 v17-H1 먼저, v17-H1이 A100을 쓰는 동안 v18-H1은 쉼(동시 1세션). A100 VM은 `STOP_H=min(3.7, 14 − T − 0.1)`. `14 − T < 0.5`이면 새 VM 없이 알림(미결). 실행 사본은 그대로(md5 103d2880…): `== V18H1 BUDGET WARN ==`·"예산 10.0h" 표시는 코드 값이라 이제 기록만, 알림 불필요.

**덧붙임 12-07 22:2x (S1 msg_e6c4988ad09f, S8 반성 8회 R21′·R23, 결과 전 — 곡선 점 0개, design.md 12장)**: (가) L4 VM은 잡을 때 GPU 합 T ≤ 7.5h일 때만, T > 7.5h면 A100만. (나) `V18H1 곡선 점 5/8 … BA x`에서 x < 0.5307이면 30분 안에 학습을 멈추고(R5) 받기 확인 뒤 세션 종료, 요청자에게 알림('약한 판독기', 이어 하지 않음). x ≥ 0.5307이면 계속. 코드는 그대로라 이 멈춤은 로그에 표시 줄이 따로 나오지 않습니다.

**바꿈 12-08 (S1 msg_4aa3200b05f4, 결과 전, design.md 13장)**: R21′(새 L4는 T ≤ 7.5h일 때만) **해제**. GPU 합 상한 **24h**. VM마다 A100 먼저 시도(v17-H1이 있으면 그것 먼저). 거절이면 v18-H1을 L4 VM으로 잡고 `STOP_H=min(2.0, 24 − T − 0.1)`, A100이면 `min(3.7, 24 − T − 0.1)`. `24 − T < 0.5`이면 새 VM 없이 알림(미결). R23(곡선 점 5/8 BA < 0.5307이면 멈춤)은 그대로.

**멈춤 12-08 16:2x (S1 msg_0a47521b9e4e, 반성 11회 R21′ 고침, design.md 14장)**: VM 5(L4, STOP_AT 16:30)가 `== V18H1 STOP ==` → check_resume `RESUME OK …` → 받기 확인 → 세션 종료까지 하면 **v18-H1은 끝(새 VM 잡지 않음)**. 체크포인트·곡선·로그는 서버에 그대로. queue.md 줄을 '멈춤(체크포인트 남김, 다시 열 조건 R30+계열 근거)'으로.
