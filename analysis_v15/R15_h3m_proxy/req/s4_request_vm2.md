요청자: 재는 일 v15-R15 (dispatch:ctx_6bc7b39be99f)
종류: colab
제목: v15 R15 VM 2 실행 요청 (**L4/A100만, T4 제외**; S1 승인 msg_312390c826b3: 줄 B H6c VM이 ~06:26에 끝나면 H6c 이어 하기보다 R15 VM 2를 먼저, 또는 먼저 L4/A100을 내주는 줄): H3m 어댑터 10개 nf4-bf16 추론(검증 행 + 대리 행), 세션 ntl-v15r15, **처음부터(RESTORE 없이)**, **STOP_H=2.45** (T1 = 0.4475h, 3.0 − T1 − 0.1 = 2.4525 내림)
승인: S1 msg_312390c826b3 (둘째 VM, L4/A100만, 처음부터, STOP_H ≈ 2.45). VM 1(T4)은 bf16 하드웨어가 없어 0.93초/행 → 대리 끔(설계대로)이라 VM 2가 대리 판정 입력의 유일한 길. pgv4-* 세션은 건드리지 않습니다.
외부 가중치: VM 1과 같음 — Qwen/Qwen3-8B-Base 공식 원본(revision 49e3418f, sha256) + 우리 H3m 어댑터 10개. 남이 학습한 가중치 없음.
실행물: analysis_v15/R15_h3m_proxy/r15_infer.py (md5 830604c2…, 커밋 05d30c6: 표본 상한 = min(2.80, STOP_H − 0.1) 한 줄만 바뀜). 도구·절차: analysis_v15/R15_h3m_proxy/colab/README.md
명령: (R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm, S=$R/out/v15/R15/work)
  0. 확인: out/v15/R15/ 바로 아래에 r15_s*_f*.npz·r15_plan.json이 **없어야** 함(요청자가 VM 1 산출을 out/v15/R15/vm1_t4/로 옮겨 둠 — 05:14 완료). 있으면 시작하지 말고 알려 주세요.
     VM 1의 fetcher·pinger는 멈춰 있어야 함(STOP_FETCH·STOP_PING). 새로 띄우기 전에 `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`.
  1. `S=$S GPUS="A100 A100 L4 L4" bash analysis_v15/R15_h3m_proxy/colab/get_gpu.sh` (**T4 빼기**). 둘 다 안 되면 VM을 잡지 말고 줄 대기로 두었다가 다시(L4/A100이 날 때까지). VM_START와 GPU 종류를 queue.md에.
  2. fetcher·pinger 새로 기동(VM 1과 같은 명령).
  3. `REPO=$R S=$S VM_START=<1의 값> STOP_H=2.45 bash analysis_v15/R15_h3m_proxy/colab/bootstrap.sh` (**RESTORE 없이**). 정상 출력은 VM 1과 같고 r15_infer.py 줄 md5가 830604c2….
  4~6. VM 1 요청서(req/s4_request.md)와 같음. 첫 fold 모델 뒤 R15.log "대리 표본 정하기: … (상한 <STOP_H − 0.1>시간) -> B|B1|H41|대리 끔".
     "== R15 FAIL ==", "== R15 BASE FAIL ==", "CUDA out of memory"면 이어 하지 말고 종료·알림. "== R15 STOP =="이어도 VM 3은 잡지 말고 알려 주세요(남은 시간 < 0.5h).
예상: L4 약 0.08~0.1초/행(추정) → 10모델 × (540 + 6,295)행 약 1.5~1.9h + 준비 0.15h → 표본 B 또는 B1. A100이면 더 빠름.
산출물·로그·완료 판정: VM 1과 같음 (out/v15/R15/, chain.log "== CHAIN DONE:" + R15.log "== R15 INFER DONE ==").
