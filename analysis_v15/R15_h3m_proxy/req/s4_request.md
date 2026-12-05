요청자: 재는 일 v15-R15 (dispatch:ctx_6bc7b39be99f)
종류: colab
제목: v15 R15 실행 요청 (**줄 B, R9b 뒤 순차, 겹치지 않음**; 줄 A가 먼저 비고 그 줄 대기가 없으면 줄 A도 됨): H3m(Qwen3-8B-Base L18A) 어댑터 10개로 검증 행 + 대리 6,295행 nf4-bf16 추론 (학습 없음). GPU **A100 → L4 → T4**, 세션 ntl-v15r15, VM 1개, **GPU 3시간 안**(STOP_H 2.9)
승인: S1 스펙(spec_T1_v15_R15.md: Colab A100 > L4 > T4, VM 1개, 3시간 안). pgv4-* 세션은 건드리지 않습니다.
외부 가중치: 베이스 사전학습 모델 Qwen/Qwen3-8B-Base(공식 원본, revision 49e3418f, VM에서 받고 sha256 확인) + 우리 H3m 어댑터 10개(out/v15/H3/run_main/ntl_lora_v15h3_fold{k}_s42.pt, out/v15/H3/s1042/ntl_lora_v15h3_fold{k}_s1042.pt, md5는 out/v15/R15/inputs/adapters_md5.json). 남이 학습한 가중치 없음.
실행물: analysis_v15/R15_h3m_proxy/r15_infer.py (VM에서 analysis_v15/H3_qwen8b_l24/train_h3.py 원문 정의를 exec). 도구·절차: analysis_v15/R15_h3m_proxy/colab/README.md
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서, S=$R/out/v15/R15/work)
  0. `~/.local/bin/colab sessions`로 자리 확인. 다른 세션(pgv4-* 등)은 건드리지 않음.
  1. `S=$S GPUS="A100 A100 L4 L4 T4 T4" bash analysis_v15/R15_h3m_proxy/colab/get_gpu.sh` (세션 ntl-v15r15). 시도별 출력 원문은 $S/logs/gpu_tries.log.
     READY 직후 `VM_START=$(date +%s)`와 잡힌 GPU 종류를 queue.md에 적어 둠.
  2. `REPO=$R S=$S nohup bash analysis_v15/R15_h3m_proxy/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
     `S=$S nohup bash analysis_v15/R15_h3m_proxy/colab/pinger.sh > /dev/null 2>&1 &`   (fetcher는 out/v15/R15/ 아래에만 씀)
  3. `REPO=$R S=$S VM_START=<1의 값> bash analysis_v15/R15_h3m_proxy/colab/bootstrap.sh`  (약 5분)
     정상 출력: "ok train_h3.py a5b905e5…", "ok r15_inputs.parquet dee22491…", "ok r15_pc_ref.npz aad2fea0…", 어댑터 10개 "ok ntl_lora_v15h3_fold<k>_s<seed>.pt …", "daemon started", "started chain VM_START …".
  4. VM 안 순서(자동, vm_chain.py): bitsandbytes 0.50.2 설치 → 베이스 16GB 받기·sha256 → 추론(r15_infer.py): fold 모델마다 검증 행 → 대리 행, 첫 모델 뒤 대리 표본 크기를 자동으로 정함(B/B1/H41/끔) → "== R15 INFER DONE ==".
     로그 out/v15/R15/R15.log, 판단 out/v15/R15/vmlogs/chain.log.
     **"== R15 FAIL ==", "== R15 BASE FAIL ==", "CUDA out of memory"가 나오면 이어 하지 말고 세션을 종료하고 알려 주세요.** "R15 RECHECK LOW"는 실패가 아님(끝까지 감).
     STOP_AT = VM_START + 2.9시간. fold 모델 하나가 그 안에 못 끝나면 "== R15 STOP ==".
  5. 이어 하기(STOP이거나 VM이 일찍 사라졌을 때만): README 5번. 앞 VM GPU 시간 T에 대해 3.0 − T < 0.5이면 새 VM을 잡지 말고 알려 주세요.
  6. 끝: chain.log "== CHAIN DONE: {'BASE': 'DONE', 'INFER': 'DONE'} ==" 확인, out/v15/R15/에 r15_s{42,1042}_f{0..4}.npz 10개·r15_plan.json·r15_run.json·R15.log 확인,
     STOP_FETCH·STOP_PING, 세션 종료. GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.
예상: GPU 시간(추정) A100 약 0.8~1.2시간 / L4 약 1.4~2.2시간 / T4는 2.9시간에서 자동으로 표본을 줄임. VRAM 약 6GiB(PC 3060 추론 배치 16), VM RAM 약 10GB, 디스크 약 17GB(추정)
산출물: out/v15/R15/ (r15_s<seed>_f<k>.npz 10개 각 약 0.5MB, r15_plan.json, r15_run.json, R15.log, vmlogs/, fetch.log)
로그: out/v15/R15/R15.log, out/v15/R15/vmlogs/chain.log (VM 쪽 /content/out/R15.log, /content/out/chain.log)
완료 판정: chain.log "== CHAIN DONE:" + R15.log "== R15 INFER DONE ==" / 실패 판정: "== R15 FAIL ==", "== R15 BASE FAIL ==" (STOP·CHAIN STOP은 이어 하기)
