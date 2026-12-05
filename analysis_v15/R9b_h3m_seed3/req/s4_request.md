요청자: 재는 일 v15-R9b (dispatch:ctx_feb888ad0288)
종류: colab
제목: v15 R9b 실행 요청 (**R14 뒤 순차, 겹치지 않음**): H3m(Qwen3-8B-Base L18A) LoRA Stage 2 seed 2042·3042·4042를 한 VM에서 차례로(각 fold 0~4), 앞에 seed 42 재현 점검 108스텝. GPU A100 → L4 → T4, GPU 합 6시간 안
승인: S1 GPU 승인(사용자 지시 12-06: Colab A100 우선, 안 되면 L4, 둘 다 거절이면 T4. VM 합 6시간 안, VM마다 STOP_H 3.7). pgv4-* 세션은 건드리지 않습니다.
외부 가중치: 베이스 사전학습 모델 Qwen/Qwen3-8B-Base(공식 원본, revision 49e3418f, VM에서 받고 sha256 확인) + 우리 H3m Stage 1 어댑터(out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt, md5 9087ff0e…). 남이 학습한 가중치 없음.
실행물: 실행 사본 $S/run/train_r9b_run.py (bootstrap.sh가 analysis_v15/H3_qwen8b_l24/train_h3.py에서 make_r9b_run.py로 만듦). 도구·절차: analysis_v15/R9b_h3m_seed3/colab/README.md
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서, S=$R/out/v15/R9b/work)
  0. `~/.local/bin/colab sessions`로 자리 확인. R14(ntl-v15r14)가 끝난 뒤 시작. 다른 세션(pgv4-* 등)은 건드리지 않음.
  1. `S=$S GPUS="A100 A100 L4 L4 T4 T4" bash analysis_v15/R9b_h3m_seed3/colab/get_gpu.sh` (세션 ntl-v15r9b). 시도별 출력 원문은 $S/logs/gpu_tries.log(거절 문구 기록).
     READY 직후 `VM_START=$(date +%s)`와 잡힌 GPU 종류를 queue.md에 적어 둠.
  2. `REPO=$R S=$S nohup bash analysis_v15/R9b_h3m_seed3/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
     `S=$S nohup bash analysis_v15/R9b_h3m_seed3/colab/pinger.sh > /dev/null 2>&1 &`   (fetcher는 out/v15/R9b/ 아래에만 씀)
  3. `REPO=$R S=$S VM_START=<1의 값> bash analysis_v15/R9b_h3m_seed3/colab/bootstrap.sh REF,SEEDS`  (약 3분)
     정상 출력: "ok ntl_lora_v15h3_stage1.pt 9087ff0e…", "ok probe.json 6f79b94b…", "daemon started", "started chain REF,SEEDS VM_START …".
  4. VM 안 순서(자동, vm_chain.py): bitsandbytes 설치 → 베이스 16GB 받기·sha256 → 학습 프로세스: REF(seed 42 fold 0 108스텝, "== R9b REF OK/NEAR ==") →
     seed 2042 fold 0~4 → 3042 → 4042 → "== R9b TRAIN DONE ==". 로그 out/v15/R9b/SEEDS.log, 판단 out/v15/R9b/vmlogs/chain.log.
     **"== R9b REF FAIL ==", "== R9b FAIL ==", "== R9b BASE FAIL ==", "CUDA out of memory"가 나오면 이어 하지 말고 세션을 종료하고 알려 주세요.**
     NTL_STOP_AT = VM_START + 3.7시간. fold 하나가 그 안에 못 끝나면 fold 앞에서 "== R9b STOP =="(이어 하기 대상).
  5. 이어 하기(STOP이거나 VM이 일찍 사라졌을 때만): README 5번. 앞 VM들의 GPU 합 T에 대해 6.0 − T < 0.35 + fold 하나(SEEDS.log "R9b 시간 예상" 줄)이면 새 VM을 잡지 말고 알려 주세요.
     잡을 때는 `STOP_H=<min(3.7, 6.0 − T − 0.1)>`로 `bootstrap.sh SEEDS` (REF 다시 안 함, 끝난 fold는 다시 학습 안 함).
  6. 끝: chain.log "== CHAIN DONE: {'BASE': 'DONE', 'SEEDS': 'DONE'} ==" 확인, fetch.log에 fold 가중치 15개와 out/v15/R9b/ntl_lora_v15r9b_s{2042,3042,4042}_oof.npz가 받아졌는지 확인,
     STOP_FETCH·STOP_PING, 세션 종료. VM별 GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.
예상: GPU 시간(추정) A100 약 2.4~3.2시간(VM 1개) / L4 약 5.0~6.0시간(VM 2개) / T4는 6시간 안에 2042 + 3042 일부. VRAM 최대 약 6GiB(PC 3060 실측 5.71GiB, 상한 10.5GiB 설정), VM RAM 약 10GB(추정)
산출물: out/v15/R9b/ (ntl_lora_v15r9b_s<seed>_oof.npz 3개, ntl_lora_v15h3_oof_fold<k>_s<seed>.npz 15개, ntl_lora_v15h3_fold<k>_s<seed>.pt 15개 각 약 33MB, SEEDS.log, r9b_gpu.json, vmlogs/, fetch.log)
로그: out/v15/R9b/SEEDS.log, out/v15/R9b/vmlogs/chain.log (VM 쪽 /content/out/SEEDS.log, /content/out/chain.log)
완료 판정: chain.log "== CHAIN DONE:" + SEEDS.log "== R9b TRAIN DONE ==" / 실패 판정: "== R9b FAIL ==", "== R9b REF FAIL ==", "== R9b BASE FAIL ==" (STOP·CHAIN STOP은 이어 하기)
