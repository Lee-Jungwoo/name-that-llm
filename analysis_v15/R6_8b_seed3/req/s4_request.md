요청자: 재는 일 v15-R6 (dispatch:ctx_d5861f16115e)
종류: colab
제목: v15 R6 실행 요청: Qwen3-8B-Base LoRA Stage 2 seed 2042, fold 0~4 (R3와 seed만 다름; v12-H6 Stage 1에서, colab T4, 약 2.9~3.1시간, VM 1개; 앞에 seed 42 재현 점검 8분)
승인: S1 GPU 승인(Colab T4 **합계 4시간 안**, STOP_H ≤ 3.7). Colab GPU 세션은 하나만 씁니다. pgv4-*와 모르는 세션은 건드리지 않습니다. 자리가 없으면 기다립니다(Kaggle로 옮기지 않음).
외부 가중치: Qwen/Qwen3-8B-Base(공식 원본) + 우리 Stage 1 out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1.pt
  (베이스는 revision 49e3418f를 VM에서 받고 sha256 확인. 남이 학습한 가중치 없음.)
실행물: 실행 사본 $S/run/v15r6_REF42.ipynb, v15r6_S2042.ipynb (bootstrap.sh가 name_that_llm_v12_H6.ipynb에서 만듦). 도구: analysis_v15/R6_8b_seed3/colab/ (v15-R3 도구 복사, 절차는 같은 폴더 README.md. R3 때와 순서가 같고 이름만 R3 → R6, 1042 → 2042)
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서, S=$R/out/v15/R6/work)
  0. `~/.local/bin/colab sessions`로 자리 확인. 다른 세션(pgv4-* 등)이 GPU를 쓰면 건드리지 말고 기다림.
  1. `GPUS="T4 T4 T4" bash analysis_v15/R6_8b_seed3/colab/get_gpu.sh` (세션 ntl-v15r6, T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. 백그라운드로 받기와 유휴 방지:
     `mkdir -p $S; REPO=$R S=$S nohup bash analysis_v15/R6_8b_seed3/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
     `S=$S nohup bash analysis_v15/R6_8b_seed3/colab/pinger.sh > /dev/null 2>&1 &`
     (fetcher는 out/v15/R6/ 아래에만 씀. 다른 실험의 fetcher.sh는 쓰지 마세요.)
  3. `REPO=$R S=$S VM_START=<1의 값> bash analysis_v15/R6_8b_seed3/colab/bootstrap.sh REF42,S2042`  (약 3분)
     올리는 것(모두 읽기만): 대회 파일, out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1.pt (33MB, md5 07c0e300…), out/v12/H6/stage1/probe.json (md5 5139f6ab…) -> /content/data/r6/,
     실행 사본 2개, vm_daemon.py, vm_chain.py. 베이스 16GB는 VM이 Hugging Face에서 받습니다(실행 사본 첫 셀, 약 5~10분).
     정상 출력: 실행 사본 md5 "b004ed2e… v15r6_REF42.ipynb", "ba0a27a6… v15r6_S2042.ipynb", "ok ntl_lora_v12h6_8b_stage1.pt 07c0e300…", "ok probe.json 5139f6ab…", "daemon started", "started chain REF42,S2042 VM_START …".
     (R3 때 쓴 환경 우회 `PYTHONSAFEPATH=1`이 또 필요하면 그대로 쓰셔도 됩니다. 코드는 고치지 말아 주세요.)
  4. VM 안 순서(자동, vm_chain.py): REF42 → S2042 (로그 /content/out/<군>.log → 서버 out/v15/R6/<군>.log, 판단 out/v15/R6/vmlogs/chain.log).
     REF42: "T0 베이스 … sha256, config·tokenizer md5 같음" → "T3 Stage 1 가중치 … md5 07c0e300…" → fold 0 seed 42 108스텝 →
            "R6 REF42 비교 | 배치 순서 해시 57470f0cb9dc …" → "== R6 REF42 OK ==" 또는 "== R6 REF42 NEAR ==" (둘 다 통과).
     S2042: "== R6 START == v15r6_s2042 | stage2 seed 2042 …" → fold 0~4 (fold마다 540스텝 약 29분 + "fold <k>: LoRA BA …") → "== R6 TRAIN DONE v15r6_s2042 ==".
     **"== R6 REF42 FAIL ==", "== R6 FAIL ==", "CUDA out of memory"가 나오면 이어 하지 말고 세션을 종료하고 알려 주세요.**
     NTL_STOP_AT = VM_START + 3.7시간. 그 안에 fold 하나(33분)가 못 끝나면 "== R6 STOP ==" / "== CHAIN STOP"으로 멈춥니다(이어 하기 대상).
  5. 이어 하기(VM이 일찍 사라졌거나 STOP일 때만): **GPU 승인은 합계 4시간입니다.** 첫 VM에서 쓴 시간 + 남은 fold 수 × 33분 + 준비 20분이 4시간 안일 때만 이어 합니다. 넘으면 새 VM을 잡지 말고 알려 주세요.
     이어 할 때: out/v15/R6/fetch.log에 끝난 fold의 "fetched R6__ntl_lora_v15r6_s2042_fold<k>.pt…"를 확인,
     `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료, `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`, 새 VM에서 1~2 뒤
     `REPO=$R S=$S VM_START=<새 값> bash analysis_v15/R6_8b_seed3/colab/bootstrap.sh S2042` (REF42는 다시 하지 않음. 끝난 fold는 추론만 다시 함).
  6. 끝: chain.log "== CHAIN DONE: {'REF42': 'DONE', 'S2042': 'DONE'} ==" 확인, fetch.log에 fold 가중치 5개와
     out/v15/R6/ntl_lora_v15r6_s2042_oof.npz, ntl_lora_v15r6_s2042_oof_fold<0~4>.npz가 받아졌는지 확인(VM 파일과 md5 대조), STOP_FETCH·STOP_PING, 세션 종료. VM별 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.
예상: GPU 시간 약 2.9~3.1시간(R3 실측 2.90시간, VM 1개), VRAM 약 11.0GiB(R3 Colab T4 실측 최대 11,047MiB), VM RAM 약 3.2GB
산출물: out/v15/R6/ (ntl_lora_v15r6_s2042_oof.npz, ntl_lora_v15r6_s2042_oof_fold<0~4>.npz, ntl_lora_v15r6_s2042_fold<0~4>.pt 각 약 33MB,
        REF42.log, S2042.log, v15r6_<군>_executed.ipynb, vmlogs/, fetch.log)
로그: out/v15/R6/S2042.log, out/v15/R6/REF42.log, out/v15/R6/vmlogs/chain.log (VM 쪽 /content/out/<군>.log, /content/out/chain.log)
완료 판정: chain.log "== CHAIN DONE: …" + S2042.log "== R6 TRAIN DONE v15r6_s2042 ==" / 실패 판정: "== R6 FAIL ==", "== R6 REF42 FAIL ==" (STOP·CHAIN STOP은 이어 하기)
