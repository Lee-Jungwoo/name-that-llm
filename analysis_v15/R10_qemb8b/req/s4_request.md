요청자: 실험 v15-R10 (dispatch:ctx_1b6cecf75e58)
종류: colab
제목: v15 R10 실행 요청 (**R8 뒤 순차**): 주 분기 백본 Qwen3-Embedding-8B, 예산 A Stage 1(44,984행 5,623스텝) → Stage 2 fold 0 (colab T4, 세션 ntl-v15r10, VM 2개 이어 하기, GPU 합 약 6.6시간)
승인: S1 GPU 승인 Colab T4 합 6.5시간(msg_b612fa5780b8), VM마다 STOP_H ≤ 3.7, 30분마다 체크포인트를 서버로. **GPU 합 7.0시간을 넘기지 않습니다**(넘을 것 같으면 새 VM을 잡지 말고 요청자에게). Colab GPU 세션은 하나만 씁니다. pgv4-* 세션은 건드리지 않습니다. 자리가 없으면 기다립니다(Kaggle로 옮기지 않음).
외부 가중치: 베이스 사전학습 모델 Qwen/Qwen3-Embedding-8B(Qwen 공식 원본 범용 임베딩 모델, 사용자 12-05 허용, revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af, VM에서 받고 safetensors 4개 sha256 확인). 남이 학습한 가중치·어댑터 없음. LoRA·헤드는 우리 데이터로 처음부터 학습.
실행물: 실행 사본 $S/run/v15r10_S1.ipynb, v15r10_S2.ipynb (bootstrap.sh가 name_that_llm_v12_H6.ipynb에서 만듦). 도구: analysis_v15/R10_qemb8b/colab/ (v15-R3 도구 복사, 절차는 같은 폴더 README.md)
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서, S=$R/out/v15/R10/work)
  0. `~/.local/bin/colab sessions`로 자리 확인. R8(ntl-v15r8)이 끝난 뒤 시작. 다른 세션(pgv4-* 등)이 GPU를 쓰면 건드리지 말고 기다림.
  1. `GPUS="T4 T4 T4" bash analysis_v15/R10_qemb8b/colab/get_gpu.sh` (세션 ntl-v15r10, T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. 백그라운드로 받기와 유휴 방지:
     `REPO=$R S=$S nohup bash analysis_v15/R10_qemb8b/colab/fetcher.sh > $S/fetcher.out 2>&1 &`   (먼저 `mkdir -p $S`)
     `S=$S nohup bash analysis_v15/R10_qemb8b/colab/pinger.sh > /dev/null 2>&1 &`
     (fetcher는 out/v15/R10/ 아래에만 씀. 다른 실험의 fetcher.sh는 쓰지 마세요.)
  3. VM 1: `REPO=$R S=$S VM_START=<1의 값> bash analysis_v15/R10_qemb8b/colab/bootstrap.sh S1,S2`  (약 3~4분, STOP_H 기본 3.7)
     올리는 것(모두 읽기만): 대회 파일, data/open-pool/ntl_open_pool.parquet (110MB, md5 10d1c13b…) -> /content/data/open-pool/, out/v12/H6/stage1/probe.json (md5 5139f6ab…) -> /content/data/r10/,
     실행 사본 2개, vm_daemon.py, vm_chain.py. 베이스 15.1GB는 VM이 Hugging Face에서 받습니다(실행 사본 첫 셀, 약 5~10분).
     정상 출력: "ok probe.json 5139f6ab…", "ok ntl_open_pool.parquet 10d1c13b…", "daemon started", "started chain S1,S2 VM_START …".
  4. VM 1 안 순서(자동, vm_chain.py): S1만 돕니다(로그 /content/out/S1.log → 서버 out/v15/R10/S1.log, 판단 out/v15/R10/vmlogs/chain.log).
     "T0 베이스 … sha256, config·tokenizer md5 같음" → "T5 train … 토큰 id 해시 df92b14a…" → "T3 Stage 1 표본 44,984행 … 2641cee4…" → "T5 Stage 1 표본 … b9f8cf0d…" →
     "== R10 STAGE1 START == v15r10_qemb8b | Stage 1 5623 스텝" → "T2 백본 config: hidden_size 4096 / num_hidden_layers 36 / 남긴 층 18 / LoRA 층 72" → "T2b … 다름 0개" →
     [stage1] 112스텝마다 손실 줄, 562스텝마다 "[stage1-val] … BA …", 30분마다 "[stage1] 체크포인트 저장" →
     VM 시작 + 약 3.55시간에 "[stage1] 시간 예산 도달, <k>/5623 스텝에서 중단"(k는 약 3,400 예상) → "== R10 STAGE1 STOP == 체크포인트 <k>/5623 스텝에서 멈춤" → "== CHAIN STOP: {'S1': 'STOP'} ==".
     **VM 1에서 STAGE1 STOP은 정상입니다(이어 하기 대상). "== R10 FAIL ==", "CUDA out of memory", AssertionError(T0·T2b·T3·T5·T6)가 나오면 이어 하지 말고 세션을 종료하고 알려 주세요.**
  5. VM 2 (이어 하기): README.md 5번대로. fetch.log의 마지막 "fetched R10__ntl_lora_v15r10_qemb8b_stage1_ckpt.pt.…"와 체크포인트 스텝(= STOP 줄의 k)을 확인,
     `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료(VM 1 GPU 시간 기록), `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`, 새 VM에서 1~2 뒤
     `REPO=$R S=$S VM_START=<새 값> STOP_H=<min(3.7, 7.0 − VM 1 GPU 시간 − 0.05), VM 1이 3.7시간이면 3.25> bash analysis_v15/R10_qemb8b/colab/bootstrap.sh S1,S2`
     (bootstrap이 "체크포인트 <k> / 5623 스텝 …"을 찍고 체크포인트·검증 점 jsonl을 되돌려 놓음. 앞 VM 로그는 vmlogs/*_vm1.*로 옮김.)
     VM 2 순서: S1 "[stage1] 체크포인트에서 이어 하기: <k>/5623 스텝" → "[stage1] 완료: 5623스텝" → "stage1 fold 0 BA: …" → "== R10 STAGE1 DONE ==" →
     S2 "T6 … 57470f0cb9dc (기대 57470f0cb9dc" → "== R10 STAGE2 START ==" → "[stage2-fold0] 540/540 loss …" → "fold 0: LoRA BA …" → "== R10 STAGE2 DONE ==" → "== CHAIN DONE: {'S1': 'DONE', 'S2': 'DONE'} ==".
     VM이 일찍 사라졌을 때도 같은 절차입니다(받아 둔 마지막 체크포인트에서 이어 감). **VM 2가 CHAIN STOP으로 끝나거나 GPU 합이 7.0시간을 넘을 것 같으면 새 VM을 잡지 말고 알려 주세요.**
  6. 끝: chain.log "== CHAIN DONE: {'S1': 'DONE', 'S2': 'DONE'} ==" 확인, fetch.log에 …_stage1.pt·…_fold0.pt가 있고 out/v15/R10/ntl_lora_v15r10_qemb8b_oof_fold0.npz와 …_stage1_val.jsonl이 받아졌는지 확인,
     STOP_FETCH·STOP_PING, 세션 종료. VM별 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.
예상: GPU 시간 VM 1 약 3.7시간 + VM 2 약 3.0시간 = 약 6.6시간(추정. 근거: v12-H6 Kaggle T4 같은 구조 Stage 1 326.3분, fold 하나 29.5분, Colab T4 같은 속도), VRAM 약 12.1GiB(v12-H6 실측: 8B 앞 18층 fp16, 마이크로 배치 1 × 누적 8), VM RAM 약 10GB(추정), VM 디스크 약 16GB
산출물: out/v15/R10/ (ntl_lora_v15r10_qemb8b_stage1_ckpt.pt 약 100MB, …_stage1.pt 33MB, …_stage1_val.jsonl, …_fold0.pt 33MB, …_oof_fold0.npz, S1.log, S2.log, v15r10_<군>_executed.ipynb, vmlogs/, fetch.log)
로그: out/v15/R10/S1.log, out/v15/R10/S2.log, out/v15/R10/vmlogs/chain.log (VM 쪽 /content/out/<군>.log, /content/out/chain.log)
완료 판정: chain.log "== CHAIN DONE: {'S1': 'DONE', 'S2': 'DONE'} ==" + S2.log "== R10 STAGE2 DONE ==" / 실패 판정: "== R10 FAIL ==" (VM 1의 "== R10 STAGE1 STOP ==" / "== CHAIN STOP: {'S1': 'STOP'} =="은 이어 하기)
