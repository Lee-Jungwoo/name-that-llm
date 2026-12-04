요청자: v14 실험 H48 (dispatch:ctx_c2497692f867)
종류: colab
제목: v14 H48 P0 실행 요청: LoRA v9 Stage 1b(v9 풀 전체 230,950행, 28,869스텝, 체크포인트 이어 하기) + Stage 2 fold 0 × 4군 (colab T4, 합계 약 14~16시간, VM 2~3개를 차례로)
승인: S1 GPU 승인(Colab T4 약 16시간, S2 msg_6f44605fe7ef 전달). CPU smoke(작은 Qwen3, 32점검) 통과 기준 — 확인 재실행 q20261203-211119-8f84 진행 중, 실패하면 바로 알려 드림. Colab GPU 세션은 하나만 씁니다(동시 세션 없음). pgv4-* 세션은 건드리지 않습니다.
실행물: 실행 사본 $S/run/v14h48_p0_<군>.ipynb 4개 (bootstrap.sh가 원본 name_that_llm_v14_H48.ipynb에서 만듦). 도구: analysis_v14/H48_recipe/colab/ (v14-H12 LoRA 도구 복사, 절차는 같은 폴더 README.md)
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서, S=$R/out/v14/H48/work)
  0. `~/.local/bin/colab sessions`로 자리 확인. 다른 세션(pgv4-* 등)이 GPU를 쓰면 건드리지 말고 기다림.
  1. `GPUS="T4 T4 T4" bash analysis_v14/H48_recipe/colab/get_gpu.sh` (세션 ntl-v14h48, T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. 백그라운드로 받기와 유휴 방지 (VM마다 새로, 앞 VM의 것은 끝난 뒤):
     `REPO=$R S=$S STAGE=p0 nohup bash analysis_v14/H48_recipe/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
     `S=$S nohup bash analysis_v14/H48_recipe/colab/pinger.sh > /dev/null 2>&1 &`
     (fetcher는 out/v14/H48/p0/ 아래에만 씀. out/v9/·data/에는 아무것도 쓰지 않음. 다른 실험의 fetcher.sh는 쓰지 마세요.)
  3. `REPO=$R S=$S VM_START=<1의 값> STAGE=p0 bash analysis_v14/H48_recipe/colab/bootstrap.sh H48_42,H48_43,C0_42,C0_43`  (약 10분)
     올리는 것(모두 읽기만): 대회 파일, analysis_v4/oof_v4.npz, v9 Stage 1 가중치 out/v9/ntl_lora_v9_stage1.pt (md5 8dc7e647…) -> /content/data/lora_v9/,
     v9 풀 data/open-pool/ntl_open_pool.parquet (115MB, md5 10d1c13b…) -> /content/data/open-pool/, 실행 사본 4개, vm_daemon.py, vm_chain.py.
     Qwen3-4B-Base는 VM에서 HF로 받습니다(v9·H12와 같음).
     VM 2부터는 out/v14/H48/p0/의 Stage 1b 체크포인트(또는 Stage 1b 가중치)·fold 0 가중치·csv를 자동으로 되돌려 놓습니다("체크포인트 N / 28869 스텝" 줄 출력).
     정상 출력: "ok ntl_lora_v9_stage1.pt 8dc7e647…", "ok ntl_open_pool.parquet 10d1c13b…", "daemon started", "started chain H48_42,H48_43,C0_42,C0_43 VM_START …".
  4. VM 안 순서(자동, vm_chain.py): H48_42 → H48_43 → C0_42 → C0_43 (로그 /content/out/<군>.log → 서버 out/v14/H48/p0/<군>.log).
     H48_42: T1 fold 줄 -> 풀 md5·"Stage 1 데이터 (full): 230,950행"·가중치 "최소 0.545 / 최대 3.623" -> T3 "[stage1b] 행 230,950개 | 스텝 28869 | warmup 1443 | lr 0.0001"
       -> 섞기 해시 "seed 42 X / 실행 seed 43 Y" -> 전이 곡선 0% (fold 0 BA 기대 0.5611 ± 0.003, 약 4분) -> Stage 1b (약 12.5~14.2시간, VM 2개에 걸침)
       -> Stage 1b 가중치 저장 -> Stage 2 fold 0 (540스텝, 약 16분) -> "== H48 TRAIN DONE v14h48_42 ==".
     H48_43: 같은 Stage 1b 가중치 -> fold 0 seed 43. C0_42·C0_43: v9 Stage 1 -> fold 0 (각 약 20분).
     **T8: H48_42.log의 "[stage1b] T8 처음 200스텝 평균 X초/스텝 (기준 ≤ 2.0)"이 2.0을 넘으면 세션을 멈추고 S3에 알려 주세요.**
     "== H48 FAIL =="이 나오면 이어 하지 말고 세션을 종료하고 알려 주세요.
     NTL_STOP_AT = VM_START + 7.3시간: VM 1은 Stage 1b 중간에 "== H48 STOP ==" / "== CHAIN STOP"으로 멈춥니다(정상). 체크포인트는 10분마다 서버로 받아집니다.
  5. 각 VM 끝: out/v14/H48/p0/fetch.log에서 마지막 "fetched H48__ntl_lora_v14h48_stage1b_ckpt.pt.<시각>"(또는 _stage1b.pt)이 STOP 뒤의 것인지 확인한 다음
     `touch $S/run/STOP_FETCH $S/run/STOP_PING`, ntl-v14h48 세션 종료, `rm -f $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 새 VM에서 1~3을 같은 CHAIN으로 다시.
     (VM 2·3에서 이미 끝난 군은 fold 0 가중치를 되돌려 놓으므로 예측만 하고 넘어갑니다. 세션이 일찍 사라져도 같은 방법으로 이어 합니다.)
  6. 모두 끝나면: chain.log "== CHAIN DONE: {'H48_42': 'DONE', 'H48_43': 'DONE', 'C0_42': 'DONE', 'C0_43': 'DONE'} ==" 확인, STOP_FETCH·STOP_PING, 세션 종료.
예상: GPU 시간 약 14~16시간(추정, VM 2~3개), VRAM 약 8~12GB (Qwen3 LoRA, 배치 4 × 누적 2, fp16; v9·H12와 같은 설정)
산출물: out/v14/H48/p0/ (ntl_lora_v14h48_42_oof.npz, _43_oof.npz, ntl_lora_v14h48c0_42_oof.npz, c0_43_oof.npz, ntl_lora_v14h48_stage1b.pt,
        ntl_lora_<tag>_fold0.pt 4개 (각 약 24MB), curve_stage1b.csv, loss_stage1b.csv, <군>.log, v14h48_p0_<군>_executed.ipynb, vmlogs/, fetch.log)
로그: out/v14/H48/p0/H48_42.log 등, out/v14/H48/p0/vmlogs/chain.log (VM 쪽 /content/out/<군>.log, /content/out/chain.log)
완료 판정: chain.log "== CHAIN DONE: …" + 4군 로그의 "== H48 TRAIN DONE <tag> ==" / 실패 판정: "== H48 FAIL ==" (STOP·CHAIN STOP은 이어 하기)
