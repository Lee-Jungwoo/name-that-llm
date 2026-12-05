요청자: 재는 일 v15-R12 (dispatch:ctx_604e64972c53)
종류: colab
제목: v15 R12 실행 요청: DeBERTa 쌍 교차 인코더 학습 seed 242, R8·R11과 같은 clean 짝 22,445개로 (R8·R11 clean 실행과 seed 한 가지만 다름. Stage 1b에서 풀 짝 21,242개 1 epoch 1,328스텝 + 순서쌍 14,344개 학습 전·후 추론 + 대리 순서쌍 448 + 920개 추론, colab T4, 약 1.75 ~ 1.95시간, GPU 최대 2.5시간, 넘으면 멈춤)
순서: **R11(`ntl-v15r11`)이 다 끝난 뒤**에 시작해 주세요(S1 지시: R11 뒤, 약 21:30 예상). 돌고 있는 R11 VM을 멈추지 마세요. R11과 겹쳐 시작하지 마세요(T1 스펙: R11이 Colab을 쓰는 동안 기다림). `pgv4-*`와 다른 실험 세션은 건드리지 마세요. 세션 이름 `ntl-v15r12`, 작업 폴더 `out/v15/R12/work_clean/`.
외부 가중치: 없음(우리 v11 H4 DeBERTa Stage 1b, 베이스 microsoft/deberta-v3-large 공식 원본). 올리는 가중치는 그 파일 하나이고 H22·H51·R4·R8·R11과 같습니다. 사전학습 가중치는 받지 않습니다.
실행물: out/v15/R12/run/clean_s242.ipynb (실행 사본, 원본 노트북 name_that_llm_v14_H22.ipynb. R8 실행 사본 out/v15/R8/run/clean.ipynb와 두 줄만 다름: NTL_CFG의 h22_seed 42 → 242, 산출 꼬리표 clean → clean_s242. md5 161cdb83ec65aa6389927b7b0ccec695).
  도구: **analysis_v15/R12_xenc_clean_s242/colab/** (R11 때 쓴 analysis_v15/R11_xenc_clean_s142/colab/의 사본. 세션 이름 ntl-v15r12, 저장 위치 out/v15/R12/clean/, STOP_H 2.5. R11·R8·R4·H22 폴더의 도구는 쓰지 마세요: 다른 폴더에 씁니다)
GPU 한도: **VM 1개, GPU 최대 2.5시간, 넘으면 멈춤** (S1 승인: R12 합계 2.5시간 안). VM 안 NTL_STOP_AT = VM_START + 2.5시간(vm_chain.py가 넣음, STOP_H 2.5). 2.6시간이 되면 끝나지 않았어도 세션을 종료해 주세요.
  bootstrap이 두 번 실패해 새 VM이 필요하면(R8 VM 1 때처럼), 쓴 시간을 알려 주시고 **STOP_H = 2.5 − 쓴 시간 − 0.05**(소수 둘째 자리 버림)로 같은 명령을 새 VM에서 한 번만 다시 해 주세요. 그 값이 2.0보다 작아지면 다시 하지 말고 알려 주세요.
환경 우회 (s42·s142·R4·R8·R11 때 S4가 한 것, 이번에도 그대로):
  - bootstrap.sh / fetcher.sh / pinger.sh를 `PYTHONSAFEPATH=1`로 실행 (/tmp/types.py 충돌 회피).
  - 실행된 노트북 clean_s242_executed.ipynb가 잘리면 gzip으로 보내 받아 주세요(s42·s142 때 약 144KB).
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서)
  0. `~/.local/bin/colab sessions`로 자리 확인(R11 세션 ntl-v15r11이 없어진 뒤). `pgv4-*`는 건드리지 않음.
  1. `~/.local/bin/colab new -s ntl-v15r12 --gpu T4` (T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. `PYTHONSAFEPATH=1 REPO=$R VM_START=<1의 값> MODE=clean STOP_H=2.5 bash analysis_v15/R12_xenc_clean_s242/colab/bootstrap.sh`  (약 10~15분)
     올리는 것(모두 읽기만): 대회 파일, analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz, out/v11/H4/kaggle_ds/ntl_deb_base/ (config·토크나이저 3개),
     Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt (868MB, md5 7e8c71a2…) -> /content/data/deb-init/,
     짝 파일 4개 + 3자 짝 파일 data/aug_pairs/matched_v14/ (합 약 52MB), out/v14/H22/inputs/glm53_low_texts_pool.parquet -> /content/data/aug_pairs/,
     out/v14/H22/s2/needed_pairs.parquet, **R8이 만든** out/v15/R8/inputs/의 r8_cand_sha1.parquet·r8_px_texts.parquet(2.9MB)·r8_px_h41.parquet·r8_px_r7.parquet -> /content/data/h22/,
     실행 사본 clean_s242.ipynb, vm_px.py. Open Pool·사전학습 모델은 올리지 않습니다.
     (out/v15/R12/weights/xenc_clean_seed242.pt와 out/v15/R12/clean/h22_s1h_clean_s242.npz는 아직 없으므로 처음부터 학습합니다.)
     정상 출력: "(r8_px_h41.parquet) (r8_px_r7.parquet)", "pairs <파일>: ok <파일> <md5>" 5줄, "stage1b: ok ntl_deb_v11h4_stage1.pt 7e8c71a25a23d3d0ec04957bab563d6c", "daemon started", "started chain VM_START=… MODE=clean STOP_H=2.5".
     "MD5 MISMATCH"나 "FAIL("이 나오면 같은 명령 2를 한 번 다시 실행하고, 또 나오면 알려 주세요.
  3. 백그라운드로 받기와 유휴 방지:
     `mkdir -p out/v15/R12/work_clean`
     `PYTHONSAFEPATH=1 REPO=$R MODE=clean nohup bash analysis_v15/R12_xenc_clean_s242/colab/fetcher.sh > out/v15/R12/work_clean/fetcher.out 2>&1 &`
     `PYTHONSAFEPATH=1 SES=ntl-v15r12 S=$R/out/v15/R12/work_clean nohup bash analysis_v15/R12_xenc_clean_s242/colab/pinger.sh > /dev/null 2>&1 &`
     (fetcher는 out/v15/R12/clean/과 out/v15/R12/weights/에만 씁니다.)
  4. VM 안 순서(자동): clean_s242.ipynb 하나. Stage 1b 가중치 읽기(T2 md5, train 18칸 BA 0.5706 ± 0.003, 어긋나면 바로 "== H22 FAIL ==")
     -> 교차 인코더 머리(T3) -> 짝 표(T4: 6,166 / 5,860 / 4,704 / 5,940짝) -> T4c(대리 행이 든 짝 103 / 0 / 61 / 61개를 빼 6,063 / 5,860 / 4,643 / 5,879짝) -> 토큰·구간(T5) -> 순서쌍(T7: 14,344개)
     -> 학습 전 s (약 7분) -> 학습 1,328스텝(R8 clean 실측 79.8분; 스텝 5~55의 s/스텝이 7.5를 넘으면 노트북이 스스로 멈춤 "== H22 FAIL == 시간 멈춤")
     -> 가중치 저장 -> 학습 후 s (약 7분) -> 저장 -> 대리 순서쌍 점수("== R8 PX DONE == ['h41', 'r7']", 1분 안) -> "== H22 TRAIN DONE ==".
     시간 멈춤이나 다른 "== H22 FAIL =="이 나오면 이어 하지 말고 세션을 종료하고 알려 주세요. "R8 PX FAILED" 줄만 있고 "== H22 TRAIN DONE =="이 있으면 정상 종료로 보고 그 줄을 알려 주세요.
     VM이 중간에 사라지면 알려 주세요(가중치가 받아져 있으면 같은 명령 2로 새 VM에서 이어 하며 학습을 건너뛰고 추론만 합니다. 합계 GPU 2.5시간 안에서만).
  5. 끝나면: out/v15/R12/clean/chain.log에 "== CHAIN DONE: CLEAN DONE ==" 또는 "== CHAIN STOP" 줄, 그리고 fetcher가 아래 산출물을 다 받은 것
     (out/v15/R12/clean/fetch.log의 "fetched xenc_clean_seed242.pt.…" 줄과 "got xenc_scores_clean_s242.parquet", "got val_scores_clean_s242.parquet", "got curve_clean_s242.csv", "got times_clean_s242.json", "got r8_pxs_h41.parquet", "got r8_pxs_r7.parquet" 줄)을
     확인한 뒤 `touch out/v15/R12/work_clean/STOP_FETCH out/v15/R12/work_clean/STOP_PING`, ntl-v15r12 세션 종료. 종료 확인(`colab sessions` 출력)과 VM 시작·종료 시각(GPU 시간)을 저에게 알려 주세요.
예상: GPU 시간 약 1.75 ~ 1.95시간(R8 clean 실측: VM 1.74시간, 노트북 95.5분, GPU 메모리 최대 8.64GiB; 원 s242(R4) 실측: VM 1.80시간, 노트북 99.2분; 최대 2.5시간), VRAM 약 9GB (마이크로 배치 4짝(최대 640토큰) × 누적 4, gradient checkpointing, fp16)
산출물: out/v15/R12/clean/ (xenc_scores_clean_s242.parquet, val_scores_clean_s242.parquet, curve_clean_s242.csv, times_clean_s242.json, h22_s1h_clean_s242.npz, r8_pxs_h41.parquet, r8_pxs_r7.parquet, clean_s242_executed.ipynb, clean.log, chain.log, gpu.log, fetch.log),
        out/v15/R12/weights/xenc_clean_seed242.pt (fp16, 약 0.87GB) 합계 약 0.9GB (서버 디스크 남은 공간 29GB)
로그: out/v15/R12/clean/clean.log, out/v15/R12/clean/chain.log (VM 쪽 /content/out/ 같은 이름)
완료 판정: chain.log "== CHAIN DONE: CLEAN DONE ==", clean.log "== H22 TRAIN DONE ==" / 실패 판정: clean.log "== H22 FAIL ==" 또는 "Traceback", chain.log "== CHAIN STOP"
답할 곳: dispatch:ctx_604e64972c53 (queued / running / done / failed)
