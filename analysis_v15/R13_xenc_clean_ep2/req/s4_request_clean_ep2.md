요청자: 재는 일 v15-R13 (dispatch:ctx_65325a5613b3)
종류: colab
제목: v15 R13 실행 요청: DeBERTa 쌍 교차 인코더 학습 **2 epoch**(seed 42), R8과 같은 clean 짝 22,445개로 (R8 clean 실행과 epoch 수 한 가지만 다름. Stage 1b에서 학습 짝 21,242개 2 epoch 2,656스텝 + 1 epoch 끝 추론 + 학습 끝 추론(순서쌍 14,344개) + 대리 순서쌍 448 + 920개 두 번, colab T4, 약 3.1 ~ 3.6시간, STOP_H 3.7)
순서: **R12(`ntl-v15r12`)가 다 끝난 뒤**에 시작해 주세요(S1 지시: R12 뒤 순차, 약 23:50 예상). 돌고 있는 R12 VM을 멈추지 마세요. R12와 겹쳐 시작하지 마세요. `pgv4-*`와 다른 실험 세션은 건드리지 마세요. 세션 이름 `ntl-v15r13`, 작업 폴더 `out/v15/R13/work_clean/`.
외부 가중치: 없음(우리 v11 H4 DeBERTa Stage 1b, 베이스 microsoft/deberta-v3-large 공식 원본). 올리는 가중치는 그 파일 하나이고 H22·R4·R8·R11·R12와 같습니다. 사전학습 가중치는 받지 않습니다.
실행물: out/v15/R13/run/clean_ep2.ipynb (실행 사본 md5 629bda246515ed3034908068c800c045, 원본 노트북 name_that_llm_v14_H22.ipynb. CPU smoke 점검 점검 21/21 맞음(이어 하기 = 끊김 없는 실행, 차이 0). R8 실행 사본 out/v15/R8/run/clean.ipynb 대비: NTL_CFG의 h22_epochs 2·h22_curve_points 20, 꼬리표 clean_ep2, 학습 고리를 epoch 고리로, epoch 1 끝에 1 epoch 산출·이어 하기 파일 저장.)
  도구: **analysis_v15/R13_xenc_clean_ep2/colab/** (R11 도구의 사본. 세션 이름 ntl-v15r13, 저장 위치 out/v15/R13/clean/, STOP_H 3.7. R8·R11·R12 폴더의 도구는 쓰지 마세요: 다른 폴더에 씁니다)
GPU 한도: **VM 1개, GPU 최대 3.7시간, 넘으면 멈춤** (S1 승인: VM 1 3.7시간 안. 나누면 합계 4.5시간 안). VM 안 NTL_STOP_AT = VM_START + 3.7시간(vm_chain.py가 넣음). 3.8시간이 되면 끝나지 않았어도 세션을 종료해 주세요(그 전에 아래 5의 이어 하기 파일이 받아졌는지 봐 주세요).
  bootstrap이 두 번 실패해 새 VM이 필요하면 쓴 시간을 알려 주시고, 새 VM에서 같은 명령을 STOP_H 3.7로 한 번만 다시 해 주세요(VM이 4시간에 사라지므로 STOP_H는 줄이지 않습니다).
환경 우회 (R8·R11·R12 때 S4가 한 것, 이번에도 그대로):
  - bootstrap.sh / fetcher.sh / pinger.sh를 `PYTHONSAFEPATH=1`로 실행 (/tmp/types.py 충돌 회피).
  - 실행된 노트북 clean_ep2_executed.ipynb가 잘리면 gzip으로 보내 받아 주세요(약 160KB).
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서)
  0. `~/.local/bin/colab sessions`로 자리 확인(R12 세션이 없어진 뒤).
  1. `~/.local/bin/colab new -s ntl-v15r13 --gpu T4` (T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. `PYTHONSAFEPATH=1 REPO=$R VM_START=<1의 값> MODE=clean STOP_H=3.7 bash analysis_v15/R13_xenc_clean_ep2/colab/bootstrap.sh`  (약 6 ~ 15분)
     올리는 것(모두 읽기만): R11과 같음(대회 파일, oof_v4.npz, oof_v10.npz, ntl_deb_base 3개, Stage 1b 가중치 868MB md5 7e8c71a2…, 짝 파일 5개, glm53 low 목록, needed_pairs, R8의 대리 목록 4개, 실행 사본, vm_px.py)
     + **학습 전 점수 out/v15/R8/clean/h22_s1h_clean.npz**(md5 34e1e28d…, R11 것과 같음) -> /content/out/h22_s1h_clean_ep2.npz (학습 전 추론 약 8분을 건너뜀).
     정상 출력: "(r8_px_h41.parquet) (r8_px_r7.parquet)", "s1h (h22_s1h_clean.npz): 1", "pairs <파일>: ok …" 5줄, "stage1b: ok ntl_deb_v11h4_stage1.pt 7e8c71a25a23d3d0ec04957bab563d6c", "daemon started", "started chain VM_START=… MODE=clean STOP_H=3.7".
     "MD5 MISMATCH"나 "FAIL("이 나오면 같은 명령 2를 한 번 다시 실행하고, 또 나오면 알려 주세요.
  3. 백그라운드로 받기와 유휴 방지:
     `mkdir -p out/v15/R13/work_clean`
     `PYTHONSAFEPATH=1 REPO=$R MODE=clean nohup bash analysis_v15/R13_xenc_clean_ep2/colab/fetcher.sh > out/v15/R13/work_clean/fetcher.out 2>&1 &`
     `PYTHONSAFEPATH=1 SES=ntl-v15r13 S=$R/out/v15/R13/work_clean nohup bash analysis_v15/R13_xenc_clean_ep2/colab/pinger.sh > /dev/null 2>&1 &`
     (fetcher는 out/v15/R13/clean/과 out/v15/R13/weights/에만 씁니다. 받는 가중치가 셋입니다: 1 epoch 끝 xenc_clean_ep2e1_seed42.pt 0.87GB, **이어 하기 xenc_clean_ep2resume_seed42.pt 약 5.2GB**(40MB 조각 약 130개, 학습 중에 받음), 학습 끝 xenc_clean_ep2_seed42.pt 0.87GB. 서버 디스크 남은 공간 29GB)
  4. VM 안 순서(자동): clean_ep2.ipynb 하나. T1 ~ T7·T4c(R8과 같은 수: 6,063 / 5,860 / 4,643 / 5,879짝) -> 학습 전 s는 올린 파일에서 읽음("학습 전 s: 부분 파일 … 에서 읽음")
     -> epoch 1 (1,328스텝, R8 실측 79.6분·R11 90.8분) -> **epoch 1 끝**: 이어 하기 파일 저장, 1 epoch 가중치로 추론(약 9분), "== H22 EPOCH1 DONE ==" 
     -> epoch 2 (1,328스텝) -> 가중치 저장 -> 학습 끝 추론(약 9분) -> 대리 순서쌍 점수("== R8 PX DONE == ['h41', 'r7']") -> "== H22 TRAIN DONE ==".
     시간 멈춤(스텝 5~55가 7.5초/스텝 초과) "== H22 FAIL == 시간 멈춤"이면 이어 하지 말고 세션을 종료하고 알려 주세요.
     **"== H22 FAIL == epoch 경계 멈춤"** 은 남은 시간이 epoch 2에 모자라서 노트북이 스스로 멈춘 것입니다. 그때는 fetch.log에 "fetched xenc_clean_ep2resume_seed42.pt.…" 줄이 생길 때까지(약 20 ~ 30분) 세션을 두었다가 종료하고 알려 주세요. 제가 S1에 VM 2 이어 하기를 정해 다시 요청합니다(같은 명령 2를 새 VM에서 하면 이어 하기 파일을 올려 epoch 2부터 합니다).
     VM이 epoch 2 중에 사라지면 알려 주세요(이어 하기 파일이 받아져 있는지 fetch.log와 함께).
  5. 끝나면: out/v15/R13/clean/chain.log에 "== CHAIN DONE: CLEAN DONE ==" 또는 "== CHAIN STOP" 줄, 그리고 fetcher가 아래 산출물을 다 받은 것
     (out/v15/R13/clean/fetch.log의 "fetched xenc_clean_ep2e1_seed42.pt.…", "fetched xenc_clean_ep2resume_seed42.pt.…", "fetched xenc_clean_ep2_seed42.pt.…" 줄과
      "got xenc_scores_clean_ep2.parquet", "got xenc_scores_clean_ep2_e1.parquet", "got val_scores_clean_ep2.parquet", "got val_scores_clean_ep2_e1.parquet", "got curve_clean_ep2.csv", "got times_clean_ep2.json",
      "got r8_pxs_h41.parquet", "got r8_pxs_r7.parquet", "got r8_pxs_e1_h41.parquet", "got r8_pxs_e1_r7.parquet" 줄)을
     확인한 뒤 `touch out/v15/R13/work_clean/STOP_FETCH out/v15/R13/work_clean/STOP_PING`, ntl-v15r13 세션 종료. 종료 확인(`colab sessions` 출력)과 VM 시작·종료 시각(GPU 시간)을 저에게 알려 주세요.
     이어 하기 파일을 다 못 받았어도 "== H22 TRAIN DONE =="이고 나머지를 다 받았으면 종료해도 됩니다(학습이 끝나면 그 파일은 쓰지 않습니다).
예상: GPU 시간 약 3.1 ~ 3.6시간(준비 6 ~ 15분 + 학습 2 × 80 ~ 91분 + 추론 두 번 약 20분; 최대 3.7시간), VRAM 약 9GB (R8과 같은 설정)
산출물: out/v15/R13/clean/ (xenc_scores_clean_ep2.parquet, xenc_scores_clean_ep2_e1.parquet, val_scores_clean_ep2(_e1).parquet, curve_clean_ep2.csv, times_clean_ep2.json, r8_pxs_{h41,r7}.parquet, r8_pxs_e1_{h41,r7}.parquet, clean_ep2_executed.ipynb, clean.log, chain.log, gpu.log, fetch.log),
        out/v15/R13/weights/ (xenc_clean_ep2_seed42.pt 0.87GB, xenc_clean_ep2e1_seed42.pt 0.87GB, xenc_clean_ep2resume_seed42.pt 약 5.2GB) 합계 약 7GB
로그: out/v15/R13/clean/clean.log, out/v15/R13/clean/chain.log (VM 쪽 /content/out/ 같은 이름)
완료 판정: chain.log "== CHAIN DONE: CLEAN DONE ==", clean.log "== H22 TRAIN DONE ==" / 실패 판정: clean.log "== H22 FAIL ==" 또는 "Traceback", chain.log "== CHAIN STOP"
답할 곳: dispatch:ctx_65325a5613b3 (queued / running / done / failed)
