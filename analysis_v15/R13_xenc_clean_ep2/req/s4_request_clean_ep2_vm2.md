요청자: 재는 일 v15-R13 (dispatch:ctx_65325a5613b3)
종류: colab
제목: v15 R13 **VM 2 이어 하기**: DeBERTa 쌍 교차 인코더 2 epoch(seed 42)의 epoch 2만 (VM 1이 epoch 경계에서 스스로 멈춤: 남은 113.9분 < 필요 114.9분. 이어 하기 파일 5.2GB 서버에 있음, md5 VM = 서버 274da2b542f53c5fb2af9e9394d67dc8). colab T4, 약 2.0 ~ 2.2시간
승인: S1 msg_2de2eec2c41c (기본값 VM 2 이어 하기, VM 1 + VM 2 합 4.5시간 안, **R14 뒤**)
순서: **R14(`ntl-v15r14`)가 다 끝난 뒤**에 시작해 주세요. 돌고 있는 R14 VM을 멈추지 마세요. `pgv4-*`와 다른 실험 세션은 건드리지 마세요. 세션 이름 `ntl-v15r13`(VM 1과 같은 이름, VM 1 세션은 종료됨), 작업 폴더 `out/v15/R13/work_clean/`.
외부 가중치: 없음(우리 v11 H4 DeBERTa Stage 1b, 베이스 microsoft/deberta-v3-large 공식 원본). 올리는 가중치는 Stage 1b 파일과, 그것에서 우리가 VM 1에서 1 epoch 학습한 이어 하기 파일(우리 것)뿐입니다. 사전학습 가중치는 받지 않습니다.
실행물: VM 1과 같은 out/v15/R13/run/clean_ep2.ipynb (md5 629bda246515ed3034908068c800c045, 바꾸지 않음). 노트북이 /content/out/xenc_clean_ep2resume_seed42.pt를 보면 epoch 2(스텝 1,328)부터 이어 합니다(CPU smoke: 이어 한 결과 = 끊김 없는 실행, 차이 0).
  도구: analysis_v15/R13_xenc_clean_ep2/colab/ (VM 1과 같음). bootstrap.sh가 RESTORE=1(기본)에서 서버의 이어 하기 파일·곡선을 올리고 VM에 RESTORED_RESUME 표시를 둡니다(그 파일은 다시 받지 않음).
GPU 한도: **VM 1 + VM 2 합 4.5시간.** VM 1 = 23:06:49 ~ 01:16:42 = 2.1647시간(S4 msg_86197f6b4032) → VM 2 남은 몫 **2.3353시간**.
  VM 2: **STOP_H 2.13** (= 2.3353 − 0.2). **하드 종료 = VM_START + 2.33시간**(끝나지 않았어도 세션 종료; 그 전에 학습 끝 가중치가 받아졌는지 봐 주세요).
  (NTL_STOP_AT은 학습 고리만 멈춥니다. 0.2시간은 학습 끝 추론·대리 점수·받기 몫입니다.)
  **시작 점검**: bootstrap이 끝나 "started chain VM_START=… 경과 E시간"(out/v15/R13/clean/chain.log 첫 줄의 '경과')이 나왔을 때 E > **0.43시간(26분)** (= STOP_H 2.13 − 1.7)이면
  epoch 2(약 90분 + 5% + 준비·읽기 7분 = 1.7시간)가 들어가지 않으므로 세션을 바로 종료하고 알려 주세요(GPU를 버리지 않음. 제가 S1에 다시 묻습니다).
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서)
  0. `~/.local/bin/colab sessions`로 자리 확인(R14 세션이 없어진 뒤). 서버 디스크 여유 8GB 이상(up_big이 이어 하기 파일을 out/v15/R13/work_clean/parts에 40MB 조각 5.2GB로 잠시 나눔 + 받을 학습 끝 가중치 0.87GB).
  1. `~/.local/bin/colab new -s ntl-v15r13 --gpu T4` (T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. `PYTHONSAFEPATH=1 REPO=$R VM_START=<1의 값> MODE=clean STOP_H=2.13 bash analysis_v15/R13_xenc_clean_ep2/colab/bootstrap.sh`  (VM 1의 5분 + 이어 하기 파일 5.2GB 올리기, 약 15 ~ 25분 예상)
     정상 출력: VM 1과 같은 줄들 + **"1"(RESTORED_RESUME 표시), "resume ckpt(epoch 1 끝): ok …"**(up_big md5 확인. R13 VM 2용으로 up.sh의 VM 잇기·md5 제한 시간을 크기에 맞춰 늘림: 5.2GB 515초), "curve: …", "daemon started", "started chain VM_START=… MODE=clean STOP_H=…".
     "MD5 MISMATCH"나 "FAIL("이 나오면 같은 명령 2를 한 번 다시 실행하고(경과 시간에 위 시작 점검을 적용), 또 나오면 알려 주세요.
  3. 백그라운드 받기와 유휴 방지: VM 1과 같음
     `rm -f out/v15/R13/work_clean/STOP_FETCH out/v15/R13/work_clean/STOP_PING`
     `PYTHONSAFEPATH=1 REPO=$R MODE=clean nohup bash analysis_v15/R13_xenc_clean_ep2/colab/fetcher.sh > out/v15/R13/work_clean/fetcher.out 2>&1 &`
     `PYTHONSAFEPATH=1 SES=ntl-v15r13 S=$R/out/v15/R13/work_clean nohup bash analysis_v15/R13_xenc_clean_ep2/colab/pinger.sh > /dev/null 2>&1 &`
     (fetcher.sh 조각 이름 버그(part.90 이후, S4 보고)는 고쳤습니다: GNU split -d 이름 part.9000 ~ 그대로. VM 2에서 받는 큰 파일은 0.87GB 22조각이라 걸리지 않습니다.)
     (VM 1의 로그·times는 제가 out/v15/R13/clean/vm1/과 times_clean_ep2.vm1.prevvm.json에 따로 두었습니다. fetcher가 clean.log·chain.log·gpu.log·times를 덮어써도 됩니다.)
  4. VM 안 순서(자동): T1 ~ T7·T4c(VM 1과 같은 수) -> "학습 전 s: 부분 파일 … 에서 읽음" -> **"이어 하기: xenc_clean_ep2resume_seed42.pt에서 epoch 1, 스텝 1328/2656부터 (앞 학습 90.4분, lr …)"**
     -> "epoch 2/2 시작: 스텝 1328" -> epoch 2 (1,328스텝, VM 1 실측 90.4분) -> 가중치 저장 -> 학습 끝 추론(약 10분) -> "== R8 PX DONE == ['h41', 'r7']" -> "== H22 TRAIN DONE ==".
     "이어 하기:" 줄 없이 "곡선 0/2656"이 나오면(처음부터 학습) 바로 세션을 종료하고 알려 주세요.
     "== H22 FAIL == NTL_STOP_AT 도달"이면 이어 할 파일이 없으므로(epoch 2 안에는 저장하지 않음) 세션을 종료하고 알려 주세요.
  5. 끝나면: chain.log "== CHAIN DONE: CLEAN DONE ==", fetch.log에 "fetched xenc_clean_ep2_seed42.pt.…", "got xenc_scores_clean_ep2.parquet", "got val_scores_clean_ep2.parquet",
     "got curve_clean_ep2.csv", "got times_clean_ep2.json", "got r8_pxs_h41.parquet", "got r8_pxs_r7.parquet" 줄을 확인한 뒤
     `touch out/v15/R13/work_clean/STOP_FETCH out/v15/R13/work_clean/STOP_PING`, ntl-v15r13 세션 종료. 종료 확인(`colab sessions`)과 VM 2 시작·종료 시각, VM 1 종료 시각을 알려 주세요.
     clean_ep2_executed.ipynb가 잘리면 gzip으로 받아 주세요.
예상: GPU 시간 약 2.0 ~ 2.2시간(준비·올리기 15 ~ 25분 + epoch 2 약 90분 + 추론 약 11분), VRAM 약 9GB, VM RAM 최고 약 10.6GB(이어 하기 파일을 CPU로 읽는 순간; VM 1 최고 5.4GB + 5.2GB, VM 12.9GB)
산출물: out/v15/R13/clean/ (xenc_scores_clean_ep2.parquet, val_scores_clean_ep2.parquet, curve_clean_ep2.csv, times_clean_ep2.json, r8_pxs_{h41,r7}.parquet, clean_ep2_executed.ipynb, clean.log, chain.log, gpu.log, fetch.log),
        out/v15/R13/weights/xenc_clean_ep2_seed42.pt 0.87GB
완료 판정: chain.log "== CHAIN DONE: CLEAN DONE ==", clean.log "이어 하기:" 줄과 "== H22 TRAIN DONE ==" / 실패 판정: clean.log "== H22 FAIL ==" 또는 "Traceback", chain.log "== CHAIN STOP"
답할 곳: dispatch:ctx_65325a5613b3 (queued / running / done / failed)
