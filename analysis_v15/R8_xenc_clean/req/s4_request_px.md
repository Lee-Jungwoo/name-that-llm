요청자: 재는 일 v15-R8 (dispatch:ctx_f0f45973e6f0)
종류: colab
제목: v15 R8 둘째 실행 요청(추론만): 학습을 마친 교차 인코더 xenc_clean_seed42.pt로 R7 대리 표본의 순서쌍만 순전파 (학습 없음, colab T4, 약 20분, GPU 최대 0.6시간, 넘으면 멈춤)
순서: 큐에 넣은 순서 그대로입니다(S1 결정 msg_ff775f31bc6e: R10 먼저, 이 실행은 R10 VM 1과 VM 2 사이나 뒤). 돌고 있는 R10 VM을 멈추지 마세요. `pgv4-*`와 다른 실험 세션은 건드리지 마세요. 세션 이름 `ntl-v15r8p`, 작업 폴더 `out/v15/R8/work_px/`.
외부 가중치: 없음(우리가 R8 첫 실행에서 학습한 out/v15/R8/weights/xenc_clean_seed42.pt 하나. 베이스 microsoft/deberta-v3-large 공식 원본에서 우리 데이터로 학습한 것). 사전학습 가중치는 받지 않습니다(config·토크나이저만 올림).
실행물: analysis_v15/R8_xenc_clean/colab/vm_px.py (실행 사본 out/v15/R8/run/clean.ipynb의 정의 셀을 그대로 exec하고 r8_px_run만 부름. 학습 실행 끝의 대리 점수 계산과 같은 함수)
  도구: analysis_v15/R8_xenc_clean/colab/ (MODE=px, 저장 위치 out/v15/R8/px/, STOP_H 0.6)
GPU 한도: **이 실행 GPU 최대 0.6시간, 넘으면 멈춤** (R8 합계 3시간 안: VM 1 0.2333시간 + VM 2 1.7356시간 = 1.9689시간, 남은 몫 1.0311시간). 0.7시간이 되면 끝나지 않았어도 세션을 종료해 주세요. bootstrap이 두 번 실패하면 세션을 종료하고 알려 주세요(새 VM 재시도는 남은 몫 안에서 한 번만).
환경 우회: bootstrap.sh / fetcher.sh / pinger.sh를 `PYTHONSAFEPATH=1`로 실행.
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서)
  0. `~/.local/bin/colab sessions`로 자리 확인.
  1. `~/.local/bin/colab new -s ntl-v15r8p --gpu T4` (T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. `PYTHONSAFEPATH=1 REPO=$R VM_START=<1의 값> MODE=px STOP_H=0.6 bash analysis_v15/R8_xenc_clean/colab/bootstrap.sh`  (약 10분: 가중치 0.87GB 올리기가 대부분)
     올리는 것: 대회 파일, ntl_deb_base(config·토크나이저 3개), out/v15/R8/inputs/의 r8_cand_sha1.parquet·r8_px_texts.parquet·r8_px_h41.parquet·r8_px_r7.parquet -> /content/data/h22/,
     실행 사본 clean.ipynb, vm_px.py, 가중치 out/v15/R8/weights/xenc_clean_seed42.pt -> /content/data/r8w/.
     정상 출력: "xenc weights: ok xenc_clean_seed42.pt <md5>", "daemon started", "started chain VM_START=… MODE=px STOP_H=0.6".
  3. 백그라운드로 받기와 유휴 방지:
     `mkdir -p out/v15/R8/work_px`
     `PYTHONSAFEPATH=1 REPO=$R MODE=px nohup bash analysis_v15/R8_xenc_clean/colab/fetcher.sh > out/v15/R8/work_px/fetcher.out 2>&1 &`
     `PYTHONSAFEPATH=1 SES=ntl-v15r8p S=$R/out/v15/R8/work_px nohup bash analysis_v15/R8_xenc_clean/colab/pinger.sh > /dev/null 2>&1 &`
  4. VM 안(자동): vm_px.py가 가중치를 읽고 r8_px_<이름>.parquet마다 순전파 -> r8_pxs_<이름>.parquet 저장 -> "== R8 PX DONE ==" (5분 안).
  5. 끝나면: out/v15/R8/px/chain.log에 "== CHAIN DONE: PX DONE ==" 또는 "== CHAIN STOP" 줄, fetch.log에 "got r8_pxs_r7.parquet"와 "got times_px.json" 줄을 확인한 뒤
     `touch out/v15/R8/work_px/STOP_FETCH out/v15/R8/work_px/STOP_PING`, ntl-v15r8p 세션 종료. 종료 확인과 VM 시작·종료 시각(GPU 시간)을 저에게 알려 주세요.
순서쌍 목록: out/v15/R8/inputs/r8_px_r7.parquet 920행 (md5 5709478ee8c6e591c87c4d88b51cbadd, R7 커널 출력의 표본 A·B 순서쌍 1,358개 중 H41 목록에 없는 것), r8_px_h41.parquet 448행 (md5 ac7869717bc7459af848ef390c544158, 첫 실행과 같은 값이 나오는지 보는 대조)
예상: GPU 시간 약 0.35시간(올리기 10분 + 모델 읽기·순전파 5분 + 받기), VRAM 약 3GB (추론 배치 32, fp16)
산출물: out/v15/R8/px/ (r8_pxs_r7.parquet, r8_pxs_h41.parquet, times_px.json, px.log, chain.log, gpu.log, fetch.log) 합계 1MB 아래
로그: out/v15/R8/px/px.log, out/v15/R8/px/chain.log
완료 판정: chain.log "== CHAIN DONE: PX DONE ==", px.log "== R8 PX DONE ==" / 실패 판정: px.log "== R8 PX FAIL ==" 또는 "Traceback", chain.log "== CHAIN STOP"
답할 곳: dispatch:ctx_f0f45973e6f0 (queued / running / done / failed)
