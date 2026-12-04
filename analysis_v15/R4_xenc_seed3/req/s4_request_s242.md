요청자: 재는 일 v15-R4 (dispatch:ctx_b1a05f760c7d)
종류: colab
제목: v15 R4 실행 요청: DeBERTa 쌍 교차 인코더 학습 seed 242 (v14-H22 s42·H51 s142와 seed만 다름. Stage 1b에서 풀 짝 21,447개 1 epoch + 순서쌍 14,344개 학습 전·후 추론, colab T4, 약 1.9시간, GPU 최대 4시간, 넘으면 멈춤)
순서: **Colab 둘째 세션입니다(사용자 12-04: 계정당 동시 2세션).** R3(`ntl-v15r3`)와 **동시에** 돌립니다. R3 요청이 아직 안 왔으면 이 요청을 먼저 시작해도 됩니다.
  - `colab new`가 "too many active sessions"로 거절되면 그 문구 그대로 저(dispatch:ctx_b1a05f760c7d)와 S1(dispatch:ctx_e33261833b1a)에 알리고, R3가 끝난 뒤 그 자리에서 이 요청을 시작해 주세요. Kaggle로 옮기지 않습니다.
  - `pgv4-*`와 `ntl-v15r3`은 건드리지 마세요. 세션 이름·도구 폴더·작업 폴더·fetcher·pinger가 R3와 모두 다릅니다(아래).
외부 가중치: 없음. 올리는 가중치는 우리 v11-H4 DeBERTa Stage 1b 하나(베이스 `microsoft/deberta-v3-large`를 우리가 학습한 것, H22·H51과 같은 파일). 사전학습 가중치는 받지 않습니다.
실행물: out/v15/R4/run/s242.ipynb (실행 사본, 원본 노트북 name_that_llm_v14_H22.ipynb; H51의 s142.ipynb와 diff 1줄: NTL_CFG "h22_seed": 142 → 242. md5 37c8fd0a2db096a36d7f0d8616f082c0).
  도구: **analysis_v15/R4_xenc_seed3/colab/** (H51 때 쓴 analysis_v14/H22_pair_xenc/colab/의 사본. 세션 이름 ntl-v15r4, 저장 위치 out/v15/R4/, STOP_H 3.7로만 바뀜. H22 폴더의 도구는 쓰지 마세요: out/v14/H22에 씁니다)
GPU 한도: **GPU 최대 4시간, 넘으면 멈춤** (S1 승인). VM 안 NTL_STOP_AT = VM_START + 3.7시간(vm_chain.py가 넣음, STOP_H 3.7). 3.9시간이 되면 끝나지 않았어도 세션을 종료해 주세요.
환경 우회 (s42·s142 때 S4가 한 것, 이번에도 그대로):
  - bootstrap.sh / fetcher.sh / pinger.sh를 `PYTHONSAFEPATH=1`로 실행 (/tmp/types.py 충돌 회피).
  - 실행된 노트북 s242_executed.ipynb가 잘리면 gzip으로 보내 받아 주세요(s42·s142 때 약 144KB).
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서)
  0. `~/.local/bin/colab sessions`로 자리 확인.
  1. `~/.local/bin/colab new -s ntl-v15r4 --gpu T4` (T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. `PYTHONSAFEPATH=1 REPO=$R VM_START=<1의 값> MODE=s242 STOP_H=3.7 bash analysis_v15/R4_xenc_seed3/colab/bootstrap.sh`  (약 10~15분)
     올리는 것(모두 읽기만): 대회 파일, analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz, out/v11/H4/kaggle_ds/ntl_deb_base/ (config·토크나이저 3개),
     Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt (868MB, md5 7e8c71a2…) -> /content/data/deb-init/,
     짝 파일 4개 + 3자 짝 파일 data/aug_pairs/matched_v14/ (합 약 52MB), out/v14/H22/inputs/glm53_low_texts_pool.parquet -> /content/data/aug_pairs/,
     out/v14/H22/s2/needed_pairs.parquet -> /content/data/h22/, 실행 사본 s242.ipynb. Open Pool·사전학습 모델은 올리지 않습니다.
     (out/v15/R4/weights/xenc_seed242.pt와 out/v15/R4/s242/h22_s1h_s242.npz는 아직 없으므로 처음부터 학습합니다.)
     정상 출력: "pairs <파일>: ok <파일> <md5>" 5줄, "stage1b: ok ntl_deb_v11h4_stage1.pt 7e8c71a25a23d3d0ec04957bab563d6c", "daemon started", "started chain VM_START=… MODE=s242 STOP_H=3.7".
     "MD5 MISMATCH"나 "FAIL("이 나오면 같은 명령 2를 한 번 다시 실행하고, 또 나오면 알려 주세요.
  3. 백그라운드로 받기와 유휴 방지:
     `mkdir -p out/v15/R4/work_s242`
     `PYTHONSAFEPATH=1 REPO=$R MODE=s242 nohup bash analysis_v15/R4_xenc_seed3/colab/fetcher.sh > out/v15/R4/work_s242/fetcher.out 2>&1 &`
     `PYTHONSAFEPATH=1 SES=ntl-v15r4 S=$R/out/v15/R4/work_s242 nohup bash analysis_v15/R4_xenc_seed3/colab/pinger.sh > /dev/null 2>&1 &`
     (fetcher는 out/v15/R4/s242/와 out/v15/R4/weights/에만 씁니다. out/v14/H22/는 건드리지 않습니다. R3의 fetcher·pinger와 따로 돕니다.)
  4. VM 안 순서(자동): s242.ipynb 하나. Stage 1b 가중치 읽기(T2 md5, train 18칸 BA 0.5706 ± 0.003, 어긋나면 바로 "== H22 FAIL ==")
     -> 교차 인코더 머리(T3) -> 짝 표(T4: 6,166 / 5,860 / 4,704 / 5,940짝) -> 토큰·구간(T5) -> 순서쌍(T7: 14,344개)
     -> 학습 전 s (약 8분) -> 학습 1,341스텝(s142 실측 86분; 스텝 5~55의 s/스텝이 7.5를 넘으면 노트북이 스스로 멈춤 "== H22 FAIL == 시간 멈춤")
     -> 가중치 저장 -> 학습 후 s (약 8분) -> 저장 -> "== H22 TRAIN DONE ==".
     시간 멈춤이나 다른 "== H22 FAIL =="이 나오면 이어 하지 말고 세션을 종료하고 알려 주세요.
     VM이 중간에 사라지면 알려 주세요(가중치가 받아져 있으면 같은 명령 2로 새 VM에서 이어 하며 학습을 건너뛰고 추론만 합니다. 합계 GPU 4시간 안에서만).
  5. 끝나면: out/v15/R4/s242/chain.log에 "== CHAIN DONE: S242 DONE ==" 또는 "== CHAIN STOP" 줄, 그리고 fetcher가 아래 산출물을 다 받은 것
     (out/v15/R4/s242/fetch.log의 "fetched xenc_seed242.pt.…" 줄과 "got xenc_scores_s242.parquet", "got val_scores_s242.parquet", "got curve_s242.csv", "got times_s242.json" 줄)을
     확인한 뒤 `touch out/v15/R4/work_s242/STOP_FETCH out/v15/R4/work_s242/STOP_PING`, ntl-v15r4 세션 종료. 종료 확인(`colab sessions` 출력)과 VM 시작·종료 시각(GPU 시간)을 저에게 알려 주세요.
예상: GPU 시간 약 1.9시간(s142 실측: VM 시작 → 체인 끝 1시간 52분, 노트북 104.4분, GPU 메모리 최대 9.03GiB; 최대 4시간), VRAM 약 9GB (마이크로 배치 4짝(최대 640토큰) × 누적 4, gradient checkpointing, fp16)
산출물: out/v15/R4/s242/ (xenc_scores_s242.parquet, val_scores_s242.parquet, curve_s242.csv, times_s242.json, h22_s1h_s242.npz, s242_executed.ipynb, s242.log, chain.log, gpu.log, fetch.log),
        out/v15/R4/weights/xenc_seed242.pt (fp16, 약 0.87GB) 합계 약 0.9GB (서버 디스크 남은 공간 30GB)
로그: out/v15/R4/s242/s242.log, out/v15/R4/s242/chain.log (VM 쪽 /content/out/ 같은 이름)
완료 판정: chain.log "== CHAIN DONE: S242 DONE ==", s242.log "== H22 TRAIN DONE ==" / 실패 판정: s242.log "== H22 FAIL ==" 또는 "Traceback", chain.log "== CHAIN STOP"
답할 곳: dispatch:ctx_b1a05f760c7d (queued / running / done / failed)
