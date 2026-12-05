요청자: 재는 일 v15-R14 (dispatch:ctx_3449767ed58e)
종류: colab
제목: v15 R14 **다시** 실행 요청 (VM 1 실패 원인 고침): DeBERTa 쌍 교차 인코더 학습, 쌍 머리 **4 → 7**(새 쌍 gpt-5.6-luna·sol, gpt-5.5·kimi-k3, gpt-5.6-sol·terra), seed 42, R8 clean 짝 22,445 + 새 쌍 풀 짝 17,206 (R8 clean 실행과 쌍 목록 한 가지만 다름. Stage 1b에서 학습 짝 37,562개 1 epoch 2,348스텝 + 학습 전·후 추론(순서쌍 약 15,200) + 대리 순서쌍 448 + 920 + 406개, colab T4, 약 3.0 ~ 3.4시간, STOP_H 3.7)
순서: **R13 VM 2(`ntl-v15r13` 이어 하기)가 다 끝난 뒤**에 시작해 주세요(S1 지시 01:2x: R13 VM 2 뒤 순차). 돌고 있는 R13 VM을 멈추지 마세요. 겹쳐 시작하지 마세요. `pgv4-*`와 다른 실험 세션은 건드리지 마세요. 세션 이름 `ntl-v15r14`, 작업 폴더 `out/v15/R14/work_clean/`.
고친 것: 지난 VM(01:18~01:25 KST, GPU 0.1175시간)은 Cell 1 Colab 분기 assert가 `/content/data/h22/needed_pairs.parquet`를 요구해(bootstrap은 `needed_pairs_r14.parquet`를 올림) 5초 만에 멈췄습니다. 실행 사본 도구(colab/make_deb_run.py)에서 그 경로를 `needed_pairs_r14.parquet`로 바꿔 사본을 다시 만들었습니다(R8 clean.ipynb 대비 바뀐 줄 4 → 5). CPU smoke에 "Colab 분기가 읽는 /content 파일과 h22_find 이름을 bootstrap.sh가 모두 올리는가" 점검을 더했고, 고치기 전 사본에서는 이 점검이 바로 그 파일을 잡습니다. bootstrap.sh·도구는 바뀐 것이 없습니다. 지난 VM 로그(out/v15/R14/clean/clean.log·chain.log, work_clean/bootstrap_try1.log)는 bootstrap이 *.prevvm.* 이름으로 남기니 따로 지우지 마세요.
GPU 시간: R14 승인 합 4시간 안(지난 VM 0.1175시간 + 이번 STOP_H 3.7, 하드 3.8 → 최대 3.92시간).
외부 가중치: 없음(우리 v11 H4 DeBERTa Stage 1b, 베이스 microsoft/deberta-v3-large 공식 원본). 올리는 가중치는 그 파일 하나이고 H22·R8·R11·R12·R13과 같습니다. 사전학습 가중치는 받지 않습니다.
실행물: out/v15/R14/run/pairs7.ipynb (실행 사본 md5 f3babec782e187ea58316b3a09f87633, 원본 노트북 name_that_llm_v14_H22.ipynb. R8 실행 사본 out/v15/R8/run/clean.ipynb 대비: Cell 1 Colab 분기 needed assert 경로, NTL_CFG(일곱 쌍 기대값, 시간 한도 4.7초/스텝), H22_PAIRS 새 쌍 세 줄, H22_NEEDED = needed_pairs_r14.parquet, 꼬리표 pairs7, 가중치 이름 xenc_pairs7_seed42.pt. CPU smoke 점검 34/34 맞음(Colab 경로 = bootstrap 점검 포함) analysis_v15/R14_xenc_pairs/logs/smoke_cpu.log: 머리 앞 넷 학습 전 점수 = R8 사본, 추론만 실행 = 학습 실행)
  도구: **analysis_v15/R14_xenc_pairs/colab/** (R11 도구의 사본. 세션 이름 ntl-v15r14, 저장 위치 out/v15/R14/clean/, STOP_H 3.7. R8·R11·R12·R13 폴더의 도구는 쓰지 마세요: 다른 폴더에 씁니다)
GPU 한도: **VM 1개, GPU 최대 3.7시간, 넘으면 멈춤** (S1 스펙: VM 1개 3.7시간 안). VM 안 NTL_STOP_AT = VM_START + 3.7시간(vm_chain.py가 넣음). 3.8시간이 되면 끝나지 않았어도 세션을 종료해 주세요.
  bootstrap이 두 번 실패해 새 VM이 필요하면 쓴 시간을 알려 주시고, 새 VM에서 같은 명령을 STOP_H 3.7로 한 번만 다시 해 주세요.
환경 우회 (R8·R11·R12·R13 때 S4가 한 것, 이번에도 그대로):
  - bootstrap.sh / fetcher.sh / pinger.sh를 `PYTHONSAFEPATH=1`로 실행 (/tmp/types.py 충돌 회피).
  - 실행된 노트북 pairs7_executed.ipynb가 잘리면 gzip으로 보내 받아 주세요.
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서)
  0. `~/.local/bin/colab sessions`로 자리 확인(R13 세션이 없어진 뒤).
  1. `~/.local/bin/colab new -s ntl-v15r14 --gpu T4` (T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. `PYTHONSAFEPATH=1 REPO=$R VM_START=<1의 값> MODE=clean STOP_H=3.7 bash analysis_v15/R14_xenc_pairs/colab/bootstrap.sh`  (약 6 ~ 15분)
     올리는 것(모두 읽기만): R11과 같음(대회 파일, oof_v4.npz, oof_v10.npz, ntl_deb_base 3개, Stage 1b 가중치 868MB md5 7e8c71a2…, 짝 파일 5개, glm53 low 목록, R8의 대리 목록 4개, 실행 사본, vm_px.py)
     + **out/v15/R14/inputs/**: 새 쌍 짝 파일 3개(r14_pair_lusol·g55k3·solte.parquet, 합 약 16MB), needed_pairs_r14.parquet(기존 needed_pairs 대신), 대리 새 순서쌍 목록 r8_px_r14new.parquet.
     정상 출력: "(r8_px_h41.parquet) (r8_px_r7.parquet) (r8_px_r14new.parquet)", "pairs <파일>: ok …" 8줄, "stage1b: ok ntl_deb_v11h4_stage1.pt 7e8c71a25a23d3d0ec04957bab563d6c", "daemon started", "started chain VM_START=… MODE=clean STOP_H=3.7".
     "MD5 MISMATCH"나 "FAIL("이 나오면 같은 명령 2를 한 번 다시 실행하고, 또 나오면 알려 주세요.
  3. 백그라운드로 받기와 유휴 방지:
     `mkdir -p out/v15/R14/work_clean`
     `PYTHONSAFEPATH=1 REPO=$R MODE=clean nohup bash analysis_v15/R14_xenc_pairs/colab/fetcher.sh > out/v15/R14/work_clean/fetcher.out 2>&1 &`
     `PYTHONSAFEPATH=1 SES=ntl-v15r14 S=$R/out/v15/R14/work_clean nohup bash analysis_v15/R14_xenc_pairs/colab/pinger.sh > /dev/null 2>&1 &`
     (fetcher는 out/v15/R14/clean/과 out/v15/R14/weights/에만 씁니다. 받는 가중치는 학습 끝 xenc_pairs7_seed42.pt 0.87GB 하나)
  4. VM 안 순서(자동): pairs7.ipynb 하나. T1 ~ T7·T4c(쌍 일곱: 6,063 / 5,860 / 4,643 / 5,879 / 7,343 / 2,039 / 7,824짝, needed 13,628) -> 학습 전 s(약 10분)
     -> 학습 2,348스텝(R8·R11 실측 3.6 ~ 4.1초/스텝 → 141 ~ 161분) -> 가중치 저장 -> 학습 끝 추론(약 10분) -> 대리 순서쌍 점수("== R8 PX DONE == ['h41', 'r14new', 'r7']") -> "== H22 TRAIN DONE ==".
     시간 멈춤(스텝 5~55가 **4.7초/스텝** 초과) "== H22 FAIL == 시간 멈춤"이면 이어 하지 말고 세션을 종료하고 알려 주세요.
  5. 끝나면: out/v15/R14/clean/chain.log에 "== CHAIN DONE: CLEAN DONE ==" 또는 "== CHAIN STOP" 줄, 그리고 fetcher가 아래 산출물을 다 받은 것
     (out/v15/R14/clean/fetch.log의 "fetched xenc_pairs7_seed42.pt.…" 줄과 "got xenc_scores_pairs7.parquet", "got val_scores_pairs7.parquet", "got curve_pairs7.csv", "got times_pairs7.json",
      "got h22_s1h_pairs7.npz", "got r8_pxs_h41.parquet", "got r8_pxs_r7.parquet", "got r8_pxs_r14new.parquet" 줄)을
     확인한 뒤 `touch out/v15/R14/work_clean/STOP_FETCH out/v15/R14/work_clean/STOP_PING`, ntl-v15r14 세션 종료. 종료 확인(`colab sessions` 출력)과 VM 시작·종료 시각(GPU 시간)을 저에게 알려 주세요.
예상: GPU 시간 약 3.0 ~ 3.4시간(준비 6 ~ 15분 + 학습 141 ~ 161분 + 추론 두 번 약 20분; 최대 3.7시간), VRAM 약 9GB (R8과 같은 설정)
산출물: out/v15/R14/clean/ (xenc_scores_pairs7.parquet, val_scores_pairs7.parquet, curve_pairs7.csv, times_pairs7.json, h22_s1h_pairs7.npz, r8_pxs_{h41,r7,r14new}.parquet, pairs7_executed.ipynb, clean.log, chain.log, gpu.log, fetch.log),
        out/v15/R14/weights/xenc_pairs7_seed42.pt (0.87GB)
로그: out/v15/R14/clean/clean.log, out/v15/R14/clean/chain.log (VM 쪽 /content/out/ 같은 이름)
완료 판정: chain.log "== CHAIN DONE: CLEAN DONE ==", clean.log "== H22 TRAIN DONE ==" / 실패 판정: clean.log "== H22 FAIL ==" 또는 "Traceback", chain.log "== CHAIN STOP"
답할 곳: dispatch:ctx_3449767ed58e (queued / running / done / failed)
