요청자: v14 실험 H37 (dispatch:ctx_3f220956cdfc)
종류: colab
제목: v14 H37 P0 실행 요청: DeBERTa Stage 2 fold 0 재학습 5군 (C0_42 → H37_42 → C0_1042 → H37_1042 → R_42, Stage 1b 가중치에서, colab T4, 약 1.2시간, GPU 최대 3시간, VM 시작 + 2.75시간이면 끝난 군까지 저장하고 멈춤)
실행물: analysis_v14/H37_xp_supcon/h37_gpu.py p0 (스크립트, 노트북 아님; name_that_llm_v11_H4.ipynb 셀을 JSON으로 올려 exec). 도구: analysis_v14/H37_xp_supcon/colab/ (v14-H22 도구와 같은 방식, papermill 대신 python h37_gpu.py)
GPU 한도: **GPU 최대 3시간** (S1 승인). VM 안 NTL_STOP_AT = VM_START + 2.75시간(vm_chain.py가 넣음). 3시간이 되면 끝나지 않았어도 세션을 종료해 주세요.
명령: (저장소 루트 R=/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm 에서)
  0. `~/.local/bin/colab sessions`로 자리 확인. 다른 세션(pgv4-* 등)이 GPU를 쓰면 건드리지 말고 기다림.
  1. `~/.local/bin/colab new -s ntl-v14h37 --gpu T4` (T4만). READY 직후 `VM_START=$(date +%s)`를 적어 둠(queue.md에도).
  2. `REPO=$R VM_START=<1의 값> MODE=p0 bash analysis_v14/H37_xp_supcon/colab/bootstrap.sh`  (약 10~15분)
     올리는 것(모두 읽기만): 대회 파일 3개, analysis_v4/oof_v4.npz, out/v11/H4/ntl_deb_v11h4_oof.npz, out/v11/H4/kaggle_ds/ntl_deb_base/ (config·토크나이저 3개),
     **Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt (868MB, md5 7e8c71a2…) -> /content/data/deb-init/**, h37_gpu.py, 셀 JSON(out/v14/H37/run/h37_cells.json, bootstrap이 만듦).
     정상 출력: "셀 [...] -> .../h37_cells.json", "stage1b: ok ntl_deb_v11h4_stage1.pt 7e8c71a25a23d3d0ec04957bab563d6c", "daemon started", "started chain VM_START=… MODE=p0 STOP_H=2.75".
     "MD5 MISMATCH"나 "FAIL("이 나오면 같은 명령 2를 한 번 다시 실행하고, 또 나오면 알려 주세요.
  3. 백그라운드로 받기와 유휴 방지:
     `REPO=$R MODE=p0 nohup bash analysis_v14/H37_xp_supcon/colab/fetcher.sh > out/v14/H37/work_p0/fetcher.out 2>&1 &`
     `SES=ntl-v14h37 S=$R/out/v14/H37/work_p0 nohup bash analysis_v14/H37_xp_supcon/colab/pinger.sh > /dev/null 2>&1 &`
     (fetcher는 out/v14/H37/p0/에만 씀. 다른 실험의 fetcher.sh는 쓰지 마세요.)
  4. VM 안 순서(자동): h37_gpu.py p0 하나. Stage 1b 가중치 md5 확인 -> Stage 1b z (R5 줄) -> C0_42 -> H37_42 -> C0_1042 -> H37_1042 -> R_42 (군마다 약 7~9분, 끝날 때마다 h37_fold0.npz 갱신) -> "== H37 TRAIN DONE ==".
     "== H37 FAIL ==" (특히 "== H37 FAIL == OOM")이 나오면 이어 하지 말고 세션을 종료하고 알려 주세요(코드는 S3가 고침).
  5. 끝나면: out/v14/H37/p0/chain.log에 "== CHAIN DONE: P0 DONE ==" 또는 "== CHAIN STOP" 줄, 그리고 fetcher가 아래 산출물을 받은 것
     (out/v14/H37/p0/fetch.log의 "got h37_fold0.npz", "got h37_train.json", "got deb_curve_v14h37.csv", "got h37_steps_v14h37.csv" 줄)을 확인한 뒤
     `touch out/v14/H37/work_p0/STOP_FETCH out/v14/H37/work_p0/STOP_PING`, ntl-v14h37 세션 종료.
예상: GPU 시간 약 1.2시간(추정, 최대 3시간), VRAM 약 10GiB(추정, 마이크로 배치 16 × 누적 1, gradient checkpointing, fp16)
산출물: out/v14/H37/p0/ (h37_fold0.npz, h37_train.json, deb_curve_v14h37.csv, h37_steps_v14h37.csv, h37_<군>_f0.npz/json, h37_stage1b_f0.npz, h37_gpu.log, chain.log, gpu.log, fetch.log), 합계 약 20MB
로그: out/v14/H37/p0/h37_gpu.log, out/v14/H37/p0/chain.log (VM 쪽 /content/out/ 같은 이름)
완료 판정: chain.log "== CHAIN DONE: P0 DONE ==", h37_gpu.log "== H37 TRAIN DONE ==" / 실패 판정: h37_gpu.log "== H37 FAIL ==" 또는 "Traceback", chain.log "== CHAIN STOP"
