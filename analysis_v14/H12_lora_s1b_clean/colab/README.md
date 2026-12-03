# v14-H12 Colab 실행 절차 (S4용)

v12-H4 colab 도구를 복사해 고친 것입니다. 세션 이름 `ntl-v14h12`, 결과는 `out/v14/H12/<군>/`(군 = H12, C0, H12r). `out/v9/`에는 쓰지 않습니다(v9 Stage 1 가중치는 읽기만).
Colab GPU 세션은 계정당 하나라 VM 1과 VM 2를 차례로 돌립니다. VM 2는 S3(v14 실험 H12)가 중간 평가 뒤 따로 요청합니다.

| VM | CHAIN | 하는 일 | 예상 |
|---|---|---|---|
| VM 1 | `H12` | Stage 1b(63,000행, 7,875스텝) → Stage 2 fold 5개 → full | 5.5~6.0h |
| VM 2 | `C0,H12r` | C0: Stage 1b → fold 5개 (full 없음) → H12r: Stage 1b 건너뜀(H12 Stage 1b 사본), Stage 2 seed 43, fold 5개 | 6.5~7.0h |

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v14/H12/work`)

1. GPU 잡기: `GPUS="T4 T4 T4" bash analysis_v14/H12_lora_s1b_clean/colab/get_gpu.sh` — 잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠.
2. 깨우기·받기 시작: `S=$S nohup bash .../colab/pinger.sh &`, `REPO=$R S=$S nohup bash .../colab/fetcher.sh &`
3. 올리고 시작: `REPO=$R S=$S VM_START=$VM_START bash .../colab/bootstrap.sh H12` (VM 2는 `C0,H12r`)
   - v9 Stage 1 md5, Stage 1b 표본 md5(`out/v14/H12/stage1b/manifest.json`)를 확인하고, 실행 사본을 만들어 올림.
   - `out/v14/H12/<군>/`에 받아 둔 가중치·체크포인트가 있으면 되돌려 놓고 이어 함(`RESTORE=0`이면 안 함).
   - `NTL_STOP_AT` = VM_START + 7.3h. 그때 Stage 1b는 체크포인트를 남기고 멈춤("== H12 STOP =="), 새 VM에서 3번을 다시 하면 이어 함.
4. 지켜볼 줄 (`out/v14/H12/<군>/<군>.log`, `out/v14/H12/vmlogs/chain.log`):
   - `T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가` / `T2 v9 Stage 1 가중치 ... md5 8dc7e647...`
   - `[stage1b] 행 63,000개 | 스텝 7875 | warmup 393 | lr 0.0001` (T3)
   - `[stage1b] T8 처음 200스텝 평균 X초/스텝 (기준 ≤ 2.0)` — **2.0을 넘으면 멈추고 S3에 알림**
   - `[stage2-foldk] 행 ... | 스텝 540` (T5), `fold k: 시작 상태 해시 ... (T7)`
   - 끝: `== H12 TRAIN DONE v14h12 ==` (C0 `v14h12c0`, H12r `v14h12r`), 체인 끝 `== CHAIN DONE: ... ==`
   - 실패: `== H12 FAIL ==`, 멈춤(이어 하기): `== H12 STOP ==` / `== CHAIN STOP: ... ==`
5. 산출물 (fetcher가 받음): `out/v14/H12/<군>/ntl_lora_<tag>_oof.npz`, `ntl_lora_<tag>_stage1b.pt`, `fold0~4.pt`, (H12만) `full.pt`,
   `curve_stage1b.csv`, `<군>.log`, `v14h12_<군>_executed.ipynb`. H12r 시작에는 `out/v14/H12/H12/ntl_lora_v14h12_stage1b.pt`가 있어야 함.
6. 끝나면 `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 정리.
