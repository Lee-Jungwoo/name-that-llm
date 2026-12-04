# v14-H48 Colab 실행 절차 (S4용)

v14-H12 colab 도구를 복사해 고친 것입니다. 세션 이름 `ntl-v14h48`, 결과는 `out/v14/H48/p0/`(P0) · `out/v14/H48/p1/`(P1).
`out/v9/`, `data/`에는 쓰지 않습니다(v9 Stage 1 가중치와 v9 풀은 읽기만).
Colab GPU 세션은 계정당 하나이므로 VM을 차례로 돌립니다. `pgv4-*` 세션은 건드리지 않습니다.

## P0 (fold 0, 약 16시간, VM 2~3개)

| VM | CHAIN | 하는 일 | 예상 |
|---|---|---|---|
| VM 1 | `H48_42,H48_43,C0_42,C0_43` | 준비 → Stage 1b(v9 풀 230,950행, 28,869스텝) 0 → NTL_STOP_AT(VM_START + 7.3h)에서 체크포인트 남기고 멈춤 | 7.3h |
| VM 2 | `H48_42,H48_43,C0_42,C0_43` (같음) | 받아 둔 체크포인트에서 Stage 1b 이어 하기 → H48_42 fold 0 → H48_43 fold 0 → C0_42 → C0_43 (시간이 모자라면 멈춤) | ≤ 7.3h |
| VM 3 (필요할 때만) | 남은 군만 (S3가 알려 줌. 예 `H48_42,H48_43,C0_42,C0_43` 또는 `C0_42,C0_43`) | 남은 Stage 1b·fold | 1~3h |

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v14/H48/work`)

1. GPU 잡기: `GPUS="T4 T4 T4" bash analysis_v14/H48_recipe/colab/get_gpu.sh` — 잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠.
2. 깨우기·받기 시작: `S=$S nohup bash analysis_v14/H48_recipe/colab/pinger.sh &`,
   `REPO=$R S=$S STAGE=p0 nohup bash analysis_v14/H48_recipe/colab/fetcher.sh &`
3. 올리고 시작: `REPO=$R S=$S VM_START=$VM_START STAGE=p0 bash analysis_v14/H48_recipe/colab/bootstrap.sh H48_42,H48_43,C0_42,C0_43`
   - v9 Stage 1 md5(`8dc7e647…`)와 v9 풀 md5(`10d1c13b…`)를 확인하고, 실행 사본 4개를 만들어 올림. 풀(115MB)은 40MB 조각 3개로 올림.
   - `out/v14/H48/p0/`에 받아 둔 Stage 1b 가중치(없으면 체크포인트)·fold 가중치·`curve_stage1b.csv`·`loss_stage1b.csv`가 있으면 되돌려 놓고 이어 함
     (VM 2부터. 체크포인트 스텝을 출력함). `RESTORE=0`이면 안 함.
   - `NTL_STOP_AT` = VM_START + 7.3h.
4. 지켜볼 줄 (`out/v14/H48/p0/H48_42.log` 등 `<군>.log`, `out/v14/H48/p0/vmlogs/chain.log`):
   - `T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가` / `T2 v9 Stage 1 가중치 ... md5 8dc7e647...`
   - `Stage 1b 풀 ... md5 10d1c13b... | 필터 뒤 231,036행`, `Stage 1 행 가중치(라벨 균형): 최소 0.545 / 최대 3.623`, `Stage 1 데이터 (full): 230,950행`
   - `[stage1b] 행 230,950개 | 스텝 28869 | warmup 1443 | lr 0.0001` (T3), `[stage1b] 첫 epoch 배치 순서 해시: seed 42 X / 실행 seed 43 Y` (X ≠ Y)
   - `[stage1b] T8 처음 200스텝 평균 X초/스텝 (기준 ≤ 2.0)` — **2.0을 넘으면 S3에 바로 알림**
   - `[stage2-fold0] 행 2,159개 | 스텝 540` (T5), `fold 0: 시작 상태 해시 ... (T7)`
   - 끝: `== H48 TRAIN DONE v14h48_42 ==` (H48_43 `v14h48_43`, C0 `v14h48c0_42`·`v14h48c0_43`), 체인 끝 `== CHAIN DONE: ... ==`
   - 실패: `== H48 FAIL ==`, 멈춤(이어 하기): `== H48 STOP ==` / `== CHAIN STOP: ... ==`
5. VM이 끝나기 전에 fetcher가 받은 `out/v14/H48/p0/ntl_lora_v14h48_stage1b_ckpt.pt`(또는 `_stage1b.pt`)와 `fetch.log` 시각을 확인합니다.
   NTL_STOP_AT의 마지막 체크포인트가 받아졌는지 본 뒤 VM을 놓고, 새 VM에서 1 ~ 3을 다시 합니다(같은 CHAIN).
6. 산출물 (fetcher가 받음, `out/v14/H48/p0/`): `ntl_lora_<tag>_oof.npz`(4개), `ntl_lora_v14h48_stage1b.pt`, `ntl_lora_<tag>_fold0.pt`(4개),
   `curve_stage1b.csv`, `loss_stage1b.csv`, `<군>.log`, `v14h48_p0_<군>_executed.ipynb`, `vmlogs/`.
7. 모든 군이 끝나면 `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 정리.

## P1 (S3가 따로 요청할 때만)

`STAGE=p1`로 같은 순서. CHAIN `H48_42,H48_43,C0_42`. P0 Stage 1b 가중치(`out/v14/H48/p0/ntl_lora_v14h48_stage1b.pt`)를 올리고 Stage 1b는 하지 않습니다.
fold 1~4만(full 모델 없음, v15 개정 design 11장 3). fold마다 test 로짓 `ntl_lora_<tag>_test_fold<k>.npy`를 저장하고 fetcher가 받습니다.
결과 `out/v14/H48/p1/`, 로그 `<군>_p1.log`. LB 후보 = H48_42 fold 0(P0 npz test) ~ 4 test 로짓 평균.
