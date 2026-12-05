# v15-R6b Colab 실행 절차 (S4용)

v15-R6 colab 도구를 복사해 이름과 입력만 바꾼 것입니다. 순서는 R3·R6 때와 같습니다. 세션 이름 `ntl-v15r6b`, 결과는 `out/v15/R6b/`.
`out/v9/`, `out/v12/`, `data/`에는 쓰지 않습니다(v9 Stage 1 가중치는 읽기만).
이 요청은 Colab GPU 세션을 하나만 씁니다. `pgv4-*`와 모르는 세션은 건드리지 않습니다. 자리가 없으면 기다립니다(Kaggle로 옮기지 않음).

## 하는 일 (약 1.7시간, VM 1개. GPU 승인은 합계 3시간)

| 군 | 하는 일 | 예상 |
|---|---|---|
| (준비) | 베이스 `Qwen/Qwen3-4B-Base`(revision 906bfd4b, 약 8GB)를 VM에서 받고 sha256 확인 | 약 5~10분 |
| REF43 | Stage 2 fold 0을 seed 43으로 108스텝만 돌려 v12-H4 Kaggle 로그와 비교 | 약 6분 |
| S45 | Stage 2 seed 45, fold 0~4 (fold 하나 = 학습 약 16분 + OOF 추론 약 1분) | 약 85분 |

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v15/R6b/work`)

1. GPU 잡기: `GPUS="T4 T4 T4" bash analysis_v15/R6b_4b_seed3/colab/get_gpu.sh` — 잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠(queue.md에도).
2. 깨우기·받기 시작(VM마다 새로):
   `mkdir -p $S; REPO=$R S=$S nohup bash analysis_v15/R6b_4b_seed3/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
   `S=$S nohup bash analysis_v15/R6b_4b_seed3/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작: `REPO=$R S=$S VM_START=$VM_START bash analysis_v15/R6b_4b_seed3/colab/bootstrap.sh REF43,S45`
   - v9 Stage 1 md5(`8dc7e647…`)를 확인하고, 실행 사본 2개를 만들어 올림.
   - 정상 출력: 실행 사본 md5 2줄, `ok ntl_lora_v9_stage1.pt 8dc7e647…`, `daemon started`, `started chain REF43,S45 VM_START …`.
   - `STOP_H`는 2.9(기본, VM 시작 + 2.9시간 = GPU 승인 3시간 안). 더 크게 주지 않습니다.
4. 지켜볼 줄 (`out/v15/R6b/REF43.log`, `out/v15/R6b/S45.log`, `out/v15/R6b/vmlogs/chain.log`):
   - `T0 베이스 Qwen/Qwen3-4B-Base revision 906bfd4b…: safetensors 3개 sha256, config·tokenizer git blob 해시 같음`
   - `T3 Stage 1 가중치(입력): … md5 8dc7e647… (기대 8dc7e647…)`, `LoRA 층 72개, 학습 파라미터 6,256,658개`
   - REF43: `stage1 fold 0 BA: 0.56… (원 로그 0.5611)`, `R6b REF43 비교 | 배치 순서 해시 seed 42 036883cbd234 / seed 43 e9879d16e55b (원 로그 …) 같음 | …`,
     끝 `== R6b REF43 OK ==` 또는 `== R6b REF43 NEAR ==`(둘 다 통과)
   - S45: `== R6b START == v15r6b_s45 | stage2 seed 45 | …`, fold마다 `[stage2-fold<k>] 540/540 loss …`, `fold <k>: LoRA BA …`
   - 끝: `== R6b TRAIN DONE v15r6b_s45 ==`, 체인 끝 `== CHAIN DONE: {'REF43': 'DONE', 'S45': 'DONE'} ==`
   - **`== R6b REF43 FAIL ==` 또는 `== R6b FAIL ==`이 나오면 이어 하지 말고 세션을 종료하고 요청자(ctx_d97f8c44f26a)에게 알려 주세요.**
   - GPU 메모리 부족(`CUDA out of memory`)도 같습니다(4B 앞 18층, 마이크로 배치 4. v9·v12-H4에서 T4로 돌던 설정).
5. 이어 하기 (VM이 STOP_AT 전에 사라졌거나 `== R6b STOP ==` / `== CHAIN STOP`으로 멈췄을 때만):
   `out/v15/R6b/fetch.log`에 끝난 fold의 `fetched R6b__ntl_lora_v15r6b_s45_fold<k>.pt…` 줄이 있는지 확인한 뒤
   `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료, `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`, 새 VM에서 1~2를 다시 하고
   `REPO=$R S=$S VM_START=$VM_START STOP_H=<남은 승인 시간> bash analysis_v15/R6b_4b_seed3/colab/bootstrap.sh S45` (REF43은 다시 하지 않음).
   받아 둔 fold 가중치를 되돌려 놓으므로 끝난 fold는 OOF 추론만 다시 하고(약 1분씩) 남은 fold만 학습합니다.
   **GPU 승인은 합계 3시간입니다. 첫 VM에서 쓴 시간 + 남은 fold 수 × 18분 + 준비 15분이 3시간을 넘으면 새 VM을 잡지 말고 요청자에게 알려 주세요.**
   이어 할 때 `STOP_H`는 (3.0 − 첫 VM에서 쓴 시간 − 0.1)로 줍니다.
6. 산출물 (fetcher가 받음, `out/v15/R6b/`): `ntl_lora_v15r6b_s45_oof.npz`, `ntl_lora_v15r6b_s45_fold<0~4>.pt`(각 약 25MB),
   `REF43.log`, `S45.log`, `v15r6b_<군>_executed.ipynb`, `vmlogs/`, `fetch.log`.
7. 끝나면 fetch.log에 fold 가중치 5개가 모두 있는지, `ntl_lora_v15r6b_s45_oof.npz`가 받아졌는지 확인하고(VM 파일과 md5 대조)
   `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 종료. VM별 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.
