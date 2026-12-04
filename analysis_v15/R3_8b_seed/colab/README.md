# v15-R3 Colab 실행 절차 (S4용)

v14-H48 colab 도구를 복사해 고친 것입니다. 세션 이름 `ntl-v15r3`, 결과는 `out/v15/R3/`.
`out/v12/`, `data/`에는 쓰지 않습니다(v12-H6 Stage 1 가중치와 probe.json은 읽기만).
Colab GPU 세션은 계정당 하나입니다. `pgv4-*` 세션은 건드리지 않습니다. 자리가 없으면 기다립니다(Kaggle로 옮기지 않음).

## 하는 일 (약 3.1시간, VM 1개. VM이 일찍 사라지면 VM 2에서 남은 fold만)

| 군 | 하는 일 | 예상 |
|---|---|---|
| (준비) | 베이스 `Qwen/Qwen3-8B-Base`(revision 49e3418f, 약 16GB)를 VM에서 받고 sha256 확인 | 약 10~15분 |
| REF42 | Stage 2 fold 0을 seed 42로 108스텝만 돌려 원 로그(Kaggle K2)와 비교 | 약 8분 |
| S1042 | Stage 2 seed 1042, fold 0~4 (fold 하나 = 학습 약 29.5분 + OOF 추론 약 2.7분) | 약 161분 |

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v15/R3/work`)

1. GPU 잡기: `GPUS="T4 T4 T4" bash analysis_v15/R3_8b_seed/colab/get_gpu.sh` — 잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠(queue.md에도).
2. 깨우기·받기 시작(VM마다 새로):
   `REPO=$R S=$S nohup bash analysis_v15/R3_8b_seed/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
   `S=$S nohup bash analysis_v15/R3_8b_seed/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작: `REPO=$R S=$S VM_START=$VM_START bash analysis_v15/R3_8b_seed/colab/bootstrap.sh REF42,S1042`
   - v12-H6 Stage 1 md5(`07c0e300…`)와 probe.json md5(`5139f6ab…`)를 확인하고, 실행 사본 2개를 만들어 올림.
   - 정상 출력: `ok ntl_lora_v12h6_8b_stage1.pt 07c0e300…`, `ok probe.json 5139f6ab…`, `daemon started`, `started chain REF42,S1042 VM_START …`.
   - `STOP_H`는 3.7(기본, VM 시작 + 3.7시간). 더 크게 주지 않습니다.
4. 지켜볼 줄 (`out/v15/R3/REF42.log`, `out/v15/R3/S1042.log`, `out/v15/R3/vmlogs/chain.log`):
   - `T0 베이스 Qwen/Qwen3-8B-Base revision 49e3418f…: safetensors 5개 sha256, config·tokenizer md5 같음`
   - `T3 Stage 1 가중치(입력): … md5 07c0e300… (기대 07c0e300…)`, `T2 백본 config: hidden_size 4096 / num_hidden_layers 36 / 남긴 층 18 / LoRA 층 72`
   - `탐침 결과를 씁니다(…probe.json): P2 마이크로 배치 1 x 누적 8, checkpointing False`
   - REF42: `R3 REF42 비교 | 배치 순서 해시 57470f0cb9dc (원 로그 57470f0cb9dc) 같음 | …`, 끝 `== R3 REF42 OK ==` 또는 `== R3 REF42 NEAR ==`(둘 다 통과)
   - S1042: `== R3 START == v15r3_s1042 | stage2 seed 1042 | …`, fold마다 `[stage2-fold<k>] 540/540 loss …`, `fold <k>: LoRA BA …`
   - 끝: `== R3 TRAIN DONE v15r3_s1042 ==`, 체인 끝 `== CHAIN DONE: {'REF42': 'DONE', 'S1042': 'DONE'} ==`
   - **`== R3 REF42 FAIL ==` 또는 `== R3 FAIL ==`이 나오면 이어 하지 말고 세션을 종료하고 요청자(ctx_8e32f111c999)에게 알려 주세요.**
   - GPU 메모리 부족(`CUDA out of memory`)도 같습니다(v12-H6 Kaggle T4에서 최대 12.1GiB였음).
5. 이어 하기 (VM이 STOP_AT 전에 사라졌거나 `== R3 STOP ==` / `== CHAIN STOP`으로 멈췄을 때만):
   `out/v15/R3/fetch.log`에 끝난 fold의 `fetched R3__ntl_lora_v15r3_s1042_fold<k>.pt…` 줄이 있는지 확인한 뒤
   `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료, `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`, 새 VM에서 1~2를 다시 하고
   `REPO=$R S=$S VM_START=$VM_START bash analysis_v15/R3_8b_seed/colab/bootstrap.sh S1042` (REF42는 다시 하지 않음).
   받아 둔 fold 가중치를 되돌려 놓으므로 끝난 fold는 OOF 추론만 다시 하고(약 2.7분씩) 남은 fold만 학습합니다.
   **GPU 합계가 6시간을 넘을 것 같으면 새 VM을 잡지 말고 요청자에게 알려 주세요.**
6. 산출물 (fetcher가 받음, `out/v15/R3/`): `ntl_lora_v15r3_s1042_oof.npz`, `ntl_lora_v15r3_s1042_oof_fold<0~4>.npz`,
   `ntl_lora_v15r3_s1042_fold<0~4>.pt`(각 약 33MB), `REF42.log`, `S1042.log`, `v15r3_<군>_executed.ipynb`, `vmlogs/`, `fetch.log`.
7. 끝나면 fetch.log에 fold 가중치 5개가 모두 있는지, `ntl_lora_v15r3_s1042_oof.npz`가 받아졌는지 확인하고
   `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 종료.
