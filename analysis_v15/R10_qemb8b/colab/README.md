# v15-R10 Colab 실행 절차 (S4용)

v15-R3 colab 도구를 복사해 고친 것입니다(체크포인트 되돌리기는 v14-H48 방식). 세션 이름 `ntl-v15r10`, 결과는 `out/v15/R10/`.
`out/v12/`, `data/`에는 쓰지 않습니다(Open Pool과 v12-H6 probe.json은 읽기만).
`pgv4-*` 세션은 건드리지 않습니다. 자리가 없으면 기다립니다(Kaggle로 옮기지 않음).

## 하는 일 (VM 2개, GPU 합 약 6.6시간. 승인 6.5시간, **7.0시간을 넘기지 않음**)

| 군 | 하는 일 | 예상 |
|---|---|---|
| (준비) | 베이스 `Qwen/Qwen3-Embedding-8B`(공식 원본, revision 1d8ad4ca, 약 15.1GB)를 VM에서 받고 sha256 확인 | VM마다 약 10~15분 |
| S1 | Stage 1: Open Pool 표본 44,984행 1 epoch, 5,623스텝. 10%마다 fold 0 검증(1.5분). 체크포인트 30분마다 | 약 326분 (VM 1에서 약 3,430스텝, VM 2에서 나머지) |
| S2 | Stage 2 fold 0만 (540스텝 약 29분 + OOF 3분) | 약 34분 (VM 2) |

VM 1은 S1이 `== R10 STAGE1 STOP ==`으로 멈추는 것이 **정상**입니다(시간 예산 = VM 시작 + 3.7시간 − 10분). VM 2가 체크포인트에서 이어 합니다.

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v15/R10/work`)

1. GPU 잡기: `GPUS="T4 T4 T4" bash analysis_v15/R10_qemb8b/colab/get_gpu.sh` — 잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠(queue.md에도).
2. 받기·깨우기 시작(VM마다 새로):
   `REPO=$R S=$S nohup bash analysis_v15/R10_qemb8b/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
   `S=$S nohup bash analysis_v15/R10_qemb8b/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작: `REPO=$R S=$S VM_START=$VM_START bash analysis_v15/R10_qemb8b/colab/bootstrap.sh S1,S2` (VM 1: `STOP_H` 기본 3.7)
   - 정상 출력: `ok probe.json 5139f6ab…`, `ok ntl_open_pool.parquet 10d1c13b…`(110MB, 조각 3개), `daemon started`, `started chain S1,S2 VM_START …`.
4. 지켜볼 줄 (`out/v15/R10/S1.log`, `out/v15/R10/vmlogs/chain.log`):
   - `T0 베이스 Qwen/Qwen3-Embedding-8B revision 1d8ad4ca…: safetensors 4개 sha256, config·tokenizer md5 같음`
   - `T5 train 2,699행 토큰 id 해시 df92b14a… (기대 df92b14a…`, `T3 Stage 1 표본 44,984행, 지문 md5 목록의 md5 2641cee4… (기대 44,984행 2641cee4…`, `T5 Stage 1 표본 토큰 id 해시 b9f8cf0d… (기대 b9f8cf0d…) | echo 뒤 최대 769토큰`
   - `== R10 STAGE1 START == v15r10_qemb8b | Stage 1 5623 스텝 | …`
   - `T2 백본 config: hidden_size 4096 / num_hidden_layers 36 / 남긴 층 18 / LoRA 층 72`, `T2b 읽은 가중치: trunk 파라미터 … 표본 8개 값 비교: 다름 0개`
   - `[stage1] 첫 갱신 LoRA B grad norm … | 마이크로 배치 1 x 누적 8`, 112스텝마다 `[stage1] <k>/5623 loss …`, 562스텝마다 `[stage1-val] … BA …`, 30분마다 `[stage1] 체크포인트 저장: …`
   - VM 1 끝: `[stage1] 시간 예산 도달, <k>/5623 스텝에서 중단` → `[stage1] 체크포인트 저장: <k>/5623` → `== R10 STAGE1 STOP == 체크포인트 <k>/5623 스텝에서 멈춤` → chain.log `== CHAIN STOP: {'S1': 'STOP'} ==`
   - **`== R10 FAIL ==`, `CUDA out of memory`, T0·T2b·T3·T5·T6의 AssertionError가 나오면 이어 하지 말고 세션을 종료하고 요청자(ctx_1b6cecf75e58)에게 알려 주세요.** (GPU 최대 약 12.1GiB 예상: v12-H6 같은 구조 실측)
5. VM 1 → VM 2 (S1이 STOP으로 멈췄을 때, 또는 VM이 일찍 사라졌을 때):
   - `out/v15/R10/fetch.log`에 마지막 `fetched R10__ntl_lora_v15r10_qemb8b_stage1_ckpt.pt.<mtime>` 줄이 있는지 보고, 받아 둔 체크포인트의 스텝을 확인:
     `out/v11/H4/smoke/venv/bin/python -c "import torch; c = torch.load('out/v15/R10/ntl_lora_v15r10_qemb8b_stage1_ckpt.pt', map_location='cpu', weights_only=False); print(c['step'], '/', c['n_steps'])"`
     STOP으로 멈췄으면 이 스텝이 `== R10 STAGE1 STOP == 체크포인트 <k>/5623`의 k와 같아야 합니다(다르면 1분 더 기다려 fetcher가 받게 함).
   - `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료(종료 시각을 적어 VM 1 GPU 시간 계산), `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`.
   - 새 VM에서 1~2를 다시 하고, **`STOP_H`를 (7.0 − VM 1 GPU 시간 − 0.05)와 3.7 중 작은 값**으로(VM 1이 3.7시간이면 3.25):
     `REPO=$R S=$S VM_START=$VM_START STOP_H=3.25 bash analysis_v15/R10_qemb8b/colab/bootstrap.sh S1,S2`
     bootstrap이 앞 VM의 로그를 `out/v15/R10/vmlogs/*_vm1.*`로 옮기고, 체크포인트(`체크포인트 <k> / 5623 스텝 …` 줄)와 검증 점 jsonl을 VM에 되돌려 놓습니다.
   - VM 2의 S1.log: `이어 할 체크포인트: <k>/5623 스텝`, `[stage1] 체크포인트에서 이어 하기: <k>/5623 스텝` → `[stage1] 완료: 5623스텝` → `stage1 fold 0 BA: …` → `== R10 STAGE1 DONE ==`
   - S2.log: `T6 Stage 2 fold 0 첫 epoch 배치 순서 해시(seed 42, 마이크로 배치 1) 57470f0cb9dc (기대 57470f0cb9dc` → `== R10 STAGE2 START ==` → `[stage2-fold0] 540/540 loss …` → `fold 0: LoRA BA …` → `== R10 STAGE2 DONE ==` → chain.log `== CHAIN DONE: {'S1': 'DONE', 'S2': 'DONE'} ==`
   - VM 2가 `== CHAIN STOP`(S1 STOP, S2 SKIPPED·STOP)으로 끝나면 **새 VM을 잡지 말고** 요청자에게 알려 주세요(GPU 합 7.0시간을 넘게 됨. 요청자가 S1에 결정 요청).
6. 산출물 (fetcher가 받음, `out/v15/R10/`): `ntl_lora_v15r10_qemb8b_stage1_ckpt.pt`(약 100MB), `…_stage1.pt`(33MB), `…_stage1_val.jsonl`, `…_fold0.pt`(33MB), `…_oof_fold0.npz`,
   `S1.log`, `S2.log`, `v15r10_<군>_executed.ipynb`, `vmlogs/`, `fetch.log`.
7. 끝나면 fetch.log에 `…_stage1.pt`와 `…_fold0.pt`가 있고 `…_oof_fold0.npz`, `…_stage1_val.jsonl`이 받아졌는지 확인하고
   `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 종료. VM별 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.

같은 VM에서 bootstrap을 다시 돌리면(올리기 실패 등) 그때까지의 로그가 `vmlogs/*_vm<N>.*`로 한 번 더 옮겨집니다(번호만 하나 밀림, 해는 없음).
