# v15-R9b Colab 실행 절차 (S4용)

v15-R3 colab 도구를 복사해 고친 것입니다. 세션 이름 `ntl-v15r9b`, 결과는 `out/v15/R9b/`. `out/v15/H3/`, `data/`에는 쓰지 않습니다(H3m Stage 1 가중치·probe.json은 읽기만).
`pgv4-*` 세션은 건드리지 않습니다. **R14 뒤 순차.** GPU는 A100 → L4 → T4 순서(사용자 결정 12-06), GPU 합 **6시간 안**.

## 하는 일

| 단계 | 하는 일 | 예상 (추정) |
|---|---|---|
| 준비 | 베이스 `Qwen/Qwen3-8B-Base`(revision 49e3418f, 약 16GB)를 VM에서 받고 sha256 확인, bitsandbytes 설치 | 약 10~15분 |
| REF | 학습 프로세스가 먼저 seed 42 fold 0을 108스텝만 돌려 PC 로그와 비교 | A100 약 2분, L4 약 4분, T4 약 7분 |
| SEEDS | seed 2042 → 3042 → 4042, 시드마다 fold 0~4 (15 fold) | fold 하나 A100 약 8~11분, L4 약 18~22분, T4 약 30~39분 |

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v15/R9b/work`)

1. GPU 잡기: `S=$S GPUS="A100 A100 L4 L4 T4 T4" bash analysis_v15/R9b_h3m_seed3/colab/get_gpu.sh` — 시도마다 출력 원문이 `$S/logs/gpu_tries.log`에 남습니다(거절 문구 기록).
   잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠(queue.md에도, GPU 종류도).
2. 받기·깨우기(VM마다 새로):
   `REPO=$R S=$S nohup bash analysis_v15/R9b_h3m_seed3/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
   `S=$S nohup bash analysis_v15/R9b_h3m_seed3/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작: `REPO=$R S=$S VM_START=$VM_START bash analysis_v15/R9b_h3m_seed3/colab/bootstrap.sh REF,SEEDS` (약 3분)
   정상 출력: `ok ntl_lora_v15h3_stage1.pt 9087ff0e…`, `ok probe.json 6f79b94b…`, `ok ntl_lora_v15h3_stage1_val.jsonl …`, `daemon started`, `started chain REF,SEEDS VM_START …`.
4. 지켜볼 줄 (`out/v15/R9b/vmlogs/chain.log`, `out/v15/R9b/SEEDS.log`):
   - `베이스: 종료 코드 0 | T0 베이스 … sha256, config·tokenizer md5 같음`, `판: bitsandbytes …`
   - `R9b 정밀도: GPU … -> autocast torch.bfloat16`(A100·L4) 또는 `torch.float16`(T4)
   - `T3b Stage 1 가중치(입력) … md5 9087ff0e… (기대 9087ff0e…)`, `T2 백본 config: … -> True`
   - `R9b REF 비교 | 배치 순서 해시 0738e837231b (PC 로그 0738e837231b) 같음 | …` → `== R9b REF OK ==` 또는 `== R9b REF NEAR ==` (둘 다 통과)
   - `R9b 시간 예상 | …초/스텝 -> fold 하나 약 …분 … | 남은 것을 다 하면 GPU 합 약 …시간`
   - fold마다 `stage2-fold<k>-s<seed>: fold <k> 단독 BA …`, 시드마다 `R9b seed <seed> 합친 OOF BA …`
   - 끝: `== R9b TRAIN DONE ==`, chain.log `== CHAIN DONE: {'BASE': 'DONE', 'SEEDS': 'DONE'} ==`
   - **`== R9b REF FAIL ==`, `== R9b FAIL ==`, `== R9b BASE FAIL ==`, `CUDA out of memory`가 나오면 이어 하지 말고 세션을 종료하고 요청자(ctx_feb888ad0288)에게 알려 주세요.**
5. 이어 하기 (`== R9b STOP ==` / `== CHAIN STOP: {… 'SEEDS': 'STOP'}`, 또는 VM이 STOP_AT 전에 사라졌을 때만):
   - GPU 합(앞 VM들의 VM_START ~ 세션 종료) T를 셉니다. **6.0 − T < 0.35 + fold 하나(REF 시간 예상 줄의 분)이면 새 VM을 잡지 말고 요청자에게 알려 주세요**(끝난 시드로 평가합니다).
   - `out/v15/R9b/fetch.log`에 끝난 fold의 `fetched R9b__ntl_lora_v15h3_fold<k>_s<seed>.pt…`가 있는지 확인,
     `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료, `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`, 새 VM에서 1~2 뒤
     `REPO=$R S=$S VM_START=<새 값> STOP_H=<min(3.7, 6.0 − T − 0.1)> bash analysis_v15/R9b_h3m_seed3/colab/bootstrap.sh SEEDS` (REF는 다시 하지 않음).
     받아 둔 fold 가중치·조각을 되돌려 놓으므로 끝난 fold는 다시 학습하지 않습니다.
6. 산출물 (fetcher가 받음, `out/v15/R9b/`): `ntl_lora_v15r9b_s<2042|3042|4042>_oof.npz`, `ntl_lora_v15h3_oof_fold<k>_s<seed>.npz`,
   `ntl_lora_v15h3_fold<k>_s<seed>.pt`(각 약 33MB, 15개), `SEEDS.log`, `r9b_gpu.json`, `vmlogs/`, `fetch.log`.
7. 끝나면 fetch.log에 fold 가중치 15개(또는 끝난 것 전부)가 있는지, 시드별 합친 OOF가 받아졌는지 확인하고
   `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 종료. VM별 GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.
