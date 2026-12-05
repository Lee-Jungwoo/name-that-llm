# 재는 일 v15-R15 Colab 실행 절차 (S4용)

v15-R9b colab 도구를 복사해 고친 것입니다(학습 대신 추론). 세션 이름 `ntl-v15r15`, 결과는 `out/v15/R15/`. `out/v15/H3/`, `data/`에는 쓰지 않습니다(어댑터는 읽기만).
`pgv4-*` 세션은 건드리지 않습니다. GPU는 A100 → L4 → T4 순서(사용자 결정 12-06). **VM 1개, GPU 3시간 안**(VM 안 멈춤 STOP_H 2.9).

## 하는 일

| 단계 | 하는 일 | 예상 (추정) |
|---|---|---|
| 준비 | bitsandbytes 0.50.2 설치, 베이스 `Qwen/Qwen3-8B-Base`(revision 49e3418f, 약 16GB) 받기·sha256, 판독기(nf4, 계산 bf16) 올리기 | 약 10~15분 |
| 추론 | H3m fold 모델 10개(시드 42·1042 × fold 0~4)마다 검증 행 540 + 대리 행(최대 6,295) | A100 약 0.6~1.0시간, L4 약 1.1~1.9시간, T4는 표본을 줄이거나 대리를 끔(자동) |

## 순서 (저장소 루트에서, `R=$PWD`, `S=$R/out/v15/R15/work`)

0. `.venv/bin/python -I analysis_v15/R15_h3m_proxy/make_inputs.py` 는 요청자가 이미 돌렸습니다(`out/v15/R15/inputs/`). 다시 돌리지 않아도 됩니다.
1. GPU 잡기: `S=$S GPUS="A100 A100 L4 L4 T4 T4" bash analysis_v15/R15_h3m_proxy/colab/get_gpu.sh` — 시도마다 출력 원문이 `$S/logs/gpu_tries.log`에 남습니다(거절 문구 기록).
   잡힌 시각을 `VM_START=$(date +%s)`로 적어 둠(queue.md에도, GPU 종류도).
2. 받기·깨우기:
   `REPO=$R S=$S nohup bash analysis_v15/R15_h3m_proxy/colab/fetcher.sh > $S/fetcher.out 2>&1 &`
   `S=$S nohup bash analysis_v15/R15_h3m_proxy/colab/pinger.sh > /dev/null 2>&1 &`
3. 올리고 시작: `REPO=$R S=$S VM_START=$VM_START bash analysis_v15/R15_h3m_proxy/colab/bootstrap.sh` (약 5분, 어댑터 10개 × 33MB)
   정상 출력: `ok train_h3.py a5b905e5…`, `ok r15_inputs.parquet dee22491…`, `ok r15_pc_ref.npz aad2fea0…`, `ok ntl_lora_v15h3_fold0_s42.pt 6b296ced…` … (10개), `daemon started`, `started chain VM_START …`.
4. 지켜볼 줄 (`out/v15/R15/vmlogs/chain.log`, `out/v15/R15/R15.log`):
   - `판: bitsandbytes …`, `베이스: 종료 코드 0 | T0 베이스 … sha256 …`
   - `[R15 …] 판독기 올림 … autocast torch.bfloat16`, `nf4 확인: Linear4bit 126개, quant_type nf4, 계산 dtype torch.bfloat16`
   - fold 모델마다 `s<seed> fold <k>: … PC OOF와 1순위 일치 0.9xxx …`, 첫 모델 뒤 `대리 표본 정하기: … -> B|B1|H41|대리 끔`
   - 끝: `== R15 INFER DONE ==`, chain.log `== CHAIN DONE: {'BASE': 'DONE', 'INFER': 'DONE'} ==`
   - **`== R15 FAIL ==`, `== R15 BASE FAIL ==`, `CUDA out of memory`가 나오면 이어 하지 말고 세션을 종료하고 요청자(ctx_6bc7b39be99f)에게 알려 주세요.**
   - `R15 RECHECK LOW`는 실패가 아닙니다(그 뒤는 검증 행만 하고 끝까지 갑니다).
5. 이어 하기 (`== R15 STOP ==`, 또는 VM이 일찍 사라졌을 때만): 앞 VM의 GPU 시간 T(VM_START ~ 세션 종료)에 대해 **3.0 − T < 0.5이면 새 VM을 잡지 말고 요청자에게 알려 주세요.**
   잡을 때는 `touch $S/run/STOP_FETCH $S/run/STOP_PING`, 세션 종료, `rm -f $S/run/STOP_FETCH $S/run/STOP_PING`, 새 VM에서 1~2 뒤
   `REPO=$R S=$S VM_START=<새 값> STOP_H=<min(2.9, 3.0 − T − 0.1)> bash analysis_v15/R15_h3m_proxy/colab/bootstrap.sh` (받아 둔 r15_s*_f*.npz·r15_plan.json을 되돌려 놓으므로 끝난 fold 모델은 다시 하지 않음).
6. 끝나면 `out/v15/R15/`에 `r15_s{42,1042}_f{0..4}.npz` 10개, `r15_plan.json`, `r15_run.json`, `R15.log`가 받아졌는지 확인하고
   `touch $S/run/STOP_FETCH $S/run/STOP_PING` 뒤 세션 종료. GPU 종류와 GPU 시간(VM_START ~ 세션 종료)을 알려 주세요.
