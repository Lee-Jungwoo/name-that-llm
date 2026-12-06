# 실험 v16-H4: Qwen3-14B 앞 27층(L27A) 둘째 시드 — v15-H11과 같고 seed만 1042

- 요청: S1 msg_d3884bed4a74 (12-06 18:5x). 준비: v15-H11 워커(ctx_7691d3040f35). H11이 끝나기 전, 결과를 보기 전에 씀.
- 실행물: `train_h4_run.py` = `make_h4_run.py`가 H11 `train_h11_run.py`(md5 2f914f626364e74131de4b05ae36c894)에서 만든 사본.
- 산출: `out/v16/H4/` (run_main/, oof.npz, h4_gpu_main.json, h8_fp16_check.npz). Colab 세션 `ntl-v16h4`.

## 1. 가설

같은 14B L27A 판독기를 시드만 바꿔 한 번 더 학습하고 두 시드의 로짓을 평균하면, E1 nested 앙상블에서 14B 자리가 더 많이 맞힙니다.
근거: H3m(8B L24) 두 시드 평균은 s42 하나보다 +0.0026이었습니다(analysis_v15/H3m_server/replace_mean2.log 대 replace.log).
14B에서도 크기가 비슷하다고 봅니다(추정). 이 값은 채택 문턱 +0.007보다 작습니다.
그래서 이 카드는 단독 채택용이 아닙니다. **Colab이 H11 다음에 비지 않게 하는 묶음 후보**입니다(S1).

## 2. 바꾸는 것 (H11 대비 하나)

| 항목 | H11 | v16-H4 |
|---|---|---|
| `seed` | 42 | **1042** |
| `lora_stage2_seed`, `lora_stage2_seeds` | 42, [42] | **1042, [1042]** |
| tag·경로 | v15h11, out/v15/H11, h11_gpu_main.json | v16h4, out/v16/H4, h4_gpu_main.json |

`seed`는 다음을 정합니다.
- `np.random.seed`와 `torch.manual_seed`. 그래서 LoRA A와 머리의 초기값이 바뀝니다.
- Stage 1 배치 순서: `make_batches(seed + epoch)`.
- 탐침의 측정 배치(seed + 1000). 후보를 고르는 규칙은 같습니다.

Stage 2 시드는 Stage 2의 배치 순서와 dropout을 정합니다.

다음은 seed와 상관없이 H11과 같습니다.
- **fold 분할**: `analysis_v4/oof_v4.npz` fold.
- **Stage 1 데이터**: 풀 전체 230,950행, 행 md5 58d29eed….
- **학습 설정**: 구조 L27A, lr 1e-4, warmup 10%, Stage 2, 예산 9.0시간.
- **곡선**: 기록만 합니다. 발산 멈춤 규칙(NaN·inf, 두 점 연속 오름, 50% > 25%)도 같습니다.
- **fp16 점검**.

## 3. 판정 (결과 전에 정함)

- **V1 기록**:
  - H4 단독 OOF BA (ntl_eval replace, lora 자리).
  - 14B 두 시드 평균 `(H11 oof + H4 oof)/2`의 단독 BA와 replace Δ.
- **V2 E1 nested**: `run_e1.sh one`으로 X 없음과 clean3 X 두 가지를 봅니다. 구성원은 4B + H3m2 (+H9) + **14B 두 시드 평균**입니다(같은 가중, 한 구성원).
- **V3 pair_diff**: V2에서 14B 자리를 **H11 s42 하나**로 둔 같은 구성과 비교합니다.
  - Δ > 0이고 95% CI 아래 > 0이면, 14B 자리를 두 시드 평균으로 바꿉니다(묶음).
  - 그렇지 않으면 H11 하나를 씁니다.
  - +0.007 문턱은 단독 채택용이므로 여기서는 묶음 판정만 합니다.
- **멈춤·거둠**:
  - H11이 발산 멈춤(CURVE STOP)으로 끝나면 S4 요청을 거둡니다(S1).
  - H4 자신이 발산 멈춤이면 결과를 적고 끝냅니다.

## 4. GPU·시간

- **A100만 씁니다.** 27층 bf16 가중치만 약 18GiB이고, 이어 하는 VM이 probe.json의 배치와 checkpointing을 그대로 씁니다.
- **H11 VM 1 실측**:
  - 탐침 P3(8 × 1, checkpointing 켬)은 0.751초/스텝이고 22.31GiB였습니다.
  - 실제 학습은 3,462스텝 50.9분, 0.882초/스텝(탐침의 1.17배)이었습니다.
- **예상**:
  - Stage 1: 28,869스텝 × 0.882초 = 7.07시간.
  - Stage 2: 0.56 × 1.17 = 0.66시간.
  - 예측: 약 0.1시간.
  - 합: 약 7.8시간.
  - VM 준비(베이스 받기 3분, 올리기, 되돌리기)와 VM 끝의 버림 몫을 더하면 **GPU 합 약 9시간**입니다(추정). 한도는 H11과 같은 **12시간**입니다(코드 한도 11.0h). S1 msg_078e1868a621로 H11을 올린 것을 그대로 따르며, 모든 VM에서 bootstrap에 `NTL_CFG='{"main_budget_h": 11.0}'`를 줍니다. 코드는 그대로입니다.
- **같은 VM 잇기(R7)**:
  - H11이 A100 VM에서 끝나고, 그 VM의 남은 시간(VM_START + 3.7h − 지금)이 1.0시간 이상이면, 세션을 놓지 않고 H4를 시작합니다.
  - 그 전에 `colab/vm_handover.py`로 앞 실험의 /content/out·run·dl을 `*_prev_<시각>`으로 옮깁니다(지우지 않음).
  - 14B 베이스가 이미 확인된 VM이면 다시 받지 않습니다(`.h6c_sha_ok`).

## 5. Kaggle 추론 비용 (주의)

- H11 설계 10장 추정: 14B L27A fp16을 두 장 T4에 나누면 0.38초/행·fold이고, test 6,000행 × 5 fold로 약 3.1시간입니다.
- 두 시드면 fold 모델이 10개라 **약 6.2시간**입니다. (b′)의 나머지 2.8시간을 더하면 **약 9.0시간**으로, Kaggle 9시간 한도에 닿습니다(추정).
- 그래서 제출에 두 시드를 다 넣으려면 다음 중 하나가 필요합니다.
  - v16-H2(14B T4 추론 실측)가 더 빠르게 나옴.
  - 시드마다 fold 일부만 씀. 이 경우 OOF로 미리 볼 수 없으므로 따로 정합니다.
- 판정 V3 Δ와 함께 이 비용을 적어 S1이 정하게 합니다.

## 6. CPU smoke (seed 경로만, `smoke_cpu.py`, `run_smoke.sh`)

- 작은 40층 Qwen3로 한 번 끝까지 돌립니다: Stage 1 8스텝 → Stage 2 fold 0~4 s1042 → 합치기 → fp16 점검 → `== H8 MAIN GPU DONE ==`.
- 확인하는 것:
  - 시작 줄과 gpu json에 seed 1042, Stage 2 시드 [1042], tag v16h4가 찍힘.
  - Stage 1 배치 순서 해시가 H11 smoke(seed 42, 같은 64행)의 5bfee905cb21과 다름.
  - fold 가중치와 조각 이름이 `_s1042`이고, 조각 seed가 1042임.
  - OOF fold = oof_v4 fold, fp16 점검 줄.
- 나머지 경로(27층 T2, 발산 멈춤 4경우, 예산 멈춤)는 H11 smoke(e123419, 통과)와 같은 코드입니다.

## 7. 외부 가중치

Qwen/Qwen3-14B-Base 공식 원본(revision 0b0bd373, sha256 확인)만 씁니다. 처음부터 우리 데이터로 LoRA를 학습합니다. 남이 학습한 가중치와 어댑터는 없고, H11 체크포인트도 초기값으로 쓰지 않습니다.

## 8. 지우기

판정 입력이 생긴 뒤 Stage 1 체크포인트(`ntl_lora_v16h4_stage1_ckpt.pt`), `out/v16/H4/.tmp`, smoke 산출을 지웁니다. S4가 끝난 뒤 work/도 지웁니다.
남기는 것: 최종 가중치, OOF, 로짓 npz, 로그, 곡선.
