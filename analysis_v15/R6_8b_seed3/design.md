# 재는 일 v15-R6 설계: 8B 예산 A LoRA Stage 2 셋째 시드 (seed 2042)

T1 세션 "재는 일 v15-R6" (dispatch ctx_d5861f16115e, 상위 S1 ctx_e33261833b1a). 2026-12-05 작성.
이 문서는 결과 로그보다 먼저 커밋합니다. 결과가 나온 뒤 아래 기준을 바꾸지 않습니다. 제출은 없습니다. 판정은 S1이 합니다.

## 1. 무엇을 재나

한 줄: 묶음 B3(8B 예산 A 넷째 분기 + H22 X 슬롯)에서 **8B가 내는 몫이 Stage 2 시드 운인지**를 셋째 시드로 잽니다.

| 항목 | 값 |
|---|---|
| 근거 숫자 (단독 더하기, nested) | seed 42 SK Δ +0.0063 [−0.0007, +0.0134], fold 5/5. seed 1042(R3) +0.0000 [−0.0059, +0.0059], fold 2/5. 두 시드가 갈립니다 |
| 근거 숫자 (B3, X 슬롯 네 시드) | 8B 두 시드 평균 + X4: SK Δ +0.0093 [+0.0004, +0.0196], 경로 +0.0067 [+0.0008, +0.0133]. 같은 자리 4B 두 시드 대조 + X4: +0.0067 [+0.0011, +0.0126] (`analysis_v15/B3_bundle/README.md`) |
| 빈칸 | B3 − 대조의 점 추정 차 약 +0.0026은 짝 비교를 하지 않은 값이고, 8B 시드는 둘뿐입니다 |
| 바꾸는 요소 (하나) | Stage 2 seed 1042 → **2042** (`lora_stage2_seed`: Stage 2의 배치 순서와 dropout 난수) |
| 그대로인 것 | 베이스, Stage 1 어댑터, fold 분할(`CFG["seed"]` 42), Stage 2 설정(2 epoch, lr 5e-5, 헤드 lr 5배, 마이크로 배치 1 × 누적 8, fp16), 풀링·입력(echo), 코드(R3 복사) |
| 쓰임 | B3k 제출의 LB가 "차이 없음" 띠 안으로 나올 때, 최종 선택을 OOF로 정하는 근거 |

## 2. 외부 가중치

외부 가중치: Qwen/Qwen3-8B-Base(공식 원본) + 우리 Stage 1 out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1.pt

| 칸 | 값 |
|---|---|
| 베이스 사전학습 모델 | `Qwen/Qwen3-8B-Base` (Qwen 공식 원본, Hugging Face revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`). VM에서 받고 safetensors 5개의 sha256을 `out/v15/H3/s2_feas.json` 값과 비교합니다(다르면 멈춤) |
| 우리 가중치 | Stage 1 어댑터 `out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1.pt` (md5 `07c0e300e5f1c48de18001b83bbb1ebe`), 탐침 결과 `out/v12/H6/stage1/probe.json` (md5 `5139f6ab6583592ec85252278bc67b74`). 읽기만 합니다 |
| 남이 학습한 가중치 | 없음 |

## 3. 데이터·예산

| 항목 | 값 |
|---|---|
| 데이터 | 대회 train 2,699행(프롬프트 150개). fold는 `analysis_v4/oof_v4.npz`의 `fold`(커널 분할) |
| 학습 | Stage 2만. fold 0~4, fold마다 540스텝 |
| 만들지 않는 것 | 전체 학습 모델(full)과 test 로짓 (`lora_test="folds"`. 원 코드가 fold마다 견본 test 3행을 추론해 넣는 값은 쓰지 않습니다) |
| 저장 | fold 가중치 5개(각 약 33MB), fold별 OOF 조각 5개, 합친 OOF `out/v15/R6/ntl_lora_v15r6_s2042_oof.npz` |
| 같은 예산 비교 대상 | seed 42(`out/v12/H6/stage2/`, 단독 OOF BA 0.5834)와 seed 1042(`out/v15/R3/`, 0.5738). 예산이 같으므로 대조군을 새로 학습하지 않습니다. B3의 대조는 4B 두 시드 평균 `out/v15/B3/ctl_4b_savg_oof.npz`(S1이 만든 것) |

## 4. 코드

`analysis_v15/R3_8b_seed/`를 복사했습니다. R3 원본은 고치지 않았습니다.

| 파일 | 내용 |
|---|---|
| `make_r6_run.py`, `colab/`, `smoke_cpu.py`, `run_smoke.sh`, `avg_seeds.py` | R3 파일에 글자 치환만 한 것: `1042` → `2042`, `R3`·`r3` → `R6`·`r6`(태그 `v15r6_s2042`, 세션 `ntl-v15r6`, 경로 `out/v15/R6/`), 폴더·스크립트 이름, 요청자 id. 그 밖에 손으로 고친 곳은 `make_r6_run.py` 설명 한 줄과 `colab/README.md` 네 줄(승인 시간 4시간 등)입니다 |
| `avg3.py` | 여러 시드 OOF 로짓의 단순 평균(R3 `avg_seeds.py`를 N개로 넓힘). 점검: 두 시드를 넣으면 R3 `s_avg`와 배열이 같음 |
| `pair2.py` | `--save` npz 두 개의 짝 차이. `analysis_v15/B3_bundle/pair.py`와 같은 계산(공용 도구의 `Base.delta`, `wba`)이고, 파일 이름을 인자로 받게만 했습니다. `pair.py`는 파일 이름 여섯 개가 고정이고 S1의 파일이라 고치지 않았습니다. 점검: B3 저장분으로 `pair.log`의 "8bx − c4x +0.0056 [−0.0030, +0.0141] P 0.914 fold 4/5 고침 73 / 망침 58"이 그대로 나옴(12-05 확인) |
| `seed_stats.py` | 시드별 평가 로그에서 값을 읽어 평균과 표본 SD(n−1)를 냅니다 |
| `run_eval.sh` | 6절의 평가 전체 |

### seed만 바뀌었는지 (12-05, GPU 실행 전)

R3와 R6의 실행 사본을 같은 학습 노트북에서 만들어 비교했습니다.

| 비교 | 결과 |
|---|---|
| R3 사본 md5 | REF42 `de185af7…`, S1042 `d98ed157…` = R3 result.md에 적힌 실제 실행 사본과 같음 |
| S1042 사본 ↔ S2042 사본 | 다른 줄 32개. 이름(R3·r3·S1042·s1042)을 지우고 비교하면 **3줄**만 남고, 셋 다 `lora_stage2_seed` 1042 → 2042입니다(`_CFGX`, 시작 셀 assert, 메타데이터) |
| REF42 사본 ↔ REF42 사본 | 이름 말고 다른 줄 없음(seed 42 그대로) |
| 학습 노트북 원문 | fold 2,699자리 줄에 우연히 "1042"가 들어 있습니다. 그 줄은 두 사본에서 같습니다(치환은 스크립트에만 했고 노트북 원문은 건드리지 않음) |

R6 사본 md5: REF42 `b004ed2e07806d808163bcb2803834dc`, S2042 `ba0a27a6af887d22f0452200eeab37c4`.

## 5. 점검과 실행

### 5.1 CPU smoke

R3 smoke를 그대로 씁니다(작은 가짜 Qwen3, 약 9분, expq `v15_r6_smoke_cpu`). 보는 것은 R3 design 5.1(개정판)과 같습니다: 멈춤·이어 하기, 산출물 모양, 실행 seed 2042의 배치 순서 해시가 seed 42 해시와 다름, Stage 1 md5 확인, REF42 비교 규칙. R3에서는 45개가 통과했습니다. 통과한 뒤 Colab을 요청합니다.

### 5.2 GPU 재현 점검 REF42 (본 학습 전, 약 8분)

R3와 같습니다. Stage 2 fold 0을 seed 42로 108스텝 돌려 원 로그(해시 `57470f0cb9dc`, 첫 갱신 grad norm 2.710, 54/540 손실 1.687, 108/540 손실 1.476)와 비교합니다.
같음(grad norm 차이 ≤ 1%, 손실 차이 ≤ 0.005)이나 가까움(≤ 10%, ≤ 0.05)이면 본 학습, 다름이면 멈추고 S1에 알립니다. Colab의 라이브러리 판이 R3 때와 달라졌을 수 있어 남겼습니다.

### 5.3 실행 (Colab T4, VM 1개)

| 항목 | 값 |
|---|---|
| 경로 | S4(`ctx_ea59e09f0ee3`) + `out/orchestration/requests.md`. 세션 이름 `ntl-v15r6`. `pgv4-*`와 모르는 세션은 건드리지 않습니다. 자리가 없으면 기다리고 S1에 status로 알립니다(Kaggle로 옮기지 않음) |
| 체인 | `REF42,S2042`. `STOP_H` 3.7 |
| 시간 추정 | R3 실측 2.90시간(준비·베이스 받기 + REF42 + fold 5 × 약 31분). **약 2.9~3.1시간** |
| GPU 승인 | Colab 4시간 안. VM이 일찍 사라져 합계가 4시간을 넘을 것 같으면 새 VM을 잡지 않고 "결정 요청"을 보냅니다 |
| 서버로 받기 | fold가 끝날 때마다(약 31분 간격) fold 가중치를 `out/v15/R6/`로 받습니다(fetcher). 이어 하기 단위는 fold 가중치입니다 |
| CPU | smoke 약 9분, 평가 약 7분(둘 다 expq, 1코어) |
| 디스크 | 서버에 약 0.2GB 추가 |
| 중간 점검 | 54스텝마다 손실 10줄 × fold 5개, fold 끝 단독 BA 5개(R3와 같은 코드 경로) |

## 6. 평가 (모두 `tools/eval/ntl_eval.py`, 판정 값은 nested 줄)

```bash
E=".venv/bin/python -I -W ignore tools/eval/ntl_eval.py"; O=out/v15/R6
# 1. 셋째 시드 단독 더하기
$E --cand s2042=$O/ntl_lora_v15r6_s2042_oof.npz --mode add --take lora --w 0.1,0.2,0.3 --save $O/p_s2042.npz
# 2. 세 시드 평균 로짓 s_avg3 (avg3.py: s42 out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz, s1042 out/v15/R3/ntl_lora_v15r3_s1042_oof.npz, s2042)
$E --cand s_avg3=$O/ntl_lora_v15r6_savg3_oof.npz --mode add --take lora --w 0.1,0.2,0.3 --save $O/p_savg3.npz
# 3. B3 다시 (X 슬롯 = R4 네 시드 평균)와 대조
X=H22avg4=out/v15/R4/s_avg4/xenc_scores_avg4.parquet
$E --cand 8Bavg3=$O/ntl_lora_v15r6_savg3_oof.npz --mode add --take lora --w 0.1,0.2,0.3,0.4 --xslot $X --save $O/p_avg3x4.npz
$E --cand C4avg=out/v15/B3/ctl_4b_savg_oof.npz   --mode add --take lora --w 0.1,0.2,0.3,0.4 --xslot $X --save $O/p_c4x4.npz
.venv/bin/python -I -W ignore analysis_v15/R6_8b_seed3/pair2.py avg3x4=$O/p_avg3x4.npz:c4x4=$O/p_c4x4.npz
```

- s42와 s1042의 단독 더하기도 같은 도구 판으로 다시 계산합니다(③의 입력). 도구 md5와 기준 재현 줄을 result.md에 적습니다.
- 평가 3번의 `--save` npz는 `out/v15/R6/`에 남깁니다(R6b가 짝 비교에 씀).

### 미리 적는 해석

| 번호 | 재는 값 | 미리 적는 문장 |
|---|---|---|
| ① | s2042 단독 더하기의 nested SK Δ와 Δ>0 fold 수 | **Δ > 0 이고 fold ≥ 4/5** → "8B 더하기 이득 셋 중 둘에서 남음". 아니면 → "8B 몫은 시드 운" |
| ② | 짝 Δ = SK BA(8Bavg3 + X4) − SK BA(C4avg + X4), 프롬프트 150개 paired bootstrap, P = P(Δ > 0). 고침·망침·fold 수도 적음 | **P ≥ 0.95** → "8B 몫이 4B 대조와 갈림". 아니면 → "못 가림" |
| ③ | 세 시드(s42, s1042, s2042) 단독 더하기 nested SK Δ의 평균과 표본 SD(n−1) | 숫자만 적습니다 |

- +0.007보다 작은 Δ에는 "잡음 안"이라고 적습니다.
- 보고만 하는 값(판정에 쓰지 않음): s2042 단독 OOF BA와 fold별 값, 몫 0.1·0.2·0.3 각각의 SK Δ, 몫 0.3 고정 SK Δ·단독 BA·작은 묶음 경로 Δ의 세 시드 평균과 SD, s_avg3의 nested SK Δ·구간·고침·망침·f·경로 Δ, B3(8Bavg3 + X4)와 대조의 대 V11 값, 두 시드 평균 B3(8Bavg + X4, S1의 +0.0093 재현)와 그 짝 차이, 시드 사이 1순위 불일치 비율, REF42 차이.
- 채택·기각·묶음 판정은 S1이 합니다. 이 세션은 ①②의 문장과 ③의 숫자를 냅니다. 제출은 없습니다.

## 7. 삭제 (판정 입력이 나온 뒤)

| 지우는 것 | 남기는 것 |
|---|---|
| smoke 산출물 `out/v15/R6/smoke/`, smoke용 토크나이저 `out/v15/R6/tok8b/`, 작업 폴더 `out/v15/R6/work/`(실행 사본·임시 파일. 안의 `logs/pings.log`는 `vmlogs/`로 옮김), fetcher 임시 폴더 `out/v15/R6/.tmp/` | fold 가중치 5개, OOF(조각·합친 것·s_avg3), `--save` npz, 로그(`S2042.log`, `REF42.log`, `fetch.log`, `vmlogs/`), 실행된 노트북, result.md |

fold 중간 체크포인트는 없습니다(이어 하기 단위가 fold 가중치이고, 그것은 최종 가중치라 남깁니다). 지운 경로와 크기는 result.md "삭제함" 줄에 적습니다.
