# 실험 v17-H1: Qwen3-14B 앞 27층(L27A) 둘째 epoch — v15-H11 Stage 1 끝 가중치에서 이어 Stage 1 한 epoch 더 + Stage 2 5 fold

- 요청: S1 task_32692c5c7d6f (12-07 10:2x), S8 반성 6회 3.2·R19(`out/orchestration/reflection_20261207-1020.md`). 준비: v15-H11 워커(term_c45dbaa3). **결과 전에 씀.**
- 실행물: `train_v17h1_run.py` = `make_v17h1_run.py`가 H11 2판 사본(`train_h11_run.py`, md5 b50e700c…)에서 만든 것.
- 산출: `out/v17/H1/` (run_main/, oof.npz, v17h1_gpu_main.json, h8_fp16_check.npz). Colab 세션 `ntl-v17h1`. Colab 줄에서 **v16-H6 다음(대기 1)**, v16-H4(둘째 시드)는 대기 2(R19).

## 1. 가설

14B L27A 판독기를 한 epoch 더 학습하면 단독 OOF가 오르고, 커널에서 H11을 이 판으로 **바꿔 끼우면** 앙상블도 오릅니다.

- 근거: 8B L18A에서 Stage 1 2 epoch(H9)은 Stage-1만 fold 0 BA +0.019, 단독 OOF +0.0063(0.6164 → 0.6227)이었습니다. E1 nested에서 H9는 가중 0.3~0.4를 받았고 두 시드 판(H3m2)은 약 0이었습니다(R19 근거).
- H11 곡선은 87.5% 0.5796 → 100% 0.5741로 평평해졌지만, 검증 손실은 끝까지 내려갔습니다(1.1056 → 1.0999).
- 기대(추정, 반성 3.2): 단독 +0.004 ~ +0.008, H11 대신 넣으면 앙상블 +0.003 ~ +0.008 OOF.
- 커널 시간: 14B 하나가 test 5 fold에 약 5.4시간이라 14B 둘은 9시간을 넘습니다. 이 판은 H11을 **대신**하는 판입니다(평균해야 몫이 나는 둘째 시드와 다름).

## 2. 바꾸는 것 (H11 대비: 시작 가중치와 lr, 그에 딸린 것)

| 항목 | H11 | v17-H1 | 까닭 |
|---|---|---|---|
| Stage 1 시작 LoRA·깊이 LayerNorm·머리 | 무작위(seed 42) | **H11 Stage 1 끝** `out/v15/H11/run_main/ntl_lora_v15h11_stage1.pt` (md5 6b21c110660e17339145856696640665) | 둘째 epoch |
| 옵티마이저 상태 | – | 없음(H11 체크포인트는 지웠음) → 새 AdamW | – |
| Stage 1 lr (머리 x5 그대로) | 1e-4 | **5e-5** | 2 epoch cosine(최고 1e-4)의 둘째 epoch는 lr이 5e-5에서 0으로 내려갑니다. 새 cosine 한 epoch를 5e-5에서 시작하면 그 모양과 같습니다. 1e-4로 다시 올리면 이미 맞춘 가중치를 크게 흔듭니다(옵티마이저 2차 모멘트가 비어 첫 스텝들이 큼) |
| Stage 1 warmup | 10% | **5%** (1,443스텝) | S1 지시. 빈 AdamW 모멘트를 채우는 몫 |
| Stage 1 배치 순서 seed | 42 | **43** | 한 번에 2 epoch을 돌렸을 때의 둘째 epoch 순서(`make_batches(seed + epoch)`) |
| 탐침 | 첫 VM에서 함 | **안 함**: H11 `probe.json`(md5 a6b4f076…, P3 8 x 1, checkpointing 켬) 복사 | 같은 A100·같은 배치 설정(R: "H11 설정 그대로") |
| Stage 1 예산 | 탐침이 정함(7.852h, VM 2부터 9.852h) | **8.0h** 코드에 고정 | H11 실측 Stage 1 424.2분 = 7.07h x 1.13 |
| H3m 비교 곡선 점검(`h8_curve_stop`) | 기록만 | **끔** | R17, 이어 학습이라 H3m 곡선과 비교할 뜻이 없음 |
| 산출 이름 | v15h11, out/v15/H11 | v17h1, out/v17/H1, v17h1_gpu_main.json | – |

같은 것: 구조 L27A(앞 27층, 깊이 [2, 4, 6, 8, 12, 16, 20, 27], LoRA q·k·v·o r16), bf16, Stage 1 데이터(풀 전체 230,950행, 행 md5 58d29eed…), 손실 라벨 균형 가중치, fold 분할(`analysis_v4/oof_v4.npz`), Stage 2(2 epoch, lr 5e-5, warmup 5%, 시드 42, fold 0~4), test = fold 5개 평균, fp16 점검.

## 3. 외부 가중치

Qwen/Qwen3-14B-Base 공식 원본(revision 0b0bd373, VM에서 sha256 확인)과 **우리가 학습한** H11 Stage 1 가중치(우리 데이터로 우리 코드가 처음부터 학습, `out/v15/H11/`)만 씁니다. 남이 학습한 가중치·어댑터·임베딩은 없습니다.

## 4. GPU·시간

- **A100만.** H11과 같은 27층 bf16(가중치만 약 18GiB)이고 배치 설정이 A100 탐침 결과(최대 22.47GiB)입니다. L4·T4는 쓰지 않습니다.
- 예상: Stage 1 28,869스텝 x 0.881초 = 7.07h, Stage 2 5 fold 41분 + 합치기·fp16 점검 약 5분 = 0.77h, 첫 VM 시작 점검 0.3분. 학습 합 약 7.85h. VM 준비(베이스 받기 3분, 올리기, 되돌리기)와 VM 끝 버림(10분)을 더해 **GPU 합 약 8.3h**(H11 실측 8.32h에서 탐침 약 10분을 뺌). **한도 10시간**(S1). 코드 예산: Stage 1 8.0h(넘으면 그 VM에서 체크포인트로 멈춤, 다음 VM에서 이어 함).
- 한도 10h를 넘을 것 같으면(VM 3이 끝났는데 Stage 2가 남는 등) "결정 요청"을 보내고 기본값은 멈춤입니다.
- **같은 VM 잇기(R7)**: v16-H6이 A100 VM에서 끝나고 그 VM의 남은 시간(VM_START + 3.7h − 지금)이 1.0h 이상이면 세션을 놓지 않고 `colab/vm_handover.py` 뒤 bootstrap. H6이 Mistral이라 14B 베이스는 새로 받습니다(약 3분).

## 5. 멈춤·실패 기준 (결과 전 고정)

곡선 점 j는 Stage 1 스텝의 12.5% x j, 값은 train fold 0 540행 검증 손실·BA(H11과 같은 행·식). 곡선 파일에 학습 손실 EMA 구간 평균도 적습니다.

1. **시작 점검(첫 VM, 학습 전)**: 읽은 가중치로 fold 0 540행을 예측해 H11 100% 점(검증 손실 1.0999, BA 0.5741)과 각각 ±0.02 안이어야 합니다. 밖이면 AssertionError로 멈춥니다(가중치를 잘못 읽은 신호, 요청자에게 알림).
2. **50% 전 점(12.5%·25%·37.5%)은 기록만**입니다(R17). 줄 세우기·멈춤·반성의 근거로 쓰지 않습니다.
3. **발산 멈춤(H11 2판 규칙, R17로 점 4부터)**: NaN·inf(학습 EMA도 오를 때, 모든 점), 두 점 연속 오름(학습 EMA도 오를 때, **점 4(50%)부터**), 50% 손실 > 25% 손실(학습 EMA도 오를 때). 걸리면 `== H8 CURVE STOP ==`, 이어 하지 않음.
4. **Stage 1 끝 실패 기준**: 100% 점 fold 0 검증 손실 > **1.0999**(H11 끝)이면 Stage 2를 하지 않습니다(`== H8 CURVE STOP == v17-H1 Stage 1 끝 …`, 종료 코드 6). 이어 학습이 망가진 신호입니다. Stage 1 가중치는 남깁니다.
5. **R1′(큰 판독기 자기 곡선 출구: 50% BA < 12.5% BA + 0.04면 멈춤)은 이 카드에 쓰지 않습니다.** 처음부터 학습하는 판의 출구라, 이미 학습된 가중치에서 시작하는 둘째 epoch에서는 12.5% 점부터 H11 끝 수준(약 0.57)이라 정상 판도 +0.04를 못 넘습니다. 이 카드의 곡선 출구는 4(Stage 1 끝 검증 손실)입니다. 이 문단은 결과 전에 적은 것이고, 바꾸려면 S1이 정합니다.
6. **단독 OOF < 0.6376(H11)이면 커널에 넣지 않고** v16-H4(둘째 시드)를 다시 Colab 줄 앞에 둡니다(S1에 알림).

## 6. 판정 (판정은 S1; 내가 하는 것은 판정 입력과 제안)

모두 서버 `.venv`, `tools/eval/ntl_eval.py`와 `analysis_v16/H1_8b_l27_kaggle/h1_pair.py`(= E1 `pair_diff.py`와 같은 Base.delta, 쌍만 인자)만 씁니다. 새 블렌드·게이트·bootstrap 코드는 없습니다.

| 번호 | 무엇 | 볼 값 |
|---|---|---|
| V1 | 단독 OOF BA, H11과 짝 차이(argmax, 프롬프트 150개 paired bootstrap = ntl_eval Base.delta, H9 run_eval.sh E4(a)와 같은 식) | 0.6376 문턱(5장 6) |
| V2 | `ntl_eval --cand V17H1 --mode replace --slot lora` | 교체 SK Δ (H11 교체 +0.0163과 나란히) |
| V3 | E1 판독기 앙상블 nested(`run_e1.sh one`), **주 입력 구성**과 그 비교 기준 구성 둘 다 같은 명령으로 | nested SK, 고른 가중 |
| V4 | V3 두 구성의 짝 차이(`h1_pair.py`) | **판정 입력**: Δ, 95% 구간, P, 고침/망침, fold |

**주 입력의 비교 기준(R18)**: 구성 이름으로 고정하지 않고 **"판정 시점의 v 기준 구성"**으로 씁니다.
- 판정 시점의 v 기준 구성(spec의 기준 줄; 지금 v17 = (b″): 4B + H3m2 + H9 같은 가중 1/3 + clean3 X)에 **14B 자리(H11)가 있으면**: 그 구성에서 H11을 v17-H1로 바꾼 것 − 그 구성.
- **14B 자리가 없으면**: 그 구성 + v17-H1 − 그 구성. 그리고 보조로 같은 구성 + H11 − 그 구성(H11 몫과 나란히).
- 기준 구성의 가중 방식(같은 가중 고정 또는 nested)과 X 유무는 기준 구성 그대로 따릅니다. 커널 가중이 고정이면 바꾼 판도 같은 자리에 같은 가중을 둔 고정 판과 nested 판을 둘 다 적고, 주 입력은 기준과 같은 방식 쪽입니다.
- 설계 뒤 기준이 바뀌면 결과를 보기 전에 이 장 끝에 새 기준 구성을 적어 커밋합니다(R18). 결과를 본 뒤에는 바꾸지 않습니다(R12).
- 보조(참고): 4B + H3m2 + H9 + v17-H1 + X − 4B + H3m2 + H9 + H11 + X (nested 둘), 즉 v16-H7 구성에서 14B 자리 바꾸기.

판정 기준(spec 문턱, 주 입력 V4):
- **채택 후보**: Δ ≥ +0.007이고 95% 구간 아래 끝 > 0
- **묶음 후보**: 0 < Δ < +0.007
- **기각**: Δ ≤ 0, Stage 1 끝 실패 기준(5장 4), 발산 멈춤
- 커널에 넣는 것은 별도 문턱: 단독 OOF ≥ 0.6376(5장 6). 기각이 아니고 이 문턱을 넘으면 커널에서 H11 대신 넣을 후보로 S1에 올립니다.

## 7. CPU smoke (`smoke_cpu.py`, `run_smoke.sh` → expq `v17_h1_smoke`)

작은 40층 Qwen3(hidden 32, 외부 가중치 없음) → 앞 27층, Stage 1은 실제 풀로 T3를 본 뒤 64행 8스텝.

| 경우 | 설정 | 기대 |
|---|---|---|
| A | 처음부터(시작 가중치·probe 복사 없음, 가짜 탐침), Stage 1 끝 상한 −1 | Stage 1 끝 점검 멈춤, `== H8 CURVE STOP == v17-H1 Stage 1 끝`, 종료 코드 6, Stage 1 가중치 저장, fold 0개. 이 가중치·probe를 smoke 뿌리의 H11 자리에 둠 |
| E | 시작 점검 기대 BA 0.999 | `v17-H1 시작 가중치 … -> False`, AssertionError, Stage 1 스텝 없음 |
| C | 검증 손실 2.5·2.6·2.7·2.8, 학습 EMA 오름 | 점 3 두 점 연속 오름은 "50% 전은 기록만", 점 4에서 CURVE STOP(6) |
| B1 | 본 경로(시작 가중치 md5·시작 점검 BA = A 끝 BA, H11 probe 복사), 4스텝에서 끊음 | 시작 줄 lr 5e-05·warmup 5%·배치 seed 43, `[probe] P` 줄 없음, 배치 해시 seed 43 ≠ H11 smoke seed 42 해시, 체크포인트 4/8 |
| B2 | B1 작업 폴더에서 이어 하기 | 시작 가중치 다시 안 읽음, Stage 1 끝 점검 계속, Stage 2 fold 0~4 s42, OOF, fp16 점검, DONE, gpu json lr·warmup·batch_seed |

## 8. 산출물·지우기

- 남김: `run_main/`의 fold0~4_s42.pt(Kaggle 추론용), oof 조각, stage1.pt(최종), stage1_val.jsonl(곡선), probe.json; `oof.npz`, `v17h1_gpu_main.json`, `h8_fp16_check.npz`, 로그·vmlogs.
- 판정 입력이 생긴 뒤 지움: `run_main/ntl_lora_v17h1_stage1_ckpt.pt`, `out/v17/H1/.tmp`, `out/v17/H1/smoke`, `out/v17/H1/work`(S4가 끝낸 뒤, 로그는 vmlogs로 옮김). result.md "삭제함" 줄에 적음.
- H11 `stage1.pt`·`probe.json`은 이 실험의 입력이라 지우지 않습니다(H11 산출물).

## 9. smoke 결과

- 1차(7802181, 41.8분): 22개 중 21 PASS, B2 'gpu json V17_init' 1개 FAIL — smoke 틀이 B2에 B1과 다른 산출 폴더를 준 탓(B1 gpu json에는 V17_init ok True). 학습 코드 문제 아님. 로그 `logs/smoke_cpu_try1.log`.
- 2차(b070998, 틀만 고침: B2 = B1 산출 폴더, 41.5분, 최대 1.64GB): **22개 모두 PASS, "### v17-H1 SMOKE 통과"**, 종료 코드 0, 재생성 사본 = 저장소(md5 5139221f…). expq가 'failed'로 적은 것은 E 경우가 일부러 낸 AssertionError의 Traceback 줄이 로그에 찍힌 탓(완료 문자열은 있음). 로그 `logs/smoke_cpu.log`. smoke 산출(out/v17/H1/smoke) 지움.

## 10. 결과 전 덧붙임 (R18): 주 입력 비교 기준 = v18 기준 구성 (12-07 12:0x, S1 msg_cfba3c445fec, v17-H1 GPU 시작 전)

- v18 기준(`out/orchestration/spec_v18.md`, f6a30e3) = **v16-H7 커널 구성**: 판독기 4B 0 / H3m2 0 / **H9 0.4 / H11 0.6** 고정 가중(`analysis_v16/H7_ens14b/h7_config.json` w, md5 0f90bb02…), 게이트 입력 mix, clean3 X, LB 0.655.
- 6장의 "14B 자리가 있으면" 경우에 해당합니다. **주 입력 = v18 기준 구성에서 H11을 v17-H1로 바꾼 것(H9 0.4 + v17-H1 0.6 + X) − v18 기준 구성(H9 0.4 + H11 0.6 + X)**, 두 구성 모두 `--readers "4B,H3m2,H9,<14B>" --readers-w 0.0/0.0/0.4/0.6 --readers-gate mix --xslot c3`(기준과 같은 고정 가중, 고르기 없음), `ntl_eval --save` 뒤 `analysis_v15/R6_8b_seed3/pair2.py`(프롬프트 150개 paired bootstrap, 고침/망침) — v16-H7 `run_pair_h7.sh`와 같은 식.
- 보조(참고): 같은 두 구성의 nested 판(`run_e1.sh one`, 4B + H3m2 + H9 + 14B + X)과 그 짝 차이, 6장 V1·V2.
- 판정 기준은 6장 그대로(채택 Δ ≥ +0.007·아래 끝 > 0, 묶음 0 < Δ < +0.007, 기각 Δ ≤ 0). 커널 문턱 단독 ≥ 0.6376도 그대로.
