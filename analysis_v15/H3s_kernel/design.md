# v15-H3s 설계: H3m 제출 커널 두 판 (교체 + clean3 X / 더하기)

- 작성: 2026-12-06 05:5x, 결과 전. 세션 v15-H3n(task_47078adfec27, dispatch ctx_206139ac78f0)이 이어서 맡음.
- **목적 바뀜**: S1 status msg_f5b3d8b5b4f8(05:1x)과 사용자 결정 U2(`out/orchestration/user_decisions.md` 맨 위, 근거 `out/orchestration/reflection_20261206.md` 3절). H3n(대리 판정)은 판정 입력이 아니게 됐고, 이 일의 목적은 **H3m 제출**입니다.
  - H3n 커밋 실행(`ntl-v15-h3n` v1, QUEUED)은 취소했습니다. expq `v15_h3n_commit`은 cancel, Kaggle 커널은 CLI에 취소 명령이 없어 `kaggle kernels delete`로 지움(한 번도 돌지 않음, 코드는 git에 있음). H3n 설계 `analysis_v15/H3n_kernel/design.md`는 그대로 두고 결과 칸은 채우지 않습니다.
  - nf4 재현은 R15가 Colab T4 nf4-bf16에서 fold 모델 2개 PC OOF 1순위 일치 0.9963(s42 f0)·0.9926(s1042 f0)으로 확인했습니다.
- **제출은 S1이 합니다**(하루 남은 횟수 확인, 팀 몫 1~2회 남김). 이 세션은 커밋 실행(push)까지. **LB 한 번으로 기각하지 않습니다**(U2).

## 1. 두 판

| 판 | Kaggle 커널 | lora 자리 | 넷째 분기 | 게이트 뒤 | 블렌드 |
|---|---|---|---|---|---|
| (a) 교체 + X | `blkbeansoymilk/ntl-v15-h3s-a` | **H3m seed 42 fold 5개 평균** (nf4-bf16) | 없음 | **clean3 X 슬롯**: R8 s42·R11 s142·R12 s242 clean 교차 인코더 s 평균, β 0.5 | ng 0.2 / lora 0.6 / deb 0.2 (v15) |
| (b) 더하기 | `blkbeansoymilk/ntl-v15-h3s-b` | v15 그대로 (4B fold 평균) | **H3m seed 42 fold 5개 평균** (nf4-bf16), 몫 0.3 | 없음 | ng 0.2 / lora 0.3 / H3m 0.3 / deb 0.2 |

- (b)의 몫 0.3 = `analysis_v15/H3m_server/add.log`의 nested 몫(다섯 fold 모두 0.3). 게이트 입력은 v15 세 분기(ntl_eval `--mode add`의 "게이트 입력 base", B3k와 같음).
- (a)의 X 슬롯 T_p = H3m seed 42 교체 바탕의 게이트 뒤 값으로 h22lib `nested_T`의 전체 OOF 값: gem 1.5, glm 3.0, fg53 8.0, fgfl 3.0 (`select_h3s.py`, B3k `select_w.py`와 같은 식).
- 서버 OOF(2,699행, `logs/select_h3s.log`, 기준 v15 SK 0.644584):
  - (a) 블렌드 0.646092 / 게이트 뒤 0.649796 / X 뒤 0.653120 / SK **0.653863 (Δ +0.0093)**, 고침 154 / 망침 129. 판정용 nested 값이 아니라 OOF로 T를 고른 값이라 낙관적입니다.
  - (b) 블렌드 0.643112 / 게이트 뒤 0.648310 / SK **0.648675 (Δ +0.0041)**, 고침 49 / 망침 38 (add.log w 0.3 줄 0.6487과 같음).
  - 두 값 모두 커널 끝 요약의 "커널 안 OOF 점검" 기대값으로 넣습니다(허용 ±0.0005, 기록만).

## 2. 바뀐 셀 (v15 커널 = `analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb` 대비, `make_h3s_kernel.py`가 assert)

- 공통
  - 셀 0 머리말, 셀 8 설정(H3m 판독기 구조 값·h3k_*·h3s_* 키, 기록 도우미 `H3`/`h3k_mark`/`h3k_save`), 셀 10 끝 nf4 사전 점검(GPU마다 Linear4bit 한 번), 셀 16·22 끝 구간 표시 한 줄
  - 새 셀: H3m 판독기(`analysis_v15/H3n_kernel/h3k_common.reader_source()` 원문, **두 줄만 바꿈**: `device_map={"": 0}` → 그 장치 번호, GPU 할당 기록을 그 장치 기준으로), H3m 실행 셀(아래 3장), 끝 요약 셀(제출 파일 저장 뒤, 전부 try)
- (a): 셀 18·19(4B 판독기·LoRA 자리)를 H3m 판독기·실행 셀로 바꿈. 게이트 셀 26 뒤에 **B3k 노트북 셀 29·30·31 원문 그대로**(X 슬롯 마크다운·정의·실행. 설정 값만 clean3: `b3_x_seeds [42, 142, 242]`, `b3_x_file "xenc_clean_seed{seed}.pt"`, `b3_x_T`). 대리 계산은 끔(`B3_PX_ON = False`).
  - v15와 한 글자도 같은 셀: 블렌드 24, 게이트 26, 중심화 30, Sinkhorn 32, 제출 34.
- (b): 4B 셀 18·19는 그대로. DeBERTa 셀 22 뒤에 H3m 판독기·실행 셀을 넣음(판독기 함수 이름이 4B 셀과 같아서 4B·DeBERTa가 끝난 뒤 정의). 블렌드 셀 24는 `make_b3k_kernel.py`의 셀 24 치환 세 개 그대로(b8 분기, 몫 `b3_w`).
  - v15와 한 글자도 같은 셀: 4B 18·19, DeBERTa 정의 21, 게이트 26, 중심화 30, Sinkhorn 32, 제출 34.
- 대리·검증 행 재계산: 대리 계산은 없음(대리 데이터셋을 넣지 않음). 커밋 실행(공개 test 3행)에서만 **GPU마다 첫 fold 모델 하나**로 그 fold 검증 행 540행을 다시 계산해 PC 조각과의 1순위 일치율을 로그에 적습니다(기록만). 채점 재실행에서는 하지 않습니다.

## 3. 시간과 GPU (T4 두 장)

- H3m 실행 셀: GPU마다 nf4 모델 하나를 메인 스레드에서 차례로 올리고(device_map = 그 GPU), **GPU마다 스레드 하나**로 fold를 나눠 동시에 돕니다. fold k → GPU k % 2(GPU 0: fold 0·2·4, GPU 1: fold 1·3). `tokenize_all`(원문)은 잠금 안에서 부릅니다(TOK_CACHE를 두 스레드가 함께 씀).
  - 한 GPU 스레드가 예외로 멈추면 남은 fold를 다른 GPU 모델로 이어 돌리고 알림을 남깁니다(제출 실패를 피함). 두 GPU 모두 실패하면 `== H3S FAIL ==`로 멈춤.
  - 멈춤 규칙: GPU마다 fold 시작 전 '경과 + 그 GPU의 fold 평균 시간 > 8.0시간'이면 남은 fold를 건너뜀(첫 fold는 항상). 끝낸 fold만 평균.
- 숨은 test 예상 (추정, R15 T4 bf16 0.93초/행·fold 모델, 4B 0.0893초/행(R5), n-gram 0.47시간(H3k 실측)):

  | | 4,000행 | 6,000행 |
  |---|---:|---:|
  | H3m (GPU 0의 fold 3개, 동시) | 3.10시간 | 4.65시간 |
  | (a) 합 (n-gram + H3m + DeBERTa·교차 인코더 약 0.4) | 약 4.0시간 | 약 5.5시간 |
  | (b) 합 (n-gram + 4B 6모델 + H3m + DeBERTa 약 0.2) | 약 4.4시간 | 약 6.2시간 |

  - 두 판 모두 8시간 아래라 **fold 수를 줄이지 않고 bnb 계산 dtype도 bf16 그대로**입니다(S1 지시의 fp16 대안은 8시간을 넘을 것 같을 때만).
  - 커밋 실행의 검증 행 속도(두 GPU 동시)로 끝 요약이 4,000·6,000행 H3m 시간을 다시 계산합니다. **6,000행 H3m 예상 + 다른 구간(위 표 값)이 8.0시간을 넘으면** 제출 전에 S1에 status로 알리고, fp16 계산 dtype 검증(540행 일치 ≥ 98%)을 제안합니다(기본: 제출 보류 제안).
- 커밋 실행 예상: n-gram 28분 + 모델 읽기 + 검증 행 540행 × 2(동시, 약 8분) + DeBERTa·(a) 교차 인코더 → 판마다 약 0.8시간(추정). 두 판을 Kaggle에 동시에 넣습니다.

## 4. 외부 가중치 (push 전에 kernel-metadata.json 원문을 result.md에 옮김)

| 입력 | (a) | (b) | 내용 |
|---|:-:|:-:|---|
| `blkbeansoymilk/ntl-open-pool-20261118` | ○ | ○ | 공개 **데이터** 고정판 (v15와 같음) |
| `blkbeansoymilk/ntl-lora-weights-v9-fullpool` | | ○ | 우리가 학습한 4B LoRA (v15와 같음) |
| `blkbeansoymilk/ntl-deberta-v11h4` | ○ | ○ | 우리가 학습한 DeBERTa (v15와 같음) + 구조(가중치 없음) |
| `blkbeansoymilk/ntl-v15-h3k-weights` | ○ | ○ | 우리가 PC에서 학습한 H3m 어댑터·OOF·조각, PyPI 공식 bitsandbytes 0.50.2 wheel(코드) |
| `blkbeansoymilk/ntl-v15-h3s-xenc` (새) | ○ | | 우리가 Colab에서 학습한 clean3 교차 인코더 세 개 + OOF 짝 점수 표 (`upload_xenc_ds.sh`, 05:26 올림) |
| model `qwen-lm/qwen-3/Transformers/8b-base/1` | ○ | ○ | Qwen 공식 원본 |
| model `qwen-lm/qwen-3/Transformers/4b-base/1` | | ○ | Qwen 공식 원본 (v15와 같음) |

- kernel_sources 없음. 남이 학습한 가중치·어댑터·임베딩 없음. 생성기가 데이터셋 계정 = 우리 계정, 모델 = Qwen 공식 경로를 assert합니다.

## 5. 점검 (push 전, 미리 적는 통과 기준)

| | 내용 | 통과 |
|---|---|---|
| S1 | `make_h3s_kernel.py`: v15 대비 바뀐 셀 목록, X 셀 = B3k 원문, 메타데이터 출처 | assert 통과 |
| S2 | `select_h3s.py`: 기준 재현(v15 SK 0.6446), (b) w 0.3 SK = add.log 0.6487 | assert 통과 |
| S3 | CPU 점검 A(커밋 길, 스레드 둘): 끝 표시, fold 나누기, 스레드마다 첫 fold 검증 행 일치 1.0, fold별 로짓 = 한 스레드로 따로 계산한 값, 자리 연결·블렌드 가중치, 출력 파일 | 모두 PASS |
| S4 | CPU 점검 F(둘째 스레드 실패 → 이어 돌림)·C(어댑터 없음 → FAIL, 제출 파일 없음) | 모두 PASS |
| S5 | CPU 점검 D(채점 재실행 길, test 240행, 장치 하나): 끝까지, (a) X 슬롯 뒤 값 = 따로 계산한 세 시드 평균을 h22lib에 넣은 값 | 모두 PASS |

## 6. 커밋 실행 뒤 (S1에 status로 알림, 제출은 S1)

- 확인: `== H3S DONE ==`, `FAIL ==`·Traceback 없음, nf4 사전 점검 GPU 2장 통과, fold 5개 끝냄, GPU별 검증 행 1순위 일치(기록; 98% 미만이면 status에 눈에 띄게 적음), 커널 안 OOF 점검 차이, 숨은 test 시간 예상.
- 보고: `result.md`(메타데이터 원문 포함), `EXPERIMENTS.md` "제출 커널 15-H3s", S1에 status(두 커널 이름·버전, 확인 결과, 시간 예상). 끝나면 worker_done.
- 삭제(판정 입력이 생긴 뒤): `out/v15/H3s/smoke_a`, `out/v15/H3s/smoke_b`, `out/v15/H3s/xds`(하드 링크), 그리고 H3n의 `out/v15/H3n/smoke/`, `out/v15/H3n/proxy_ds/`. result.md "삭제함" 줄에 적음.

## 8. (b) → (b′) 판독기 앙상블 (06:2x 추가, S1 msg_cc253b769be4·msg_b062e82be312, 결과 전)

- (b) 더하기 판은 커밋 실행 전에 거뒀습니다(expq `v15_h3s_commit_b` 시작 전 취소, Kaggle push 없음). 노트북 `kernel_b/`는 기록으로 남깁니다. (a)는 그대로 끝까지 돕니다.
- **(b′) = E1 (iv-ii)** (`analysis_v15/E1_reader_ensemble/result.md`, 채택 후보 nested SK +0.0145 [+0.0019, +0.0278], 경로 +0.0130): Kaggle 커널 `blkbeansoymilk/ntl-v15-h3s-b2`, 폴더 `kernel_b2/`.
  - LoRA 자리 = `lsm(0.2 · lsm(4B fold 평균, T_4B) + 0.8 · lsm(H3m 두 시드 fold 10개 평균, T_H3m))` (tools/eval/ntl_eval.py `--readers` config()와 같은 식). 게이트 특화 LR 입력의 lora 자리도 이 값(mix). 블렌드 몫 0.2 / 0.6 / 0.2 그대로.
  - 가중 0.2/0.8: E1 로그의 nested(다섯 fold 모두)와 OOF 전체 최고가 같은 값. S1 메시지의 0.3/0.7은 옮겨 적기 잘못으로 S1이 확인(msg_b062e82be312).
  - 게이트 뒤 clean3 X (B3k 셀 원문). T_p는 구성의 게이트 뒤 값으로 고른 전체 OOF 값.
- **계산 dtype 자동 고르기** (H3m 실행 셀 첫 부분, 커밋 실행과 채점 재실행 모두):
  1. nf4 계산 **fp16**으로 GPU마다 모델을 올리고 첫 모델(GPU 0: s42 fold 0, GPU 1: s1042 fold 0)로 fold 0 검증 행 540행을 계산해 PC 조각과 1순위 일치를 잽니다(두 GPU 동시).
  2. 모두 ≥ 0.98이고 예상 끝 시각(경과 + 검증 행 속도 × 그 GPU의 모델 수 × test 행 + 0.25시간) ≤ 8.0시간이면 **fp16 구성 ii**(두 시드 10개, GPU 0 = s42 다섯, GPU 1 = s1042 다섯).
  3. 일치는 넘었지만 예산을 넘으면 fp16 구성 i(s42 5개).
  4. 일치가 모자라거나 fp16이 오류면 **bf16(PC 학습 설정) 구성 i**(s42 5개, E1 (iv-i), 같은 가중 0.2/0.8, 그 구성의 T와 기대값).
  - 고른 구성은 `h3s_report.json`의 `pick`과 로그 `[H3S] 고른 구성:` 줄에 남습니다. 채점 재실행의 선택은 볼 수 없으므로, 커밋 실행의 일치율이 0.98에 가까우면(±0.005) S1에 눈에 띄게 알립니다.
- 상수 (`select_h3s_b2.py`, `logs/select_h3s_b2.log`, E1 로그 값 재현 assert):

  | 구성 | 블렌드 | 게이트 뒤 | X 뒤 | SK | Δ SK | 고침/망침 | X T (gem/glm/fg53/fgfl) |
  |---|---|---|---|---|---|---|---|
  | ii (기본) | 0.652023 | 0.652028 | 0.658320 | **0.659055** | +0.0145 | 142/103 | 1.5 / 2.0 / 3.0 / 1.5 |
  | i (대체) | 0.647571 | 0.647944 | 0.654604 | 0.657569 | +0.0130 | 138/103 | 1.5 / 2.0 / 8.0 / 2.0 |

  - 이 SK는 OOF 전체에서 가중을 고른 값이라 낙관적입니다(판정 값은 E1 nested). 커널 안 OOF 점검의 기대값으로 넣습니다(허용 ±0.0005, 기록만).
- 바뀐 셀 (v15 대비): 0, 8, 10 끝, 16·22 끝 구간 표시, 24(판독기 앙상블 다섯 줄). 새 셀: DeBERTa 뒤 H3m 판독기·실행 셀, 게이트 뒤 X 셀 세 개(B3k 원문), 끝 요약. v15와 같은 셀: 4B 18·19, DeBERTa 21, 게이트 26, 중심화 30, Sinkhorn 32, 제출 34.
- 외부 가중치: (a)와 (b)의 합집합 — 데이터셋 open-pool, lora-weights-v9-fullpool, deberta-v11h4, v15-h3k-weights, v15-h3s-xenc (모두 우리 계정), 모델 Qwen 공식 4b-base·8b-base.
- 시간(추정, 6,000행): n-gram 0.47 + 4B 6모델 약 0.9 + DeBERTa 약 0.2 + fp16 검증 약 0.1 + H3m fp16 10개(GPU마다 5개, fp16 속도 모름) + X 약 0.2. fp16이 bf16보다 느리지 않다면 GPU마다 5 × 6,000 × 0.93초 = 7.75시간이 상한이고, 그때는 예산 규칙이 구성 i로 내립니다. 커밋 실행이 fp16 속도를 처음 잽니다.
- 점검: CPU 점검 b2(A 전체 fp16 ii 길, B2-1 일치 미달 → bf16 i, B2-2 예산 초과 → fp16 i, F 스레드 실패 이어 돌림, C 어댑터 없음 FAIL, D 채점 재실행 X 값 다시 계산). 통과하면 push.

## 9. (b″) 4B + H3m2 + H9 판독기 앙상블 틀 (10:3x 추가, S1 msg_16fd72555ab0·msg_fc8064c827d6, H9 결과 전)

- 목적: H9(8B L18A bf16 2 epoch, Colab, ctx_feb888ad0288)가 끝나면(약 15:30) 그날 '4B + H3m2 + H9' 판독기 앙상블을 제출. 지금은 틀만 만들고, H9 어댑터가 서버에 오면 데이터셋을 올려 커밋 실행합니다(제출은 S1).
- 바탕: push·제출한 (b′) 노트북 `kernel_b2/ntl-v15-h3s-b2.ipynb`(md5 2b7c6009…, 읽기만). 생성기 `make_h3s_b3.py`가 문자열 치환 1번씩으로 `kernel_b3/ntl-v15-h3s-b3.ipynb`를 만들고, (b′) 대비 바뀐 셀이 [0, 8, 25, 27, 41]뿐이고 새 셀이 둘(H9 마크다운·실행, 셀 25 뒤)임을 assert합니다.
  - 셀 8: 구성 넷 `ii_h9`(기본) / `i_h9` / `ii` / `i`(뒤 둘 = (b′) 상수 그대로), 판독기 가중 dict `h3s_mix`, H9 자리 `h3s_h9`(fold 어댑터 `ntl_lora_v15h9_fold{k}_s42.pt`, OOF `ntl_lora_v15h9_oof.npz`, 몸통 `fp16`), H3m 단계 여유 `h3s_rest_h` 0.25 → 1.0(H9 단계 포함).
  - 셀 25(H3m 실행): `CFG.update`의 `h3s_mix_w8=cc["w8"]` → `h3s_mix=cc["mix"]` 한 곳.
  - 새 H9 실행 셀: H3m 모델을 내린 뒤 같은 GPU들에 H9 몸통(양자화 없는 fp16, `h3k_build` 모드 `fp16`, R15·H3k 판독기 셀 그대로)을 올림 → GPU마다 첫 fold(GPU 0: fold 0, GPU 1: fold 1)로 그 fold 검증 행을 계산해 **H9 bf16 OOF와 1순위 일치**를 잼 → 모두 ≥ 0.98, 0으로 바꾼 행 0, 끝 예상(경과 + 검증 행 속도 × 그 GPU의 fold 수 × test 행 + 0.25시간) ≤ 8.0시간이면 fold 5개 test 추론(GPU 0 = 0·2·4, GPU 1 = 1·3, GPU마다 멈춤 규칙 8.0시간, 실패한 GPU의 fold는 다른 GPU에서 이어 돌림) → 구성 `<H3m 구성>_h9`. 아니면, 또는 이 단계의 어떤 오류든 **H9 없이 (b′) 구성 그대로**(멈추지 않음, `notes`에 기록). 커밋 실행에서 H9을 못 쓰면 S1에 알리고 push한 판을 고칩니다.
  - 셀 27: LoRA 자리 = `lsm(Σ w_i · lsm(판독기_i, T_i))`, 판독기 = 4B fold 평균 / H3m 시드별 fold 평균의 평균 / H9 fold 평균, T_i = 각자 OOF NLL 최소 온도, 몫 0은 뺌, 몫 1 하나면 그 값 그대로 = `tools/eval/ntl_eval.py` config()와 같은 식. 게이트 입력도 이 값(mix). 블렌드 0.2 / 0.6 / 0.2, 게이트, X, 중심화, Sinkhorn 그대로.
  - 메타데이터: (b′) 입력 + 우리 데이터셋 `blkbeansoymilk/ntl-v15-h9-weights`(H9 fold 어댑터 5개 + OOF npz). 생성기가 우리 계정·Qwen 공식만 assert. push 전에 원문을 result.md에 옮깁니다.
- **가중** (`select_h3s_b3.py`, S1 지시): `H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof bash analysis_v15/E1_reader_ensemble/run_e1.sh next`의 X 판 로그(`e1_next_4B_H3m2_H9_x.log`)에서 fold 5개가 고른 nested 가중 가운데 가장 많이 나온 것(같은 수면 OOF 전체 SK가 높은 것). OOF 전체 최고와 다르면 로그에 적고 S1 status에 씁니다. `i_h9`는 같은 가중. 스크립트가 같은 가중의 E1 로그 SK를 재현하는지 assert하고, 구성마다 전체 OOF X T_p와 커널 안 OOF 점검 기대값을 냅니다.
  - 틀 점검(가짜 H9 = H3m s1042 OOF, 가중 0.2/0.5/0.3): `i_h9` SK 0.660534 = E1 (iv-iii) 같은 가중 줄 0.6605(같은 판독기 셋) → 식 재현 확인.
- **메모리** (T4 15GiB, GPU마다 모델 하나씩 차례로): H3m nf4 몸통 2.87GiB(b′ 커밋 실측, 최대 할당 4.95GiB) → 내린 뒤 H9 fp16 몸통 = 18층 × 192.9M + 임베딩 622.3M = 4.09B 파라미터 × 2바이트 = **7.63GiB** + LoRA·머리 fp32 0.03GiB + 배치 16 활성값(추정 1 ~ 2GiB) → 최대 약 9 ~ 10GiB(추정). 호스트 RAM: fp16 몸통을 CPU로 읽어 GPU로 옮기므로 올리는 동안 약 8GB(두 GPU 차례로), Kaggle 29GB 안.
- **시간** (8B 모델 15개 = H3m 10 + H9 5, 4B 6개; 숨은 test 4,000 / 6,000행, 추정):
  - (b′) 실측 바탕: n-gram 0.47시간, 4B 6모델 약 0.6 ~ 0.9, DeBERTa·X 약 0.3, H3m nf4-fp16 0.121 ~ 0.128초/행 × GPU마다 5모델 → 0.71 / 1.07시간. (b′) 전체 약 2.1 / 2.8시간.
  - H9: 몸통 올리기 GPU마다 1 ~ 3분(디스크 읽기 8GB, b′ nf4 첫 판 80초) + 검증 540행(약 1분) + test: GPU 0이 fold 셋 × N × r. r은 아직 모름(양자화 풀기가 없어 nf4-fp16 0.12 ~ 0.13초/행보다 빠르거나 같다고 봄, 0.08 ~ 0.13) → 4,000행 0.27 ~ 0.43시간, 6,000행 0.40 ~ 0.65시간, 단계 합 약 0.35 ~ 0.75시간.
  - **커널 전체 약 2.5 ~ 2.9 / 3.2 ~ 3.6시간** < 9시간. 커밋 실행이 r을 처음 잽니다(`rerun_est_h`).
- 점검(push 전): CPU 점검 b3 — A 전체(구성 ii_h9, 검증 일치 1.0, fold 나누기, H9 로짓 = 따로 계산한 값, 섞기 식), H9-1 일치 미달 / H9-2 예산 초과 / H9-3 어댑터 없음 / H9-5 몸통 실패 → H9 없이 (b′) 구성 ii로 끝까지, H9-4 H3m bf16 + H9 → i_h9, F9 H9 스레드 실패 이어 돌림, D 채점 재실행 240행 장치 하나. 틀은 가짜 H9 상수(`h3s_b3_config_standin.json`, `kernel_b3_standin/`, push 안 함)로, 진짜 H9이 오면 진짜 상수로 다시 만들어 같은 점검(+ W4 진짜 H9 어댑터 키·cfg) 뒤 push.
- H9이 오면 할 일 차례: (1) H9 산출물 확인(어댑터 5개·OOF 키 `oof`·`fold`·`ids`·`y`·`labels`, 이 커널의 fold와 같음) (2) E1 next(S1 지시 명령, expq) (3) `select_h3s_b3.py --h9 …` (4) `make_h3s_b3.py` (5) 데이터셋 `ntl-v15-h9-weights` 올리기 (6) CPU 점검 b3 (7) metadata 원문 result.md → push → 커밋 실행(expq) → S1 status(시간·H9 일치·커널 안 OOF).

## 7. 결과 칸 (결과가 나오면 채움)
