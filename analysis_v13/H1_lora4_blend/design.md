# 실험 13-H1 설계: 두 번째 LoRA(v4 4B)를 0.2로 섞어 LB로 확인

작성: S2 "실험 설계 v13-H1" (dispatch ctx_a7c4b84d5de0, 상위 S1 v13 ctx_3e76fe912062), 2026-12-02 02:50 KST. 출처: 자체(v12-H6 대조 D4B).
**실행 전에 쓴 문서입니다. 5장의 판정 기준은 S1이 고정한 값을 그대로 옮겼고, 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11 블렌드(ng 0.2 / LoRA v9 0.6 / deb 0.2)의 LoRA 몫을 **v9 0.4 + v4 4B 0.2**로 나누면 Public LB가 v11(0.610)보다 오릅니다.
- v4 4B는 **네 번째 분기**로 넣고, 자기 온도를 따로 고릅니다(분기 온도 방식 그대로: OOF NLL 최소, 그리드 0.05~3).
- 블렌드는 **ng 0.2 / v9 4B 0.4 / v4 4B 0.2 / deb 0.2로 고정**합니다. v12-H6의 D4B와 똑같습니다. 결과를 보고 몫을 바꾸지 않습니다.
- 나머지는 v11 그대로입니다.
  - 회사 게이트: α(gpt 0.75 / gemini 0.25 / claude 0.5 / glm 1.0), C 1.0. 특화 LR의 입력은 **v11과 같은 세 분기(ng, v9 4B, deb)**입니다. 이 LR은 fold 밖에서 다시 학습하지만, 입력이 같으므로 v11과 같은 LR입니다. 블렌드 log 확률만 바뀌어 게이트에 들어갑니다. D4B(`h6_eval.py`: `V11.gate()`에 새 블렌드를 넣음)와 같은 계산입니다.
  - test 후처리: G2 γ(n_c) 중심화, Sinkhorn ρ 0.35(10회, damping 0.5).
- 학습은 없습니다. 이미 있는 v4 가중치(Kaggle 데이터셋 `blkbeansoymilk/ntl-lora-weights-v4-echo-cv`, fold 5개 + full)로 추론만 합니다. test가 숨겨져 있어 커널 안에서 다시 추론합니다.

## 2. 근거와 v11-H7과의 차이

| 항목 | 값 | 출처 |
|---|---|---|
| D4B SK (게이트 뒤 + Sinkhorn OOF BA) | 0.6446 → 0.6479 (+0.0033, P 0.896, fold 3/5) | `analysis_v12/H6_qwen8b_lora/logs/h6_eval.log` 22·47행 |
| D4B 게이트 뒤 OOF BA (M2) | 0.6420 → 0.6446 (+0.0026, P 0.835) | 같은 로그 |
| D4B G2 test 경로 | P 6개 Δ̄ −0.0004, P 7개 최솟값 −0.0018 | `sim_h6.log` (result.md 2장) |
| 8쌍 상호 오답 (SK) | 415 → 406 | result.md 4장 |
| v4 4B 단독 OOF BA | 0.5631 (온도 1) | 같은 로그 |
| v11-H7 (v4를 LoRA 분기 **안에서** 0.2, v10 기준) | 게이트 뒤 −0.0037(기각), test 경로 +0.0056 | EXPERIMENTS 11-H7 |

- v11-H7과 다른 점: (1) 기준이 v11(DeBERTa H4), (2) v4를 따로 온도 보정한 분기로 넣음, (3) 주 지표가 SK.
- OOF 지표끼리 방향이 엇갈립니다(SK +0.0033, G2 test 경로 −0.0004). 그래서 **LB로 직접 판정**합니다.

### S2가 설계 중 확인한 것 (2026-12-02 02:40 KST)
- v11 커널 출력 `out/v11/final_kernel_out/oof_v10.npz`의 ng·LoRA·deb 로짓은 로컬 `analysis_v10/oof_v10.npz`·`out/v11/H4/ntl_deb_v11h4_oof.npz`와 **최대 차이 0**입니다. 이 OOF로 h1lib 계산을 하면 V11 M1 / M2 / SK = 0.6342 / 0.6420 / 0.6446, D4B = 0.6375 / 0.6446 / 0.6479입니다(로컬과 같음).
- v8 커널이 다시 계산한 v4 OOF(`analysis_v8/oof_v8.npz` `lora_logits`)는 `analysis_v4/oof_v4.npz` `lora_oof`와 **최대 차이 0, argmax 차이 0개**입니다. 그래서 새 커널의 v4 OOF도 같을 것으로 봅니다(추정).
- v4 가중치 cfg(`data/weights_v4/ntl_lora_full.pt`, `fold0.pt`): `echo_input` True, `keep_layers` 18, `depths` [2, 4, 6, 9, 12, 15, 18], `max_len` 384, `lora_r` 16, `lora_alpha` 32, `lora_pool_mode` 없음(= "sample"), 상태 키 160개. v11 CFG와 같습니다(pool mode만 다름). v11의 `load_lora`는 pool mode가 "full"이 아니면 assert로 멈추므로, v4 전용 로더가 필요합니다(3장).
- Kaggle 데이터셋 `blkbeansoymilk/ntl-lora-weights-v4-echo-cv`: `ntl_lora_fold0~4.pt`(25,080,201바이트), `ntl_lora_full.pt`(25,080,035바이트). 이 계정에서 보입니다.
- v11 커널(v1)의 게이트 뒤 OOF BA는 커널 0.6427 / 로컬 0.6420이고, 커널 SK 줄(ρ 0.35)은 0.6446입니다. 커널과 로컬의 게이트 차이는 로짓이 같으므로 sklearn 판 차이일 것입니다(추정). 그래서 R1은 **커널이 저장한 OOF를 로컬 h1lib로 잰 값**으로 봅니다.

## 3. 노트북과 커널

### 3.1 노트북 `name_that_llm_v13_H1.ipynb` (저장소 루트)
- 생성 스크립트 `analysis_v13/H1_lora4_blend/make_v13_H1.py`가 `name_that_llm_v11.ipynb`를 복사해 만듭니다. **v11 노트북 파일은 바꾸지 않습니다.** 끝에 v11과의 코드 셀 줄 단위 diff를 출력합니다(`logs/make_v13_H1.log`). 바뀌는 것은 다음뿐이어야 합니다.
  1. 셀 0 머리말 한 줄(v13-H1, 블렌드, 만든 스크립트).
  2. 셀 8 CFG: `use_lora4=True`, `lora4_fold_files=[f"ntl_lora_fold{k}.pt" for k in range(5)]`, `lora4_full_file="ntl_lora_full.pt"`, `blend3=dict(ng=0.2, lora=0.4, lora4=0.2, deb=0.2)`.
  3. 셀 19 뒤 새 셀 "v4 LoRA 추론 (v13-H1, 네 번째 분기)":
     - v9 셀이 지운 모델 대신 `build_classifier(base_dir, device)`로 다시 만듭니다(같은 Qwen3-4B-Base, 같은 CFG).
     - v4 전용 로더: `echo_input` True 확인, `lora_pool_mode`가 없거나 "sample"인지 확인, `keep_layers`·`depths`·`max_len`·`lora_r`·`lora_alpha`가 CFG와 같은지 확인, `unexpected_keys` 없음 확인. v11 `load_lora`는 고치지 않습니다.
     - fold 가중치 5개로 각 fold 검증 지문의 OOF(2,699행)를 계산하고, `ntl_lora_full.pt`로 test 로짓을 계산합니다(v4 커널 `name-that-llm-v4-echo-full`과 v11의 `lora_test="full"`과 같은 방식). fold 모델의 test 추론은 하지 않습니다(시간 절약, test 로짓에 쓰이지 않음).
     - 가중치 파일이 하나라도 없거나 GPU가 없으면 **예외로 멈춥니다**(v11로 조용히 돌아가지 않게). `use_lora4=False`일 때만 건너뜁니다.
     - v4 OOF BA와 fold 0 BA를 출력합니다(기대 0.5631).
     - `ntl_lora_v4_oof.npz`를 저장합니다. 키는 정확히 `oof`, `test`, `y`, `fold`, `ids`, `test_ids`(v9 OOF 파일과 같은 키, `h6_eval.py --h6`가 읽을 수 있게).
     - 모델을 지우고 GPU 메모리를 비웁니다.
  4. 셀 24(블렌드): `lora4` 분기를 `oof_lps`/`test_lps`에 더하고 자기 온도 `T_LORA4 = best_temperature(lora4_oof, y)`를 출력합니다. `fixed = CFG["blend3"]`가 네 키를 쓰고, 합이 1인지 assert합니다. 저장하는 `oof_v10.npz`에 `lora4_logits`를 더합니다(파일 이름은 그대로). 탐색 그리드 출력은 진단으로만 남습니다(판정에 안 씀).
  5. 셀 26(게이트): **바꾸지 않습니다.** `gate_oof_lps = [ng_oof_lp, lora_lp, deb_lp]`가 v9만 쓰므로 특화 LR 입력은 v11과 같습니다.
- 그 밖의 셀(셀 30 G2, 셀 32 Sinkhorn, 셀 34 제출)은 그대로입니다.

### 3.2 커널
- 폴더 `analysis_v13/H1_lora4_blend/kernel/`: 노트북 사본 `name-that-llm-v13-h1.ipynb`(저장소 루트 노트북과 바이트까지 같음), `kernel-metadata.json`.
- 메타데이터: `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같고, 다음만 바꿉니다.
  - `id` `blkbeansoymilk/name-that-llm-v13-h1`, `title` `name-that-llm-v13-h1`, `code_file` `name-that-llm-v13-h1.ipynb`.
  - `"is_private": true`(그대로).
  - `dataset_sources`에 `blkbeansoymilk/ntl-lora-weights-v4-echo-cv`를 더합니다(v9·DeBERTa H4·풀은 그대로).
- 파일 이름 충돌 없음: v9는 `ntl_lora_v9_*.pt`, v4는 `ntl_lora_fold*.pt`/`ntl_lora_full.pt`입니다. `find_optional`은 `/kaggle/input/**/<이름>`으로 찾습니다.

### 3.3 커널 실행 시간 (Kaggle 9시간 한도 확인)
- v11 커널 commit 실행 32.0분(`analysis_v11/v11_final/logs/kaggle_kernel_v1.log`). commit 실행의 test는 3행입니다.
- v11 LoRA 구간: fold 5개 OOF(2,699행) + test 3행이 약 3.6분(로그 1680 → 1894초)이라 추론은 초당 약 12.5행입니다.
- 늘어나는 것(추정): 모델 다시 올리기 약 1~2분, v4 OOF 2,699행 약 3.6분, full test(commit 3행) 0분. **commit 실행 약 37분**(추정).
- 채점 실행(숨은 test): v11은 제출부터 채점 끝까지 약 76~78분(v8·v9 기록). v4가 더하는 것은 OOF 약 3.6분 + 숨은 test 1회 추론입니다. v11은 숨은 test를 4B로 6번(fold 5 + full), DeBERTa로 1번 추론하므로, 1번 더해도 늘어나는 몫은 LoRA test 추론의 1/6 정도입니다. **채점 약 85~95분**(추정). 9시간 한도 안에 충분히 듭니다.
- GPU 메모리: v11과 같습니다(4B 모델을 한 번에 하나만 올림).

## 4. 실행 순서와 점검

| 단계 | 하는 일 | 통과 조건 (어긋나면 S3가 멈추고 S2에 알림) |
|:-:|---|---|
| P1 | `make_v13_H1.py`로 노트북·커널 폴더 생성, diff 출력 | diff가 3.1절 1~4번뿐. 커널 폴더 노트북 = 루트 노트북(md5 같음) |
| P2 | 로컬 셀 점검 `check_cell.py`: 노트북 셀 24·26·32(OOF 부분)의 코드를 그대로 exec. 입력은 로컬 OOF(ng·v9 = `analysis_v10/oof_v10.npz`, deb = `out/v11/H4/ntl_deb_v11h4_oof.npz`, v4 = `analysis_v4/oof_v4.npz` `lora_oof`). v4 셀의 로더·npz 저장 함수는 CPU에서 가짜 상태로 단위 점검(로더 assert, npz 키) | (a) 셀 블렌드 M1, 게이트 뒤 M2, ρ 0.35 Sinkhorn SK의 argmax가 h1lib D4B와 **2,699행 모두 같음**(SK 0.6479, M1 0.6375, M2 0.6446). (b) `lora4` 몫 0, `lora` 0.6으로 돌리면 V11과 모두 같음(SK 0.6446). (c) v4 온도 1 |
| P3 | expq `kaggle_kernel` (GPU T4, `timeout_h` 8) | 커널 complete. 로그에 "v4 LoRA OOF BA 0.5631" 근처, "submission.parquet 저장 완료". 산출물 `ntl_lora_v4_oof.npz`, `oof_v10.npz`(키 `lora4_logits` 있음), `submission.parquet` |
| P4 | **R1** `h1_r1.py`(5장): 커널 OOF를 로컬 h1lib로 잼 | 5장 R1 |
| P5 | R1 통과면 expq `kaggle_submit` (S1 미리 승인 1회) | expq done, 제출 ref |
| P6 | 부 지표: `h6_eval.py --h6 <커널 ntl_lora_v4_oof.npz>`, `sim_h6.py --h6 <같은 파일>`를 돌려 로그를 `analysis_v13/H1_lora4_blend/logs/`에 씀(그 스크립트들은 고치지 않음, 로그 안의 "H6" 군 = 커널 v4 분기). | 판정에 안 씀 |
| P7 | 채점이 끝나면 Public LB를 `kaggle competitions submissions`에서 옮김 | |

## 5. 판정 기준 (S1이 고정. 결과를 본 뒤 바꾸지 않음)

### 사전 점검 R1 (제출 조건)
- 커널이 저장한 OOF(`ntl_lora_v4_oof.npz` `oof`와 커널 `oof_v10.npz`의 ng·lora·deb)로 로컬 h1lib(`Blend`, `best_t`, `lsm`, `sinkhorn_balance`)로 잰 값:
  - **D4B 쪽(새 블렌드) SK가 0.6479 ± 0.001** (0.6469 ~ 0.6489).
  - **V11 쪽 재현 SK가 0.6446 ± 0.001** (같은 커널 OOF, ng 0.2 / v9 0.6 / deb 0.2).
- 함께 보고(조건 아님): 커널 v9·ng·deb 로짓과 로컬의 최대 차이, 커널 v4 OOF와 `oof_v4.npz`의 최대 차이·argmax 차이 수, 커널 로그의 v4 OOF BA·온도·게이트 뒤·SK(ρ 0.35) 줄.
- **R1이 틀리면 제출하지 않습니다.** S3가 S2에 알리고, S2가 S1에 escalation합니다.

### LB 판정 (Public LB, v11 0.610)
| 결과 | 조건 |
|---|---|
| **채택** | Public LB ≥ 0.612 (v11 + 0.002 이상) |
| **보류** | Public LB 0.610 ~ 0.611 (LB 잡음 안. v10~v11 비슷한 판들이 0.607~0.610) |
| **기각** | Public LB ≤ 0.609 |

- LB는 Kaggle이 보여 주는 소수 셋째 자리 값 그대로 씁니다.
- 부 지표(판정에 안 씀): SK, 게이트 뒤, G2 test 경로 Δ̄(P 6개)와 P 7개 최솟값, 목표 쌍 상호 오답(`pair_v10_v11.py` 방식, `h6_eval.py` 5장 표).
- 시간 규칙(S1 결정):
  - 05:30 KST까지 커널이 시작되지 않으면(QUEUED 등) S2가 S1에 한 줄 알립니다.
  - **09:00 KST까지 LB가 안 나오면** OOF 부 지표만으로 **'보류'**로 닫습니다.
- 커널·코드 실패가 고쳐지지 않아 R1까지 못 가면 판정하지 않고 `failed`로 보고합니다.

## 6. 승인과 자원

- S1 미리 승인(spec): **Kaggle GPU 추론 커널 1회**(`name-that-llm-v13-h1`), **제출 1회**(R1 통과 조건). 오늘 제출 한도 5회 중 1회만 씁니다.
  - expq `kaggle_submit` 요청: `"s1_decision": true`, `message`에 "v13-H1 v9 0.4 + v4 0.2 (S1 승인 v13-H1 (spec_S2_v13_H1.md, R1 통과 조건))".
- 커널을 다시 돌려야 하면(코드 버그로 실패) 그 한 번은 같은 승인 안의 재시도로 봅니다. 두 번째 실패면 S1에 묻습니다.
- 기존 파일 삭제·덮어쓰기 없음. v11 노트북, `analysis_v12/` 스크립트는 import·실행만 합니다.

## 7. 파일

| 항목 | 위치 |
|---|---|
| 설계·S3 스펙 (S2) | `analysis_v13/H1_lora4_blend/design.md`, `spec_S3.md` |
| 노트북 | `name_that_llm_v13_H1.ipynb` (생성 `make_v13_H1.py`) |
| 커널 폴더 | `analysis_v13/H1_lora4_blend/kernel/` |
| 점검·평가 | `analysis_v13/H1_lora4_blend/` (`check_cell.py`, `h1_r1.py`, `logs/`) |
| 결과 요약 | `analysis_v13/H1_lora4_blend/result.md` (S3, 판정 없음) |
| 산출물 (git 제외) | `out/v13/H1/` (`kernel_out/`) |

## 8. 판정 (S2, 2026-12-02 04:35 KST, 결과 뒤 추가. 5장 기준은 그대로)

- R1 통과: 새 블렌드 SK 0.6479, V11 SK 0.6446 (`logs/h1_r1.log`).
- 제출 ref 59217965 (커널 `name-that-llm-v13-h1` v1). **Public LB 0.605** (v11 0.610).
- 5장 기준 "기각: Public LB ≤ 0.609"에 해당합니다. **기각**입니다. v11을 유지합니다.
- 부 지표(판정 안 씀): SK +0.0033 (P 0.896, fold 3/5), 게이트 뒤 +0.0026, G2 test 경로 Δ̄ −0.0004, P 7개 최솟값 −0.0018, 8쌍 상호 오답 415 → 406. 숫자는 `result.md`에서 옮겼습니다.
