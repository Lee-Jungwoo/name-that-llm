# v20-H1 결과: AK2 바꾸기 판 없음(구조 다름) + K2b(N 20k) 빌드 PASS (CPU만, GPU 0, push·제출 없음)

작성: T1 "실험 v20-H1" (task_a716f36da08c, dispatch ctx_2d6afaa7bf8f), 2026-12-10 05:xx KST.
design 커밋: **8c4f4c3**(결과 전). 비교 기준 줄: v20 = Av20c(`ntl-v19-h3-av20c` v1, LB 0.729).

## 0. 한 줄씩
- **구조: 다름.** A의 27B 칸(GSQ-27B)은 GSQ 3비트 몸통, 끝 8층(56 ~ 63)에만 LoRA, 8깊이 평균 풀링 40,960차원 머리 2개입니다. K2는 NF4 몸통, 64층 모두에 LoRA, 마지막 토큰 머리 1개입니다(design 1장 표). 같은 것은 라벨 18개 알파벳 순서뿐입니다.
  - 그래서 **`kernel_AK2`(칸 바꾸기)는 만들지 않았습니다.** 블렌드(D″ 계열) 판도 짓지 않았습니다(R47).
- **GSQ는 공식 2,699행을 모두 학습했습니다**(`final.json` `official_holdout_rows 0`, `COMPLETE.json` `official_OOF_available false`). 그래서 "A 27B 칸의 같은 행 BA"는 학습 안 점수로만 얻을 수 있습니다. 이 점수는 GSQ 쪽으로 치우치므로 비교가 보수적입니다(design 1.1). 그 점수를 내는 커널 `kernel_gsqf0`를 빌드만 했습니다(GPU ≤ 0.3h, 추정).
- **K2b 행 목록**: 20,000행 = K2 8,000행(바이트 같은 값·순서) + 12,000행 더. md5 `8d084809742e02f2025430de41297568`, ids md5 `2c85c17bbee24b87a6cdd3d900987b48`, 뒤 12,000 ids md5 `937b28618e257ad228bc9ffd33d34af7`.
- 데이터셋 **`blkbeansoymilk/ntl-v20t-data` 새 판**(12-10 04:3x, ready)에 `rows_k2b.parquet`·`rows_k2b_summary.json`을 더했습니다. 다시 받아 확인한 결과 `rows_v20t.parquet` md5 `51b4b2fa…`, `folds_cand.csv` md5 `5f9509f7…`로 **K2가 읽는 파일은 바이트 그대로**입니다.
- **K2b 커널**(`ntl-v20-h1-k2b-s1`·`-s2`·`-fin`)과 요청서를 빌드했습니다. CPU 점검 **33 PASS**(`logs/test_build.log`). **내지 않았습니다.**
- **시간**: K2b-c P0는 13.28h(R8″ 보수 15.68h)입니다. 새 주 장부는 K2 P0 9.67 + K2 끝 2.49 + K2b-c P0 13.28 + K2b-c 끝 2.49 = **27.93h ≤ 30h**입니다(R8″ 보수 35.13h). K2b-f(처음부터 20k)는 35.21h라 **들지 않습니다.**

## 1. 구조 확인 (design 1장 표 그대로, 근거 파일)
- Av20c 셀 16 `GSQClassifier`: `quant_method == "compressed-tensors"`, `num_bits == 3`, `group_size == 128`, `rank = 16 if layer >= 56 else 0`, `self.depths = [8, …, 64]`, `self.plain = self.centered = nn.Linear(40960, 18)`.
- 셀 19 `load_final`: `status == "TRAINED_FULLTEXT_GSQ3_PUBLIC119899_OFFICIAL2_EPOCHS"`, `lora_target_layer_indices == list(range(56, 64))`, 키 `backbone.…`.
- 셀 21 `gsq_stage.run`: `plain_logits`만 확률로 씁니다(centered는 A에서 안 씀).
- 셀 23 `infer.py`: `--gsq_share 0.0325`, 시작 마감 RUN_LIMIT − 9,000 s, 상한 5,400 s, 일치 < 0.30이면 안 씀.
- 자산 `gsq120k-trained/gsq120k-inference/gsq/final.json`: rank 16, alpha 32, `official_fit_rows 2699`, `official_holdout_rows 0`, `official_epochs 2`, `external_rows 119899`, `quantization "authentic GSQ3 main weights/group128; original4bit embedding/group64"`. `COMPLETE.json`: `final.safetensors` sha256 `979758c3…`, 64,605,840 B, `official_OOF_available false`.
- K2: `d27b.py` 1 ~ 13행·292 ~ 327행(NF4, PEFT 키 훅, `score` 마지막 진짜 토큰), `t27b.py`(같은 키로 학습·내보내기).

## 2. R47 길 (K2 P0 결과 뒤, S1 결정)
1. K2 P0 `k2_fold0_v20t.npz`(414행, 정직)가 나오면, S1이 `req/gsqf0.json`(expq `kaggle_kernel`, `ntl-v20-h1-gsqf0`, GPU ≤ 0.3h 추정)을 냅니다.
2. `out/v20/H1/gsqf0_out/gsq_fold0.npz`(ids·y·logits·labels, K2 npz와 같은 꼴)를 `tools/eval/ntl_eval.py`로 같은 414행에서 짝 비교합니다.
3. K2 정직 BA > GSQ 학습 안 BA이면 LB 길을 엽니다(R47). ≤이면 "판단 불가"로 적고 길을 열지 않습니다(design 1.1, 결과 전 고정).
- 참고: A 채점 실행에서 GSQ가 실제로 도는지 알 수 없습니다(v19-H8: 판독기 끝 > 4.5h이면 건너뜀). 이 비교는 판독기 품질만 봅니다.

## 3. K2b 행 목록 (`logs/rows_k2b.log`, expq `v20_h1_rows_k2b` 26초, 최대 RSS 2.25GB)
| 항목 | 값 |
|---|---|
| 거름 뒤 새 행 / 판 20 행 | 99,877 / 213,943 (rows_v20t.py와 같음) |
| 합 | 20,000 = 새 12,500 + 다시 보기 7,500 |
| 뒤 12,000 | 새 7,500 + 다시 보기 4,500 |
| 새 행 라벨당(누적) | GPT·Claude 9라벨 1,259 ~ 1,260, gpt-5.5 250(모두 씀), panels 라벨 140, gemini-3.7-flash 76(가용 전부), kimi-k3 0 |
| 라벨당 합 | 416(kimi-k3) ~ 1,677 |
| 평균 글자 수 | 전체 745.2, 뒤 12,000 742.7 (train 755) |
| 출처(뒤 12,000) | 61곳, 위 셋: ystsuji union 3,896 · kaanefekeles 1,575 · prvsiyan extended 1,296 |
| 라이선스(전체) | CC BY 4.0 계열 9,492 · CC BY-SA 4.0 계열 7,835 · CC0 2,673 |
| 앞 8,000 = K2 | `first8000_equals_k2: true`(빌드 assert + 시험) |

## 4. K2b 커널 (`build_k2b.py`, 내지 않음)
| 커널 | 붙이는 것 | CONFIG | 요청서 |
|---|---|---|---|
| `ntl-v20-h1-k2b-s1` | 대회, 휠(lightningv08 assets), 묶음, ntl-v20t-data, **K2 `ntl-v20-t-s2`**(ckpt_pool) = 5개 | `resume: false`, `start_adapter: ckpt_pool`, pool2(eff 32, 5e-5 / 1.5e-4, 곡선, ckpt_pool 내보냄) → off14(eff 16, 2.5e-5 / 1e-4, EMA 0.95), fold0 414행 평가 | `req/k2b_s1.json` |
| `ntl-v20-h1-k2b-s2` | 같은 4개 + `ntl-v20-h1-k2b-s1` | `resume: true` | `req/k2b_s2.json` |
| `ntl-v20-h1-k2b-fin` | 같은 4개 + `ntl-v20-h1-k2b-s2` | `start_adapter: ckpt_pool`, 공식 2,699 1 epoch EMA 0.95, `final_export` | `req/k2b_fin.json` |

- 실행기 `k2b_launch.py`: `rows_k2b.parquet`의 md5를 확인하고(`8d084809…`), order ≥ 8,000인 행만 `/kaggle/working/k2b_data/rows_v20t.parquet`로 씁니다. 그다음 `t27b.find_data`만 그 폴더로 돌리고 `t27b.main`을 부릅니다.
- **CPU 점검 33 PASS**(`test_build.py`, out/venv_torch):
  - 정적 점검: d27b·t27b·실행기 셀이 바이트 같음, 셀 컴파일, 비공개·인터넷 끔·docker 고정 없음·입력 5개, CONFIG 제어 칸.
  - 실제 행 파일 점검.
  - v20-T의 가짜 작은 판독기로 끝까지 돌림:
    - K2 → ckpt_pool.
    - k2b-s1: ckpt_pool에서 시작하고, K2의 낡은 state.pt는 무시합니다. 뒤 행만 받고, 바로 멈춰도 가중치 = ckpt_pool입니다.
    - k2b-s2: 이어서 pool2 + off14를 끝냅니다. 곡선 점 4개, ckpt_pool, fold 0 npz가 나옵니다.
    - k2b-fin: final_adapter가 PEFT 키로 나옵니다.
    - md5가 틀리면 멈춥니다.
  - gsqf0: 셀 16 ~ 21이 바이트 같음, 입력 2개. 가짜 입력과 가짜 gsq_stage로 실행 셀이 돌고, 미끼 train.csv를 피합니다.
- **내기 직전 할 일**: `build_k2b.py --pool-src <ckpt_pool을 낸 K2 세션 슬러그>`를 다시 돌립니다(t27b 최신 바이트, R45 새 슬러그 반영). 그다음 `test_build.py`를 다시 돌립니다.
  - 쿼터가 모자라면 `--max-order`로 뒤 행을 자릅니다. K2 P0·끝 뒤 남는 17.84h에 드는 뒤 행 상한은 약 14,295행이라, 12,000은 그 안에 듭니다(`logs/k2b_budget.log`).

## 5. 시간 (`logs/k2b_budget.log` 원문)
```
K2 P0 (풀 8,000 + off14 2,285): 학습 10,285행 9.29 h + 곡선·평가 0.27 h, 세션 2, 합 9.67 h (R8 보수 12.07 h)
K2 끝 (공식 2,699): 학습 2,699행 2.44 h + 곡선·평가 0.00 h, 세션 1, 합 2.49 h (R8 보수 3.69 h)
K2b-c P0 (뒤 12,000 + off14): 학습 14,285행 12.90 h + 곡선·평가 0.27 h, 세션 2, 합 13.28 h (R8 보수 15.68 h)
K2b-c 끝 (공식 2,699): 학습 2,699행 2.44 h + 곡선·평가 0.00 h, 세션 1, 합 2.49 h (R8 보수 3.69 h)
K2b-f P0 (20,000 + off14): 학습 22,285행 20.12 h + 곡선·평가 0.27 h, 세션 3, 합 20.56 h (R8 보수 24.16 h)
새 주 30 h 장부: K2 P0 + K2 끝 + K2b-c P0 + K2b-c 끝 = 27.93 h (R8 보수 35.13 h)
K2b-f 길: K2 P0 + K2 끝 + K2b-f P0 + 끝 = 35.21 h (R8 보수 43.61 h)
```
- design 2.4의 손 셈(K2b-f 20.55h, 장부 27.8h)과 소수 둘째 자리만 다릅니다. 로그 값을 씁니다.
- R46으로 K2-s1을 지난 쿼터에서 돌린 만큼 새 주 장부가 줄어듭니다.

## 6. 판정 제안
- AK2: **만들지 않음**(구조 다름, 실패 기준 1에 해당). K2의 LB 길은 R47 비교(2장)를 통과할 때만 엽니다.
- K2b: **빌드 PASS, 대기**. K2 P0 PASS 뒤 S1이 `req/k2b_s1.json`을 냅니다(다시 빌드 뒤). K2b 판정 틀은 design 2.5입니다.
- 판정 입력 줄: 없음(학습·채점 결과 없음, CPU 빌드 카드).

## 7. 삭제함
- 없음. 이 카드는 체크포인트·캐시를 만들지 않았습니다.
- `out/v20/H1/rows/`(9.9MB)와 `out/v20/H1/data/`(14MB, 올린 폴더)는 K2b 행의 원본이라 남깁니다.
- scratchpad 조회 파일(GSQ json 2개, 확인용 다운로드)은 커밋하지 않았습니다.
