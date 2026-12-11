# v20-H15 결과(빌드): #13 q14v5 warm-start PC판 — nf4 학습, fp16 A 꼴 판정 — 빌드 · CPU 시험 PASS, PC 넣을 거리 준비(실행 안 함)

T1 "실험 v20-H15"(task_9b9f9239b880, 자기 dispatch ctx_eede0f9a67d7). design **a70da26**(결과 전), 이 파일은 빌드 커밋입니다.
PC(6p-wsl)에는 손대지 않았습니다. 실행은 S1 · W팀장이 inbox `out/orchestration/wsl/inbox/H15v20.md`로 합니다. GPU 0, Kaggle 0, 제출 0입니다.

## 판정 제안: 빌드 PASS → PC 카드 줄에 올릴 수 있음(#4 다음)
- 코드 길은 서버 CPU에서 모두 돕니다. nf4 적재 → 학습 → 저장 → fp16 A 꼴 스트리밍 → npz → 판정까지입니다.
- fp16 A 꼴 스트리밍은 A `l24_predict` 원문(keep 27)과 **비트 단위로 같습니다**(작은 몸통, 아래 표 1).
- 그래서 P0 판정 OOF를 PC에서 바로 fp16 A 꼴로 냅니다(R61). 브리프의 "PC nf4 1차 + Kaggle fp16 확인" 갈래는 PC fp16이 죽을 때의 B안으로만 남깁니다(커널 지어 둠).
- K0 · P0 결과 숫자는 아직 없습니다(실행 전).

## 기준 다시 셈(결과 전, design 2장)
| 항목 | 값 |
|---|---|
| bank `m_q14v5` B0 fold 0(540행) 단독 BA | **0.627778**(= H7 kaushik_ref `q14v5_oof_B0.npz`, argmax 일치 1.000) |
| fold 1 ~ 4 / 전체 | 0.6418 · 0.6389 · 0.6407 · 0.6241 / 0.6346 |
| 같은 방법 q8v5 · ll8v5 fold 0 | 0.6241(H10과 같음) · 0.5870 |
| bank vs 우리 A식 fp16 출력(q8v5, B0 fold 0 540행) | 행 중심 cos 최소 0.999997 → bank를 fp16 A식 기준으로 씀 |
| H14 PC fp16 탐침 128행 vs bank `m_q8v5` | cos 최소 0.999998 |

## CPU 시험 (작은 무작위 Qwen3 30층 · hidden 64 · 가짜 27층 어댑터, max_len 64, 1코어; `logs/`)
| # | 시험 | 결과 |
|---|---|---|
| 1 | 공개 f0 fp16 A 꼴: A `l24_predict` 원문(`probe_q14.py`, keep 27, final norm 켬) vs q14ws 스트리밍(keep 24 + final norm 끔, 5층 묶음) | 최대 \|Δlp\| **0.0**, cos 최소 0.9999999 |
| 2 | 둘째 어댑터: A 원문 vs 스트리밍 | 최대 \|Δlp\| 1.5e-2, cos 0.999999. A 원문은 첫 어댑터를 합치고 뺀 fp16 반올림이 남은 몸통에 합칩니다. 스트리밍은 매번 깨끗한 몸통에 합칩니다. A 진짜 실행에서 f0이 첫 어댑터인 경우와 같습니다 |
| 3 | fp16 몸통 제자리 합침(H10 길) vs 스트리밍 | **0.0** |
| 4 | final norm 켬(부록 B ll8v5 꼴) 제자리 vs 스트리밍 | **0.0** |
| 5 | nf4 학습 실행의 fp16 A 꼴 vs fp16 실행 | **0.0**(스트리밍은 디스크 가중치만 읽음) |
| 6 | **nf4 길**(bitsandbytes 0.50.2 CPU 백엔드 + accelerate 1.16.0, scratchpad 사본): 적재 → 4 업데이트 → 저장 → 스트리밍 | PASS. 작은 무작위 몸통에서 nf4 학습 꼴 vs fp16 cos 중앙값 0.93입니다. 14B 값이 아니므로 (b′) 예측에 쓰지 않습니다 |
| 7 | probe (c): 키 378(0 ~ 26층) · 순서 · shape · dtype · 값 비트 일치, keep 밖 24 ~ 26층 42개 공개 값과 비트 같음, config 바이트 같음 | PASS(fp16 · nf4 둘 다) |
| 8 | fold 길(nf4, 추가 행 → 공식 단계, 점검, 저장, fp16 A 꼴 우리 + 공개) | `== Q14WS P0 DONE … complete True` |
| 9 | full 길(`--fold -1`, 점검 없음) | `== Q14WS FULL DONE`, 파일 검사 PASS |
| 10 | `run_k0pc_h15.sh` · `run_p0pc_h15.sh`(서버 덮어쓰기 ADAPTER · XARGS) | 끝 표시 줄까지 돎. judge_k0 assert는 40행 부분집합의 B0 fold가 전체와 달라서 난 것으로, 예상대로입니다 |
| 11 | judge_k0 · judge_p0 자기 점검(진짜 기준 행 + 잡음 · 고친 30행 가짜 출력) | (a) ~ (d) 줄, P0 `pc:lp` PASS Δ +0.0556, `lp_nf4` FAIL Δ 0, `kaggle` 갈래 같은 값 |

- 못 한 것(서버에 GPU 없음): bnb CUDA 커널 위 nf4 학습 속도와 메모리, `--embed_cpu 1`(부록 B, CUDA일 때만 켜짐), fp16 GPU 스트리밍 속도. K0-PC (a) · (d)가 처음 잽니다.
- 스트리밍 RAM(실측 토큰 길이): B0 fold 0 540행 평균 146.5 토큰, bs 8 덧댐 합 80,132 토큰 → hidden 전달 **job당 0.82 GB**(fp16 5120). P0은 job 2개라 약 1.6 GB이고, PC RAM 23 GiB에 듭니다.

## 빌드한 것
| 파일 | 내용 |
|---|---|
| `q14ws.py` | H10 `q8ws.py` 복사. 학습 루프 · 손실 · 묶음 · 옵티마 · 저장 꼴은 그대로입니다. 더한 것: `--quant nf4\|fp16`(bnb NF4, compute fp16, double quant 끔), `--keep 24 --no_final_norm 1`, keep 밖 LoRA passive 저장, `--embed_cpu`, `astyle_stream`(층 묶음 fp16 A 꼴), `--fold -1`(full), `--name`, `--max_len`(smoke만), ids · y를 numpy 유니코드로 저장(H14 PC pandas 3 object 문제) |
| `judge_k0.py` | (a) peak ≤ 11.3 (b) fp16 cos 최소 ≥ 0.999 (b′) nf4 cos 중앙값 ≥ 0.999 · argmax ≥ 0.95(fp16이면 최소 ≥ 0.999) (c) (d) stop · hard 식, 실패 갈래 안내. ntl_eval이 필요 없어 PC에서 돎 |
| `judge_p0.py` | H10 judge_p0 꼴 + `--source pc\|kaggle`, `--key lp\|lp_nf4`, 참고 BA(lp · lp_nf4 · lp_pub_fp16) |
| `probe_q14.py` · `pipe.py` | Kaggle 확인 스크립트(H7 `probe_v5.py`의 `l24_probe` 몸통 바이트 그대로, A q14v5 줄 keep 27 · bs 8), A 셀 11 바이트 그대로 |
| `build_kernels.py` → `kernel_q14fp16chk/` | 슬러그 `blkbeansoymilk/ntl-v20-h15-q14chk`, 입력 대회 + `dhruvtibarewal/nlm-l24-adapters-v5` + **우리 `blkbeansoymilk/ntl-v20h15-q14ws`(S1이 P0 뒤 어댑터를 올려야 함)** + 모델 `qwen-lm/qwen-3/Transformers/14b-base/1`, T4×2, stop 0.45h. **push 안 함**. `build_record.json`, `l24_diff.txt` |
| `run_k0pc_h15.sh` · `run_p0pc_h15.sh` | PC nohup, `timeout`, `HF_HUB_OFFLINE=1`, 끝 표시 `== K0PC EXIT` / `== P0PC EXIT`, `CARD=q14\|ll8`, P0은 `STOP_H` · `HARD_H` · `FOLD`(−1 = full) |
| `run_k0pc_ll8.sh` · `run_p0pc_ll8.sh` | 부록 B(#5 ll8v5 fp16, 임베딩 CPU, 제자리 A식) |
| `smoke_make.py` | CPU 시험 재료 |
| inbox `out/orchestration/wsl/inbox/H15v20.md` | H14v20 꼴: 왜 · 순서 · 코드 · 넣은 파일 md5 · 할 일 · 외부 자료 칸. **S1이 넣을 때 rsync** |
| 시작 어댑터 `out/v20/H15/adapters_v5/` | q14v5 · q14v5_f0..f4(각 179.7 MB) + ll8v5_f0(130.9 MB), 합 1.2 GB. md5는 inbox |

- 데이터셋 사본 재사용: H14 때 받은 것은 q8v5 폴더뿐이었습니다(`out/v20/H14/adapters_v5/`). 그래서 q14v5 · ll8v5는 `kaggle datasets download -f`로 파일만 받았습니다.
- PC 베이스: `/home/linux/jw/models/Qwen3-14B-Base`(rev 0b0bd373)가 이미 있어 받지 않습니다. inbox에는 "없으면 df 먼저 → hf download" 줄을 넣었습니다.

## 시간 · 장부 (design 6장 그대로, 추정)
- K0-PC 0.15 ~ 0.25h(stop 0.3h). P0 약 1.8 ~ 2.4h(빌드 stop 2.9 / hard 3.0, K0 (d)로 고침). 나머지(f1 ~ f4 + full) 약 9.2 ~ 12.2h. Kaggle 0.
- 순서: #4(v20-H14) PASS → #4 나머지 → #13 K0 → P0. #4 FAIL · 묶음이면 바로 #13.

## 위험(추정)
- **(b′) nf4 충실도**: 14B nf4와 fp16의 행 중심 cos는 모릅니다(작은 몸통 값은 쓸 수 없음). 중앙값 0.999를 못 넘으면 부록 B로 갑니다.
- 3060 nf4 학습 속도: v18-H4 실측 0.82 s/행(27층, attention LoRA) 근처로 봅니다. 7 모듈 LoRA라 조금 더 걸릴 수 있습니다.
- fp16 A 꼴은 A의 bf16 다시 하기(hs 비유한 배치)를 따라 하지 않고 비유한 수만 셉니다(`astyle.nonfinite`). 0이 아니면 판정 전에 Kaggle 확인 커널로 봅니다.

## S1에 제안하는 hypotheses_v20 v20-H15 줄 (S1이 고침)
> **빌드 PASS(design a70da26, 빌드 06d2c5e)**: q14ws.py(nf4 학습, keep 24 + final norm 끔 = A keep 27, fp16 A 꼴 층 묶음 스트리밍 = A l24_predict 원문과 비트 일치 0.0), K0 (a) ≤ 11.3 GiB (b) fp16 cos 최소 ≥ 0.999 (b′) nf4 cos 중앙값 ≥ 0.999 · argmax ≥ 0.95, P0 Δ ≥ +0.010 vs **0.6278**(T1 다시 셈). inbox H15v20.md(어댑터 1.2 GB md5, PC 베이스 있음), run_k0pc_h15.sh · run_p0pc_h15.sh, 부록 B ll8v5 fp16 스크립트, Kaggle 확인 커널 `ntl-v20-h15-q14chk`(PC fp16 실패 때만, 데이터셋 ntl-v20h15-q14ws 필요, push 안 함). 넣는 때: #4 PASS → #4 나머지 뒤 / #4 FAIL · 묶음이면 바로.

## 삭제함
- scratchpad CPU 시험 산출물 `h15smoke/`(작은 모델 · 가짜 어댑터 · 출력)와 `h15judge/`, smoke용 bitsandbytes · accelerate 사본(`bnbpkg/`, `bnbdl/`), 조각 파일 `h15parts/` — 합 **약 200 MB**(108 MB + 0.8 MB + 70 MB + 23 MB + 44 KB).
- 남김: `out/v20/H15/adapters_v5/`(1.2 GB, PC에 넘길 시작 어댑터. P0 FAIL이면 지움, design 10장), `logs/`(smoke 로그 52 KB).
