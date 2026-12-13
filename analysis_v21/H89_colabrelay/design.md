# v21-H89 Colab 이어 하기 판독기: Llama-3.2-3B NF4 LoRA 18-way, 정직 5 fold OOF — design (결과 전)

T1 카드(S1 12-14 04:4x, task_15fd88673938 / 자기 dispatch ctx_283f77ba366f). 근거: 오케스트레이터 04:44 "받은 Colab T4를 카드 없다고 놓지 말 것"(R84 조정판: 무료 줄은 채움), R10(5 fold 큰 판독기 수).

- **R84 (a) E × p(LB) ≈ +0.0004**(추정):
  - PASS 때 Bn 위 nested Δ는 약 +0.009, LB로는 약 +0.004로 봅니다(대리 → LB 비 0.5, H85와 같은 셈).
  - p(PASS) ≈ 0.1입니다. 같은 Llama 계열 큰 판 v16-H5(Llama-3.1-8B, v18 기준 위 nested +0.0007)가 약했고, 3B는 그보다 작습니다. 그래도 A 안에서 Llama 몫은 ll8v5 하나(S10 무게 1 / 10.5)뿐이고, 판독기 자료(Open Pool Stage 1 + B0 fold)는 v16-H5와 다릅니다.
- **R84 (b) 검정력 줄**: 기대 대리 Δ +0.003 / 2 SD 약 0.0086 ≈ **0.35**.
- Colab 무료 줄이라 R84 "무료 줄은 E × p가 작아도 채움, 큰 순"을 따릅니다. 이 카드는 세션을 놓지 않기 위한 대기 카드입니다(R90).
- 가설 한 줄: A · Avkir 입력에서 몫이 가장 작은 계열(Meta **Llama-3.2**) 3B 베이스로, H85와 같은 2단 학습 틀의 18-way 판독기를 우리가 학습합니다. 그 정직 5 fold OOF를 Bn에 nested로 더하면 2 SD 넘게 오릅니다.
- 바꾸는 요소 하나: **판독기 베이스 계열 · 크기**(H85 Gemma-2-9B → Llama-3.2-3B). 학습 자료 · fold · 틀 · 판정은 H85와 같습니다. T4 때문에 달라지는 것: fp16 autocast + GradScaler(bf16 없음), sdpa 주의, 1h 단위 이어 하기.
- 비교 기준 줄(R18): **v22 = Avkir(kirilltym V27 사본, LB 0.737, 12-14 04:4x)**. 대리 바탕은 R78 A 눈금 **Bn = log_softmax(B/3)**입니다(H85와 같은 바탕). Avkir 위 단계로 넣는 길(R94 · R88)은 PASS 뒤 S1 몫입니다.
- **R79 해당 없음**: 행마다 따로 점수를 매기는 판독기이고, 묶음 특징이 없습니다.

## 1. 베이스 고르기 (task 후보 셋)
| 후보 | A · Avkir 안 같은 계열 | 고름 | 까닭 |
|---|---|---|---|
| Qwen3-4B-Base | Qwen3.8-27B GSQ, q14v5 · q8v5 · n14b · q25_14, 입력 qwen-3 4b-base · 8b · 14b · embedding 8b | 아니오 | A의 주 계열(토크나이저 · 사전학습 자료 같음) |
| **Llama-3.2-3B** | ll8v5(Llama-3.1-8B LoRA) 하나, S10 무게 1 / 10.5 | **예** | 셋 중 A · Avkir 몫이 가장 작음 · H85(Gemma)와 안 겹침 · fp16에서 넘침 보고 없음 |
| Gemma-2-2B | 없음 | 아니오 | task: H85(Gemma-2-9B, PC)와 겹치지 않는 계열. fp16 넘침 위험(H85 worker) |

- **외부 가중치**: Meta `Llama-3.2-3B` 공식 사전학습 base입니다. 공식 저장소 `meta-llama/Llama-3.2-3B`(rev `13afe512`)는 HF gated이고 VM에 토큰이 없습니다. 그래서 **바이트가 같은 공개 사본 `unsloth/Llama-3.2-3B` rev `d4446454d87d51aa42e1fb174f25acc5f8762331`**에서 받습니다.
  - 조각 둘의 sha256이 공식 LFS 값과 같습니다(PC 토큰으로 공식 `get_paths_info` 조회, 12-14 04:5x).

    | 조각 | 크기 | sha256 |
    |---|---|---|
    | model-00001-of-00002 | 4,965,799,096 | `584d8d3e3f82f7964955174dfe5e3b1cf117a9d859f022cfdf7fcb884856e002` |
    | model-00002-of-00002 | 1,459,729,952 | `4719a04514ec2f060240711b7c33ab21187cac730ecaba3040b7a0fd95a9cefb` |

  - VM이 받은 뒤 같은 sha256을 확인합니다(다르면 FAIL).
  - tokenizer.json은 unsloth 판(17,209,920 B, sha256 `6b9e4e7f…537b`)이고, 공식(9,085,657 B)과 직렬화가 다릅니다(어휘는 같다고 봄, 추정). 학습 · 추론이 같은 파일을 쓰므로 판독기 안에서는 일관됩니다. Kaggle 판에서도 같은 파일을 씁니다.
  - 라이선스: **Llama 3.2 Community License**(재배포 때 "Built with Llama" 표기 · 라이선스 동봉). 남이 학습한 가중치 · 어댑터는 쓰지 않습니다.
- **R73 grep**(hypotheses_v20 · v21, `5d9a40c` 기준): "Llama-3.2" 줄은 v21-H89(이 카드)뿐입니다. Llama 계열 닫힌 줄은 v16-H5(Llama-3.1-8B, v18 위 nested +0.0007, 묶음)입니다. 우리가 학습한 Llama-3.2 판독기 줄은 없습니다.

## 2. 자료 (H85와 같은 파일, 새로 만들지 않음)
- **Stage 1 = `out/v21/H85/data/h85_s1.parquet`**(sha256 `ccfbf79f90ad62a3084f2793c693997ba9ae6842c1054216a8d24937e31d1136`): Open Pool 표본 45,000행(라벨당 2,500), train.csv 행 0, 모든 fold에 정직합니다. 거르기 규칙은 H85 design §2와 같습니다. 'dev' 900행은 pool 감시용입니다.
- **Stage 2 = train.csv(sha256 `40a22ce8…7707`), B0 prompt 묶음 fold** `out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz`(sha256 `299bdef9…`, v19 · v20 fold 파일 = cq_base fold). fold k 모델은 fold ≠ k 행만 학습합니다(누수 0).
- VM에 올리는 것: 위 셋 + 코드. 받기는 base 6.4 GB(세션당 ≤ 15 GB 안).

## 3. 학습 (`h89_train.py` = H85 `h85_train.py` + 아래 바꿈)
- 몸통: Llama-3.2-3B **28 / 28층 전부**(3B라 자르지 않음), nf4 double quant, **compute fp16**, sdpa. BOS를 붙이고 max_len **256**(H85 덧붙임 A1과 같음), 오른쪽 padding, pad = eos.
- LoRA r 16 / α 32 / dropout 0.05, q · k · v · o 28층(112개, fp32). 머리: 가림 평균 풀링(fp32로 더함) → fp32 Linear(3072, 18). CE, 라벨 스무딩 0.05. AdamW(wd 0.01), clip 1.0, **fp16 autocast + GradScaler**, gradient checkpointing, seed 89, **bs 4**, warmup 5 % 뒤 선형 lr 축소.
- **Stage 1**(공유): lr 1e-4 · 머리 5e-4. pool 표본을 저장 순서(라벨 번갈아)대로 돌립니다.
  - **시간 맞춤**(한 번만, 첫 세션 20스텝 뒤 s/스텝으로 정해 장부에 고정): Stage 1 스텝 = min(1 epoch 11,025, max(1,500, (420분 − 세션 부대 60분 − Stage 2 · 점수 추정) / s/스텝)).
    - 420분 = 승인 8h에서 1h 여유를 뺀 일의 GPU 예산입니다.
  - **점검 다섯**(12.5 · 25 · 50 · 75 · 100 %): train.csv 고정 감시 900행(라벨당 50, seed 85 — H85와 같은 행) BA18과 pool dev 900행 BA18을 잽니다.
  - **R1′ 곡선 출구**(H85와 같음): 50 % BA < 12.5 % BA + 0.04이면 Stage 1을 거기서 끝냅니다.
  - 끝 산출: `s1_lora_head.pt`와 `s1_train_logits.npz`(Stage-1 판독기로 2,699행 전부, 정직 참고 줄).
- **Stage 2**(fold마다): Stage-1 가중치에서 새 AdamW로 시작합니다. lr 5e-5 · 머리 2.5e-4, fold ≠ k 행(약 2,159)을 **2 epoch**(1,080스텝) 돌리고, perm seed는 89 + k + 100 · epoch입니다.
  - 점검은 50 % · 100 %(fold k 검증 BA18)입니다. 늘 마지막 가중치를 씁니다.
  - 산출: `fold{k}.npz` + `fold{k}_lora_head.pt`.
- 학습 중간 점검(단독 BA)은 Stage 1 다섯 + fold마다 둘 = 15번입니다(spec ≥ 4).

## 4. 이어 하기 (1h 단위 · 끊김 대비)
- **장부** `ledger.json`(서버 `out/v21/H89/state/`, VM `/content/h89/out/`): 단계(`s1` → `f0` … `f4` → `done`), 단계 안 스텝, s1 총 스텝(고정 뒤), s/스텝, 곡선, 체크포인트 번호와 sha256, 세션 기록.
- **체크포인트** `ckpt.pt`: LoRA · 머리 가중치(fp32), AdamW 모멘트(bf16, 범위 때문에 fp16 아님), GradScaler, 단계 · 스텝. 약 75 MB입니다.
  - **8분마다**, 단계 끝, 시간 끝에 원자적으로 씁니다(tmp → rename). 그다음 장부에 sha256을 적습니다.
- **청크** 하나 = VM 스크립트 한 번 = 최대 55분입니다(스스로 멈춤 52분: 체크포인트 저장 뒤 `CHUNK END`).
  - 같은 VM이 살아 있으면 서버 relay가 다음 청크를 곧바로 띄웁니다(base는 VM에 이미 있어 다시 받지 않음).
  - "세션 받으면 올리고 놓지 않음": 일이 끝나거나 GPU 합 8h에 닿을 때까지 청크를 잇습니다.
- **서버 relay** `relay_h89.sh <세션>`(H24 worker가 nohup으로 띄움):
  1. 서버 `state/`의 장부 · 체크포인트 · `s1_lora_head.pt`와 코드 · 자료를 올리고 VM에서 sha256을 대조합니다(올리기는 3번까지 다시 시도).
  2. VM 스크립트를 떼어 띄웁니다(Popen, 새 세션).
  3. **3분마다** 장부를 읽습니다. 체크포인트 번호가 바뀌었으면 체크포인트 · 산출물을 서버 `state/`로 받습니다(sha256 확인 뒤 교체). 끊긴 세션에서 잃는 것은 최대 약 11분입니다.
  4. 세션이 사라지면(404 · 401, 연속 3번 실패) `RELAY LOST`를 남기고 끝냅니다. 다음 세션에서 같은 명령으로 이어 합니다.
- Drive 대신 서버를 저장 자리로 씁니다. `colab drivemount`는 OAuth 동의가 필요할 수 있어 시험하지 않았습니다(H24 줄의 저장 자리 = 서버 `out/`).
- 다섯 fold가 모두 오면 서버가 `h89_oof.npz`를 짓습니다(`assemble` 단계, CPU 초 단위). 끝 표시는 relay.log의 `== H89 RELAY ALL DONE`입니다.

## 5. 판정 (`judge_h89.py` = `judge_h85.py`에서 경로 · 이름만 바꿈; 결과 전 고정)
- 주 줄: `h89_oof.npz`(5 fold 정직)의 log_softmax를 Bn에 nested로 더합니다. 격자는 0 ~ 3 / 0.05이고, 바깥 fold k마다 fold ≠ k에서 BA로 w를 고릅니다. **5 fold가 다 모여야 판정합니다.**
- 판정은 위에서부터 차례로 적용합니다.

  | 판정 | 조건 |
  |---|---|
  | **PASS** | Bn 위 nested Δ ≥ **2 SD** ∧ 95 % 아래 끝 > 0 ∧ Bnl 위 Δ > 0 ∧ G3 ρ ≥ 0.5 ∧ 단독 BA ≤ 0.76(누수 가드) |
  | **미결(예산 부족)** | PASS가 아니고, Stage 1 감시 BA 곡선 마지막 1/4(75 → 100 %) 오름 > +0.02 |
  | **묶음** | 그 밖에 Δ > 0 |
  | **기각** | Δ ≤ 0, 또는 GATE-FAIL |

- 함께 적음(판정 밖): spec 틀 표시(Δ ≥ +0.007 ∧ 아래 > 0), Cq 위 Δ, 단독 · fold별 BA, err φ, Bn 틀린 행 정답률, 참고 줄 Stage-1만, H85(Gemma-2-9B) 결과와 비교, **H85 OOF와 함께 더한 줄**(H85가 먼저 끝나면, 참고).
- R12: 판정 문턱 · 멈춤 규칙은 결과를 본 뒤 바꾸지 않습니다.

## 6. 시간 · 자원 (추정)
- s/스텝(bs 4 · 256토큰, T4 nf4 fp16, grad ckpt)은 약 0.8 ~ 1.2 s로 봅니다(3B × 1,024토큰 × 6 FLOP × 1.33 ≈ 25 TFLOP/스텝, T4 실효 약 25 TFLOPS, 추정).

  | 단계 | 분(1 s/스텝일 때) |
  |---|---|
  | 세션마다 부대(올리기 · bnb · base 받기 6.4 GB · 적재) | 약 8 |
  | Stage 2 다섯 fold(5 × 1,080스텝 + 점수) | 약 100 |
  | Stage 1(시간 맞춤) | 약 210(≈ 12,600스텝 → 1 epoch 11,025에서 멈춤 → 약 185) |

  - 합은 약 5h이고, 청크 약 6개 · 세션 1 ~ 6개입니다.
- 승인: Colab T4 무료 세션 여러 개(합 ≤ 8h, relay가 서버 장부로 셈하고 넘으면 띄우지 않음), 받기 ≤ 15 GB/세션(6.4 GB), 서버 CPU ≤ 1h(dry-run · 판정), 제출 0.

## 7. PASS일 때 Kaggle 판 길 (설계만, S1 몫)
- 칸: Avkir 위 단계 하나(R94). fold 어댑터 5개(5 × 약 37 MB)의 test 로짓을 평균해 log_softmax로 바꾸고, nested w 평균으로 더합니다.
- 베이스는 Kaggle Models 공식 Llama-3.2-3B(또는 같은 sha256의 우리 데이터셋)입니다.
- R43 장부(추정): T4 nf4 fp16 약 0.04 s/행 × 4,000행 × 5 fold ≈ 15분.
- 그 전에 R80 CPU dry-run과 R88 덮개 탐침을 합니다.

## 8. 삭제
- 판정 뒤 지움: `state/ckpt.pt`(재개용), dry-run 산출(`out/v21/H89/dry*`).
- 남김: `s1_lora_head.pt` · `fold*_lora_head.pt`(최종 가중치), npz · 곡선 · 장부 · 로그.
- VM은 세션이 끝나면 사라집니다.

## 덧붙임 A1 (12-14 05:0x, 실제 세션 전 — 결과 없음)
- **R80 꼴 CPU dry-run 통과**(`dryrun_h89.sh`, 로그 `logs/dryrun_h89.log`).
  - 가짜 colab CLI(`out/v21/H89/dry/fake_colab.sh`: exec는 이 서버에서 돌고, upload · download는 복사)와 작은 무작위 Llama(3층, 실제 unsloth 토크나이저 rev d4446454)를 썼습니다. 청크는 1분입니다.
  - 확인한 길: 올리기 sha256 → 청크 셋(Stage 1 점검 · R1′ 출구 작동) → **세션 사라짐**(`RELAY LOST`, 종료 3) → 새 VM(빈 폴더)에 서버 상태 올리기 → ckpt에서 이어 감(Stage 1 끝 점수 → fold 0 ~ 4, fold마다 청크 두 개로 끊겨 이어 감) → `TRAIN DONE` → `assemble_h89.py`(sha256 · 행 덮개 assert) → `== H89 RELAY ALL DONE` → `judge_h89.py --dry`가 판정 입력 줄 꼴까지 냄.
- dry-run이 잡은 버그 둘을 고쳤습니다(코드 길만, 문턱 · 학습 규칙은 그대로).
  1. `opt.state_dict()`의 param 상태 dict가 살아 있는 최적화기 상태와 같은 객체였습니다. 그래서 bf16 변환이 학습 중 모멘트를 바꿨습니다(`expected dtype BFloat16`) → 사본을 만들어 바꿉니다.
  2. 점수 시간 추정이 청크 하나보다 길면 매 청크가 진행 없이 끝났습니다(dry의 느린 s/스텝에서 남). → 아직 한 스텝도 안 돈 청크는 추정과 상관없이 점수를 매깁니다(하드 timeout +5분이 막음). relay는 진행 없는 청크가 셋 이어지면 `RELAY FAIL`로 끝냅니다.
- dry-run이 못 덮는 것: nf4 · CUDA · fp16 GradScaler 길, 실제 `colab upload/download/exec`(H24 줄에서 같은 CLI로 돌았음), HF 받기 6.4 GB.
  - 실패는 첫 청크의 `== H89 VM FAIL` / `RELAY FAIL`로 바로 드러납니다. 그때 세션은 H24가 다른 카드에 씁니다.

## 덧붙임 A2 (12-14 07:4x, S1 "PC 빔 — fold 나눠 PC에서도"; fold 결과 0개 — 결과 전)
- 상태: Colab 세션 `ntl-v21h24p`(05:10 ~)의 청크 3, Stage 1 step 약 9,000 / 11,025입니다. 감시 BA18 곡선은 0.3411 → 0.4300 → 0.4411(50 %, R1′ 통과) → 0.4967(75 %)입니다. fold는 아직 0개입니다.
- **fold 배정(결과 전 고정)**: **Colab = fold 0 · 1 · 2, PC 3060 = fold 3 · 4**. 둘 다 Colab Stage 1 끝 가중치 `s1_lora_head.pt`(sha256은 장부)에서 시작합니다. 겹치는 fold는 없습니다.
  - 방법: 실행 폴더의 `folds.txt`가 그 실행의 fold 목록입니다(없으면 다섯 모두). Colab VM에는 새 `h89_train.py`(sha256 `0a6df682…`)와 `out/folds.txt` = `0,1,2`를 07:41에 올렸습니다. 지금 도는 청크 3(옛 코드, 이미 적재됨)은 그대로이고, 청크 4부터 새 코드를 씁니다.
  - 옛 코드도 Stage 1 끝에 f0으로 가므로 배정과 어긋나지 않습니다.
- PC: `run_pc89.sh`. 받기 6.4 GB(sha256 = 공식) → `out/v21/H89/pc_in` 기다림 → GPU 빔 기다림 → `h89_train.py --dtype bf16`(nf4 compute bf16, GradScaler 없음) · max_len 256 · bs 4(H77 교훈) · 시간 끝 3h.
  - `pc_in`은 Colab Stage 1 끝을 서버가 받은 뒤 T1이 `seed_split.py`로 만들어 `wsl_sync.sh push`로 보냅니다.
- **PC fold는 bf16, Colab fold는 fp16**입니다. 학습 규칙 · 자료 · 시드(89 + k)는 같고, 수치 형식만 다릅니다(그 영향은 fold별 BA로 적음, 판정은 그대로).
- 판정 · 문턱은 §5 그대로입니다. 합치기: `assemble_h89.py out/v21/H89/state out/v21/H89/pc`(fold마다 그 실행의 장부 sha256 확인).
  - Colab relay가 fold 2 뒤 'done'에서 부르는 assemble은 PC fold가 아직 없으면 `RELAY FAIL assemble`로 끝납니다. 이것은 예상된 끝이고, 합치기는 T1이 합니다(H24에 알림).
- 안전판: PC가 FAIL이면 fold 3 · 4는 Colab으로 돌립니다(서버 장부를 `seed_split.py … 3,4`로 다시 씨앗 → 새 relay). Colab이 끊기면 fold 0 ~ 2는 서버 체크포인트에서 이어 갑니다(§4).
- R80 CPU dry-run(`logs/dryrun_pc89.log`, `out/v21/H89/dry/split`):
  - 작은 Llama에서 Colab 꼴(folds 0,1,2: Stage 1 → f0 ~ f2 → done) → `seed_split.py` → PC 꼴(folds 3,4, `--dtype bf16`) → `assemble_h89.py A B`까지 통과(`== H89 ASSEMBLE DONE`).
  - `run_pc89.sh`도 그대로 돌렸습니다(가짜 root: pc_in 기다림 1분 → 씨앗 → fold 3 · 4 → `== H89 PC DONE`).

## 덧붙임 A3 (12-14 08:2x, Colab 세션 사라짐 뒤; fold 결과 0개 — 결과 전)
- 08:15 `ntl-v21h24p`가 사라졌습니다(VM 약 185분, 404). 서버에는 08:09에 받은 ckpt가 있습니다(seq 24, **Stage 1 step 10,630 / 11,025**, sha256 `61abda09…`). 감시 곡선 75 %까지는 위와 같습니다.
- **바꿈(실행 자리만, 학습 규칙 · 문턱은 그대로)**: Colab 새 세션을 기다리지 않습니다. **PC 3060이 서버 ckpt에서 Stage 1 남은 395스텝 + 100 % 점검 + Stage 1 끝 점수를 하고, fold 0 ~ 4 다섯 모두를 합니다**(`folds.txt` = 0,1,2,3,4). A2의 Colab 0 · 1 · 2 / PC 3 · 4 나눔은 거둡니다. Colab relay는 H24에 "다시 띄우지 않음"을 알렸습니다(H24 확인: 세션 0 · relay 0).
  - 까닭: Colab 다음 세션 시각을 알 수 없고(12-13 17h 가뭄), PC가 비어 있습니다. 한 자리에서 Stage 1 끝 가중치와 다섯 fold가 모두 같은 수치 형식(bf16)을 씁니다. Colab 0 · 1 · 2(fp16)와 PC 3 · 4(bf16)를 섞는 것보다 fold 사이 차이가 작습니다.
- 정밀도: Stage 1의 0 ~ 10,630스텝은 T4 fp16(GradScaler), 10,630 ~ 11,025스텝과 Stage 2 전부는 PC bf16(nf4 compute bf16, GradScaler 없음)입니다. ckpt의 AdamW 모멘트(bf16 저장)는 그대로 이어 씁니다. 꺼진 GradScaler의 `load_state_dict`는 아무 일도 하지 않습니다(torch 소스 확인).
- 방법: 서버 `out/v21/H89/pc/ckpt.pt`(= state ckpt)를 먼저 PC에 올렸고(sha256 `61abda09` 일치), 그다음 `pc_in/{ledger.json(= state 장부, phase s1 step 10630), folds.txt, s1_lora_head.pt}`를 올렸습니다.
  - `s1_lora_head.pt`는 run_pc89.sh 기다림 조건을 채우는 자리표시 파일입니다. phase s1에서는 읽지 않고, Stage 1 끝에 진짜 가중치로 덮어씁니다.
  - 08:2x에 run_pc89.sh가 씨앗을 받았습니다(`seeded from pc_in (0,1,2,3,4)`).
- 합치기: `assemble_h89.py out/v21/H89/pc`(PC 장부만). 판정은 §5 그대로, 5 fold가 다 모인 뒤 한 번 합니다.
- Colab 사용: 세션 1개, 185분(서버 장부 `relay/sessions.tsv`).
