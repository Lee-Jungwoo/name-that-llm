# v21-H68 design: 우리 생성 Claude 글로 작은 판독기 형제 대조 학습 (아이디어 · PC 3060) — 카드 2장, K1 PC 1h 스크립트

- T1 v21-H68 (task task_15db647f9c9e, dispatch ctx_bfc51ab35f3d), 12-13 15:4x KST. 상위 S1 ctx_e33261833b1a.
- 기준(R18): v21 = **Av734p20(LB 0.734)**. 대리 바탕 R78 **Cq 0.7302**(= Bn + 1.2 · q38r4[Bn 1 · 2위 차 낮은 25 %], `analysis_v21/H54_cqerr/cq_base.py`). 판정 틀 = H65 카드 1 틀(nested w, 프롬프트 묶음 paired bootstrap `J.paired`, 2SD).
- 승인: 서버 CPU 1h, PC GPU ≤ 1.5h(S1이 띄움), 받기 ≤ 15 GB(쓴 것: 서버 dry-run용 deberta-v3-xsmall 0.24 GB, scratchpad), 제출 0.
- 외부 가중치: `microsoft/deberta-v3-large`(MIT, 베이스 사전학습 모델, PC `/home/linux/jw/models/deberta-v3-large` — v21-H22가 받은 판, 새 받기 없음). 남이 과제용으로 학습한 가중치 없음. dry-run만 `microsoft/deberta-v3-xsmall`(MIT).
- 자료: v21-H46 공식 API Claude 5종 9,985글(우리 생성, Open Pool v13 공개 프롬프트, CC BY 4.0 · CC-BY-SA-4.0 · CC0) — PC에는 R2C-03d가 이미 올린 `out/v21/H24/r2c03/h46_claude.parquet`가 **바이트 같음**(sha256 d820ff51…, 서버 `out/v21/H68/pc_in/h46_claude.parquet`와 대조) → push 0. fold 표 `folds_h68.csv`(cq_base fold, id · fold만, git).

## R73 닫힌 길 grep (hypotheses_v21 H1 ~ H66, 25822cc 기준)
- 자료만 늘린 n-gram head: **H39**(D2 −0.0030) · **H46**(같은 9,985글로 Claude n-gram head −0.0011) — 닫힘. 여기서는 n-gram head가 아니라 **학습된 판독기 + 같은 프롬프트 형제 손실**.
- DeBERTa 무리 안 head: **H22**(adisak CE, 무리 안 BA 0.521) — 닫힘. 다른 점: 자료가 형제 짝(한 프롬프트에 다섯 Claude 글이 모두 있음), 손실이 형제 listwise.
- SupCon 인코더: **H24 R2-03**(ModernBERT SupCon, 공식 train, k-NN head 0.455, +0.0007) — 사실상 닫힘. 다른 점: 대조 단위가 "같은 라벨 양성"이 아니라 "같은 프롬프트 형제 중 누가 c인가"(내용 상쇄), 머리는 k-NN이 아니라 분류 로짓.
- H46 글로 판독기 고치기: **H24 R2C-03 · R2C-03d**(ATLAS 8B Claude source 이어 학습 MLE −0.0015 · 5-way 판별 −0.0018, dev 0.84 → 0.74) — 닫힘. 다른 점: 판독기가 ATLAS 우도 묶음(source별 LoRA)이 아니라 작은 인코더 분류기, 그리고 **2단(K1 B)에서 train Claude 행 형제 묶음으로 fold별 미세 조정**(H46 → 대회 글 분포 차를 메움). R2C-03d 실패 원인(공식 API 문체 ≠ 대회 문체)이 K1 A에서도 나올 수 있다 — 그래서 주 입력은 B(정직 OOF), A는 참고.
- 우도 통계 · 증류 · 27B 층 풀링(H54 · H65) · 공개 fold OOF · 묶음 할당(H14, test 묶음 구조는 쓰지 않음: 형제 손실은 **학습에만** 쓰고 점수는 글 하나씩) — 해당 없음.

## 카드 표

| 카드 | 가설 · 바꾸는 요소 하나 | E × p(추정) | 자원 | 상태 |
|---|---|---|---|---|
| **K1** | Claude 5-way 판독기(DeBERTa-v3-large)를 **CE + 같은 프롬프트 형제 listwise 손실**로 H46 9,985글에 학습(A) → train Claude 행 fold별 짧은 미세 조정(B, 정직 OOF) → Cq의 Claude 5열에만 더함(Cq argmax가 Claude인 행) | Δ +0.003 × p 0.15 ≈ +0.0005 | PC GPU 약 50 ~ 60분(하드 85분), 서버 CPU 판정 3분 | **이번 스크립트** `run_pc68.sh` |
| K2 | 무리 밖: 같은 손실로 Claude 대 나머지(adisak · Open Pool 비 Claude 글 + H46) 이진 머리 → Cq 무리 결정 낮은 확신 행만 | +0.001 × 0.1 | PC 1h | **안 지음** — K1 A의 무리 안 BA가 0.60을 넘을 때만(형제 손실이 문체를 잡는지 먼저 봄). Cq 무리 경계 오류: Claude 행 749 중 Cq argmax가 비 Claude 75행, 비 Claude 행을 Claude로 95행(서버 잼) |

## K1 세부
- 학습(`sibcon_h68.py`): `AutoModelForSequenceClassification`(5열), maxlen 320(train 글 단어 중앙 101 · 최대 274), micro = 프롬프트 묶음 2개(≤ 10글), accum 3, bf16 autocast, bnb AdamW8bit, grad ckpt, 선형 warmup 6 % → 0.
  - 손실 L = CE(글 → 5 라벨) + λ 1.0 · 형제 listwise CE(묶음 g, 라벨 c마다 g의 형제들 logit[:, c] softmax → c가 쓴 형제). 형제 항은 프롬프트 내용이 모두 같아 상쇄되고 모델별 문체 차만 남음.
  - **A**: H46 1,900 프롬프트 × 5(dev 100 프롬프트 뺌), 3 epoch, lr 1.5e-5, 시간 맞춤 30분(20 step 뒤 s/step으로 step 수 · LR 일정 줄임). 중간 점검 25 · 50 · 75 · 100 %: H46 dev BA + train Claude 749행 BA(0-shot, 고르기에 안 씀) = 4점.
  - HA = A 가중치로 train 2,699행 전부 점수(train 글 학습 안 함 → 모든 행 정직).
  - **B**: fold j = 0 ~ 4마다 A 가중치에서 다시 시작, train Claude 행 fold ≠ j(약 600행, prompt_id 형제 묶음 약 120개) 4 epoch, lr 1e-5, fold당 4분 상한 → fold j 행 점수 = HB(정직 OOF). epoch마다 fold j Claude BA(4점 × 5 fold, 고르기에 안 씀). 체크포인트 파일 없음(A 가중치는 RAM).
- 시간 추정: H22 0.88 s/step(토큰 예산 4,096) → 약 4.6k 토큰/s. A = 3 × 9,485글 × 약 150토큰 ≈ 4.3M 토큰 ≈ 16 분(+ 형제 묶음 padding · grad ckpt 1.3배 ≈ 21 분, 상한 30), 점수 2,699행 1분, B = 5 × (2,400글 ≈ 1.5분 + 점수 0.5분 + 다시 싣기) ≈ 12분. 합 **약 35 ~ 50분**, 하드 85분(timeout 5100). GPU 메모리 ≈ 7 ~ 9 GB(H22 9.96 GB 이하). 디스크 추가 < 0.1 GB.

## 판정 기준 (결과 전, `judge_h68.py`)
- 주 입력: **HB**(5 fold 모두 있을 때), 없으면 HA. 다른 하나는 참고 줄.
- 융합: sel = Cq argmax ∈ Claude 5열인 행. Cq′[:, Claude] = Cq[:, Claude] + w · (lsm(H) − 행 평균) · sel. w ∈ {0.25, 0.5, 1.0, 1.5, 2.0}을 바깥 fold j마다 fold ≠ j 행 BA로 고름(nested). 비교 = Cq argmax, 프롬프트 묶음 paired bootstrap(`J.paired`).
- **채택 후보**: Δ ≥ max(2SD, 0.006) ∧ 95 % 아래 끝 > 0 ∧ 고침 > 1.3 × 망침 → S1이 A 사본 칸(Kaggle T4 DeBERTa 점수 단계, R43 시간 장부)을 정함.
- **묶음**: 0 < Δ < 위 문턱 → R74 묶음 재고로.
- **기각**: Δ ≤ 0 ∨ 머리 Claude 5-way BA(정답 Claude 749행) < **0.50**.
- 참고 수(결과 전 서버에서 잼): Cq 무리 안 Claude 5-way BA **0.8103**, Cq 무리 안이 틀린 Claude 행 **142**(K1이 고칠 수 있는 상한 쪽). Cq argmax의 Claude 행 정답률 0.757.
- **미결**: A 시간 맞춤으로 계획 step의 60 % 아래에서 끊겼고 마지막 1/4 점검에서 train Claude BA가 +0.02 넘게 오르는 중이면 "미결(예산)" — 다시 돌리기는 S1 결정.
- selftest(`logs/selftest_judge.log`): 무작위 머리 → 기각(Δ −0.0007), 정답 누설 머리 → 채택 후보(Δ +0.0349) — **PASS**.

## R80 CPU dry-run
- 서버 CPU(aarch64, torch 2.15 cpu · transformers 5.24, `out/venv_torch`). deberta-v3-xsmall 판은 서버 부하(load 9 / 4코어)로 첫 step이 10분 넘게 안 끝나 멈춤 → **같은 DebertaV2 구조 · 같은 spm 토크나이저의 무작위 초기 작은 판(2층, hidden 64)**으로 코드 길 전부 확인: H46 12 프롬프트 · train 6 프롬프트(108행, Claude 30), maxlen 64, A 1 epoch · B 2 epoch.
- 결과(`logs/dryrun_cpu.log`, 16:10, **EXIT 0**, 0.22분): A 중간 점검 4점(step 1 · 2 · 3 · 5) → HA (108, 5) → B fold 0 · 1 · 3(작은 표본에 있는 fold) epoch마다 점검 → HB 108행 → `== H68 TRAIN DONE`. ce · sib 손실 ≈ ln 5(무작위 초기, 형제 5) 맞음. 판정 selftest PASS(`logs/selftest_judge.log`).
- PC 차이: PC venv-ntl(H22가 같은 deberta-v3-large · bnb AdamW8bit · bf16 autocast로 48분 학습 성공), 입력 sha256 셋은 run_pc68.sh가 먼저 대조.

## 띄우기 (S1)
```
ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H68_sibcon/run_pc68.sh > /dev/null 2>&1 &'
```
끝 표시 `out/v21/H68/pc/run.log`의 `== H68 PC DONE` 또는 `== H68 PC FAIL: …`. 받기: `tools/workflow/wsl_sync.sh pull out/v21/H68/pc`(약 0.2 MB). 판정: `judge_h68.py out/v21/H68/pc/h68_scores.npz out/v21/H68/judge`.
- 삭제: PC에 남는 큰 파일 없음(가중치 저장 안 함). 서버 dry-run 산출 · xsmall은 scratchpad.

## 덧붙임 (17:2x, 결과 전 · R55 코드 일치 고침)
- 17:17 PC 첫 띄움 → 17:18 FAIL: transformers 5.24가 spm → fast 변환에 protobuf/tiktoken을 요구(`AutoTokenizer`). 서버 dry-run은 tokenizer.json이 있는 판이라 못 잡음(R80 빈틈). 고침 80e8212: v21-H22 `Tok`(sentencepiece 직접, [CLS] 1 · [SEP] 2 · [PAD] 0) 그대로. 서버 dry-run2(spm.model만 둔 판) EXIT 0 `logs/dryrun_cpu2.log`.
- **PC smoke**(17:19, 진짜 deberta-v3-large, GPU, H46 30 프롬프트 · train 10 프롬프트): EXIT 0, 0.64분, 최대 3.21 GB, A 점검 4점 · B fold 0 · 1 · 3 · 4 · TRAIN DONE — `logs/pc_smoke.log`. step(30글) ≈ 2.5 ~ 4 s → A 3 epoch(약 950 step) ≈ 40 ~ 60분이라 **A 시간 맞춤 30 → 40분**(합 예상 65 ~ 70분, 하드 85분, 승인 1.5h 안). 성능 문턱 · 판정 규칙은 그대로.
