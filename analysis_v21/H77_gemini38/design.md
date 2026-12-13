# v21-H77 Gemini 3.7 ↔ 3.8 자료 모아 PC 2-way 판독기 — design (결과 전)

- **R84 (a) E × p(LB) ≈ +0.0004** — 성공(짝 BA ≥ 0.687) 때 대리 Δ 약 +0.0056(누설 selftest 눈금에서 직선으로 줄인 값, 추정) → LB 약 +0.003(대리 → LB 비 약 0.5, H74 +0.0134 → +0.007), p ≈ 0.15. **+0.001 아래**입니다. **(b) 검정력 줄**: 성공 때 대리 Δ +0.0056 / 대리 2 SD 약 0.0035 ≈ **1.6**, p로 가중하면 약 0.24. 곧바로 LB 판이 되지는 않습니다(PASS 뒤 커널에 8B 칸을 따로 빌드해야 함). → Kaggle 규칙이라면 띄우지 않을 카드입니다. **PC(무료) 줄** 규칙(spec_v21 R84 'PC · Colab은 E × p 큰 순, 모두 < +0.001이면 띄우면서 R72 새 갈래')에 따라 띄울지는 S1이 대기 카드와 견줘 정합니다.
- **자료 조건(S1 카드: 3.8 글 2,000행 미만이면 닫음)은 통과했습니다**: served model이 확인된 3.8 글은 KB 프록시를 빼고도 **8,438행**이고, 학습에 넣는 것은 클래스마다 6,805행입니다. 그러니 '라벨 붙은 3.8 글 없음'은 사실이 아니었습니다. adisak 130행은 한 출처의 숫자일 뿐이고, Open Pool v22에 served-model 필드로 확인된 3.8 글이 이미 들어 있습니다. 다만 그 대부분은 공개 판독기 stage 1 풀에 이미 들어간 글이라 새 정보가 적습니다. 그래서 p를 S1 카드의 0.25보다 낮게 잡았습니다.
- 가설 한 줄: served model이 확인된 Gemini 3.7 · 3.8 글로만 학습한 **전용 2-way 판독기**(Qwen3-8B-Base L24 nf4 LoRA)의 점수를, 바탕(Bn, Cq) top-2가 {3.7, 3.8}인 행에만 nested w로 더하면 Gemini 짝 손실(BA 0.034)이 줄어듭니다.
- 바꾸는 요소 하나: Gemini 3.7 ↔ 3.8 결정에 전용 2-way 판독기 점수를 더함(행 고르기 · 융합 틀은 v21-H61 그대로, 열만 [3.7, 3.8]).
- **외부 가중치: 없음.** 베이스 사전학습 모델 `Qwen/Qwen3-8B-Base`(Apache-2.0, PC `/home/linux/jw/models/Qwen3-8B-Base`, 이미 있음)를 우리 자료로 직접 학습합니다.
- 비교 기준 줄(R18): **v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734).** 대리 바탕은 R78 A 눈금 **Bn = log_softmax(B/3)(BA 0.7109, 주 입력)**과 **Cq = Bn + 1.2 · q38r4[낮은 확신 25 %](BA 0.7302, 함께 적음)**입니다(`analysis_v21/H54_cqerr/cq_base.py`). Bn을 주로 보는 까닭: q38r의 LB 덮개가 0이었기 때문입니다(v21-H75).

## 1. 자료 (서버 CPU, `data_h77.py`, 로그 `logs/data.log`)
Kaggle 검색어 5개(`gemini 3.8`, `gemini-3.8-flash`, `gemini flash 3.8`, `ntl gemini`, `name that llm generations`, `name-that-llm`)로 찾았고, R3 연구 파일(12-13 05:19 ~ 15:44)도 대조했습니다.

| 자료 | 라이선스 | 판 · sha256(앞 16) | 3.7 / 3.8 행(규칙 뒤, 학습+dev) | 라벨 확인 근거 | 씀 |
|---|---|---|---|---|---|
| `c0nn1e/ntl-gemini-37-38-flash-matched-pairs`(Open Pool v22 안) | CC BY-SA 4.0 | 풀 v22 12-08 `3e3dd359e8e85dfb` | 3,410 / 3,418 | 행마다 `gen_served_model` = gemini-3.7/3.8-flash, route vertex-ai, **같은 prompt 짝** | 예 |
| `alperen5252525/ntl-vertex-gemini-proxy-gpt-generations`(풀 안) | CC BY 4.0 | 같음 | 704 / 763 | served model 필드, route vertex(같은 prompt 짝) | 예 |
| `lxdlxdlxd/ntl-synth-generations-v1`(풀 안) | CC BY 4.0 | 같음 | 301 / 323 | served model 필드, route vertex_gemini(짝) | 예 |
| `prvsiyan/prvsiyans-extended-…` · `zeminglii/ntl-own-exact-route-generations`(풀 안) | CC BY 4.0 | 같음 | 266 + 263 / 0 | served model 필드(google · openrouter) | 예 |
| `willrice/name-that-llm-openrouter-harvest` · `arxitekton/ntl-claude-gen-v1`(풀 안) | CC BY 4.0 | 같음 | 0 / 779 + 389 | served model 필드(Google AI Studio · vertex flex) | 예 |
| `coiland1/ntl-newauth-cg`(풀 안) | CC0 | 같음 | 0 / 1,359 | served model 필드는 3.8이지만 route는 unknown입니다. **글은 colajia 3.8 행 2,107개를 그대로 다시 올린 것**(정확히 같은 글, 서버 대조) | 예(근거 약함 표시) |
| **`colajia/ntllm-vertex-gemini-aug` `synth_gemini_aug_v2.parquet`(풀 밖, 새것)** | **CC0** | 12-02, `3213678c2e42ffdb` | **2,192 / 105**(3.8은 coiland1과 겹쳐 대부분 빠짐) | README: Vertex AI publisher endpoint(global), 3.7 thinkingBudget 0. 행마다 model 필드는 없음. 풀의 3.7 규칙('documented Vertex route')은 만족 | 예(근거 'README'로 표시) |
| `kirderf/ntl-proxy-gens` · `ntl-stage1-proxy`(12-12) | CC0 | — | — | Kaggle Benchmarks model proxy → **금지**(host #752084, 메모리) | 아니오 |
| `scuthyx/ntl-eval-and-clean-pool` `eval_panels_2170`(12-11) | CC0 | `8225bc90e7ff7836` | 참고 패널 151 / 209 | 출처 열만 있음(Conn1e는 학습 출처 c0nn1e와 같은 사람이라 독립 아님) | **판정 밖 참고만**, 학습 안 함 |
| adisak 3.8-flash 130행 · 풀 `gemini37_unverified` 11,001행 · 풀의 served-model 미확인 3.8 16,518행 | — | — | — | served model 미확인, 또는 route 미확인 | 아니오 |

- 규칙(결과 전): ① 풀: 라벨 = served model 필드의 판. `flag_kb_proxy` · `flag_kb_proxy_after_ruling`이 아니고, route에 kaggle · benchmark · proxy가 없으며, train prompt 재생성 · 근접 행이 아닌 것. ② colajia v2의 3.7 · 3.8. ③ 30 ~ 300단어. ④ 정규화한 글로 중복 제거(두 라벨에 같은 글 0). ⑤ **대회 겹침**: train + test 정확 글 **0**, 앞 25단어 열쇠 **0**, 단어 TF-IDF train 최대 cos ≥ 0.30 **5행 뺌**(≥ 0.5는 0, q99 0.123). ⑥ prompt 묶음 5 %는 dev(곡선용). ⑦ 클래스 균형: 3.7 수에 맞춤 → **6,805 / 6,805**(3.8은 같은 prompt 짝 출처 먼저, 나머지는 seed 77). dev 331 / 331.
- 근거 종류 × 라벨(학습 + dev): served-model 필드 4,944 / 7,031, README 2,192 / 105.
- 산출: `out/v21/H77/data/h77_train.parquet`(sha256 `562627f8…0aa0ca3`, md5 6fb3ea7b…) · `h77_panel.parquet`(`88918fa0…5ec32`, md5 0cef8e24…), 합 7.5 MB(git 밖, S1이 PC로 push).
- 새 정보가 무엇인가: 풀 v22의 확인된 행(약 11.5k)은 공개 판독기 stage 1에 이미 들어갔을 가능성이 큽니다(추정). **새 글은 colajia 3.7 2,192행(학습 2,085 + dev 107)**(Open Pool 모든 판 밖; 풀의 확인된 3.7은 4,952행뿐)과 **전용 2-way 목적**입니다.

## 2. 판독기 (`h77_train.py`, PC `run_pc77.sh`)
- 몸통: Qwen3-8B-Base 앞 24 / 36층(L24 판독기 꼴), nf4 double quant, compute bf16, sdpa. LoRA r 16 · α 32 · dropout 0.05를 24층의 q · k · v · o에 붙임(fp32, 자체 코드, peft 없음). 마지막 은닉의 마스크 평균 → fp32 Linear(4096, 2).
- 학습: CE(라벨 스무딩 0.05), AdamW(LoRA 1e-4, 머리 5e-4, wd 0.01), warmup 5 %, cosine, bf16 autocast, gradient checkpointing, 최대 320토큰, 배치 8, seed 77. **train.csv 행은 학습하지 않습니다** → 2,699행 모두의 점수가 정직합니다(fold 학습 불필요).
- 시간 맞춤: 20스텝 뒤 s/스텝을 재서 총 스텝 = min(1 epoch 1,701, 60분 안에 드는 수)으로 정합니다. 3060 nf4 8B L24는 약 2 ~ 3.3 s/스텝입니다(v14-H46 2.2, v16-H5 3.27, 추정) → 약 1,100 ~ 1,700스텝(0.65 ~ 1.0 epoch).
- 중간 점검 넷(25 · 50 · 75 · 100 %): dev 짝 BA(662행)와 train.csv Gemini 3.7 / 3.8 300행의 0-shot 짝 BA. 감시용이며 고르는 데 쓰지 않고, 항상 마지막 가중치를 씁니다.
- 끝: train.csv 2,699행 + 참고 패널 360행의 s = logit(3.8) − logit(3.7) → `out/v21/H77/pc/h77_scores.npz`, `curve.json`, `meta.json`, 최종 가중치 `h77_lora_head.pt`(약 41 MB).

## 3. 판정 (`judge_h77.py`, 결과 전 고정)
- 행: 바탕 top-2 = {3.7, 3.8}(Bn 252행, 참 짝 235 · Cq 253행). 융합은 H61 `fuse` 그대로입니다: 바깥 fold k마다 fold ≠ k 고른 행 중 참 3.7 / 3.8 행으로 StandardScaler + LogisticRegression(C 1) → log p − 행 평균을 두 열에 더함. w는 안쪽 4 fold OOF BA 최고(격자 0 ~ 2 / 0.1, 같으면 작은 w).
- 짝 BA = 참 3.7 / 3.8 300행 전체에서 두 열만 비교한 2-way BA입니다(Bn 0.6367, Cq 0.6433 — 재현됨).
- **PASS(Bn, 셋 모두)**: 융합 뒤 짝 BA ≥ **0.6867**(= 0.6367 + 0.05) ∧ Δ(18-way 가중 BA, prompt 묶음 paired bootstrap) ≥ 2 SD ∧ 95 % 아래 끝 > 0 → S1이 커널 빌드(8B 칸)를 정함.
- **묶음**: PASS가 아니고 Δ > 0. **기각**: Δ ≤ 0. **미결(예산 부족)**: PASS가 아니고 공식 0-shot 짝 BA가 곡선 마지막 1/4에서 +0.02 넘게 오름.
- 함께 적음(판정 밖): Cq 위 같은 표(짝 문턱 0.6933), spec 틀 표시(Δ ≥ +0.007 ∧ 아래 > 0), 판독기 단독 짝 BA, 참고 패널 짝 BA(나눔별), Gemini 짝 라벨 섞음 대조.
- selftest(`logs/selftest_judge.log`, 결과 전): 무작위 특징 Bn Δ +0.0004 [−0.0011, +0.0022] 묶음(잡음) · Cq −0.0004 / 정답 누설 1.5 Bn **+0.0256 [+0.0204, +0.0307] PASS**, 짝 BA 0.867 / 섞음 0.0000.

## 4. R73 닫힌 줄과의 차이
- Gemini 무리 안: v20-H20 class LM FAIL(머리 4-way 0.555) · v21-H54 K2 27B 중간층 머리 FAIL · H61 ATLAS 14B 4-way 묶음 +0.0022. 작은 인코더 판독기: H22 DeBERTa(adisak) 묶음 → 닫음, H68 DeBERTa Claude 형제 기각.
- 이 카드는 **decoder 8B를 3.7 ↔ 3.8 한 짝 전용 이진으로 학습하는 판독기**입니다. 자료도 다릅니다: served model · route 확인 행만 쓰고, 같은 prompt 짝 출처를 먼저 넣고, colajia 3.7을 새로 넣었습니다. 이 꼴의 닫힌 줄은 없습니다. 다만 H22 · H68 교훈(외부 글로만 학습한 판독기는 공식 글로 잘 안 옮겨 감)이 그대로 걸리므로 p를 낮게 잡았습니다.

## 5. R43 시간 장부 (PASS일 때만, 추정)
- 시험 약 4,000행 중 top-2 = {3.7, 3.8} 약 9 %(train 252 / 2,699) ≈ 375행 × 8B L24 T4 fp16 약 0.15 s ≈ 1분 + 적재 약 2분 + LoRA 41 MB → **약 0.05h**. V1 덮개 손실 무시할 만함(추정). 8B 베이스는 A에 이미 붙어 있음(q8v5).

## 6. R80 CPU dry-run (push 전, `dryrun_h77.sh`, 로그 `logs/r80_dryrun.log` · `logs/r80_timefit.log`)
- `run_pc77.sh` 자체를 돌립니다. 같은 sha256 검사, 같은 학습 스크립트를 쓰고, 작은 무작위 Qwen3(hidden 64, 4층)를 씁니다. 모델 폴더는 PC 꼴과 같습니다(샤드 safetensors + index, tokenizer.json, vocab.json, merges.txt, 진짜 Qwen3 토크나이저). 바꾼 것은 env 덮어쓰기뿐입니다: 뿌리, python, 모델, `H77_NOGPU=1`(서버에 bnb · GPU가 없어 `--no_quant --device cpu`), `H77_DFMAX 95`(서버 디스크 85 %), 작은 스텝 · 행 수.
- 길: (i) 디스크 가드 FAIL 길(첫 시도, 85 % ≥ 75 → `== H77 PC FAIL: disk`), (ii) 끝까지 → npz → `judge_h77.py --dry` 판정 줄, (iii) 시간 맞춤 길(1 epoch에서 멈춤 · 20스텝으로 잘림, 점검 위치 고침 반영). 모두 통과했습니다.
- **dry-run이 못 덮는 것**: nf4 적재 · CUDA · bnb 길(서버에 없음). PC 패키지(torch 2.15.0+cu132, transformers 5.24.1, bitsandbytes 0.50.2)와 모델 폴더(tokenizer.json 있음)는 서버에서 ssh로 읽기만 해서 확인했습니다(18:2x, GPU 52 MiB 사용, df 70 %). 실패하면 첫 20스텝 안에 `== H77 PC FAIL`로 끝나 비용은 2분 안팎입니다.

## 7. 자원 · 띄우기 · 삭제
- 승인 안: 서버 CPU 약 0.3h(자료 20초, dry-run, 판정 수 초), 받기 약 0.04 GB(colajia 5 MB · kirderf 28 MB · scuthyx 패널 1.4 MB), **PC GPU 약 75분**(적재 2 + 학습 60 + 점수 약 5 + 여유; 단단한 끝 100분, 승인 2h 안), 유료 API 0, 제출 0.
- 띄우기(S1): ① `tools/workflow/wsl_sync.sh push out/v21/H77/data/h77_train.parquet out/v21/H77/data/h77_panel.parquet` 뒤 ssh로 sha256 확인 ② `ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H77_gemini38/run_pc77.sh > /dev/null 2>&1 &'` ③ 끝 표시 `out/v21/H77/pc/run.log` → `wsl_sync.sh pull out/v21/H77/pc` → `judge_h77.py out/v21/H77/pc`.
- 삭제(판정 뒤): 체크포인트 · 캐시는 만들지 않습니다(가중치는 RAM, 최종 41 MB만 남김). 지울 것: 서버 scratchpad 받은 원본 · dry-run 폴더. 남길 것: `out/v21/H77/data/`(7.5 MB) · `out/v21/H77/pc/` · `out/v21/H77/judge/`.

## 덧붙임 (19:2x, 판정 결과 전 — 실행 경로만 바뀜, 문턱 · 판정 규칙 그대로)
- 첫째 · 둘째 띄움(18:37 · 18:40): 첫 forward에서 `CUDA driver error: device not ready / Failed to create GPU mapping`(PC dmesg `dxgkio_make_resident -12`). 결과 전 기본값대로 셋째 띄움은 `H77_EXTRA='--bs 4 --max_len 256'`(18:41, 정점 8.51 GiB).
- 셋째 띄움은 붕괴했습니다: 25 % 점검 dev 0.5876 · 공식 0.5333 → 50 % 점검 dev 0.5000 · 공식 0.5000(한 클래스), loss > 0.693. 판정 입력은 없고, 이 런은 판정에 쓰지 않습니다. S1이 19:1x에 멈췄습니다(PC 로그 `train_collapse1915.log`).
- 넷째 띄움(19:17, S1): `H77_EXTRA='--bs 4 --max_len 256 --lr 5e-5 --head_lr 2.5e-4'`. bs 8 → 4에 맞춘 선형 lr 축소이고, 배치 규칙에서 나온 값입니다(성능 결과를 보고 고른 값이 아님, R55). **이 런의 마지막 가중치가 판정 입력입니다.** 25 % 점검이 또 0.50 근처면 끝까지 돌리고 미리 정한 규칙(§3)대로 판정합니다.
- PC GPU 합(추정): 실패 둘 약 3분 + 붕괴 런 약 35분 + 넷째 약 70분 ≈ 1.8h(승인 2h 안).
