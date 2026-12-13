# v21-H65 design: Kimi · INT4 몫 PC 재현 (아이디어 T1 · PC, S1 12-13 14:4x)

- T1 task_81b4ee711a17, dispatch ctx_88753eb92fbe. 상위 S1 ctx_e33261833b1a. 2026-12-13 14:39 시작. **결과 전 커밋.**
- 비교 기준 줄(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 대리 바탕(R78): **Cq = Bn + 1.2 · q38r4[Bn 1 · 2위 차 낮은 25 %]**(`analysis_v21/H54_cqerr/cq_base.py`, BA 0.7302, Bn 0.7109).
- 승인(S1): 서버 CPU 1h, PC GPU ≤ 1.5h(S1이 띄움), 받기 ≤ 20 GB, 제출 0. 이 카드는 **받기 0**(27B 베이스는 v21-H37 때 PC에 받아 둠).
- R75(실행 중 판의 이 단계): A안 q38r 칸 무게 1.2, train 대리에서 sel 675 / 2,699행, Bn → Cq로 결정이 바뀐 행 **278**. 카드 1은 같은 675행에 새 머리 하나를 더 얹는 것이라 무게 0 · 바뀐 행 0이 아님.
- 외부 가중치: greghavens/Qwen3.8-27B-bnb-4bit rev `26157380225e`(Apache-2.0, 올린 사람 greghavens, 샤드 7 sha256 = `analysis_v21/H37_q38r/greghavens_shards.sha256`) — 베이스 사전학습 모델, LoRA 끔(어댑터 안 씀). Kimi pool_69는 우리 커널 출력(H35 · H58).

## 0. R73 닫힌 길 grep (hypotheses_v21.md @ 606f540)
`grep -n "우도\|likelihood\|head\|머리\|OOF\|probe\|Kimi\|kimi" analysis_v21/hypotheses_v21.md` 로 본 닫힌 줄과 이 카드의 차이:

| 닫힌 길 | 줄 | 카드 1 · 2와 다른 점 |
|---|---|---|
| 글 단위 우도 통계(H10 Qwen3-8B · H28 · H32 · H40 · H53) · 증류 판 우도(H59) | H10 · H59 | 우도가 아니라 **27B 베이스 층 풀링**(LoRA 끔) 표현. H59(증류 9B)와 달리 A가 이미 test에서 올리는 바로 그 27B 바이트 |
| 자료만 늘린 head(H39 · H46), 묶음 할당(H14), gauss OOF(H18) | H39 · H46 · H14 · H18 | 학습 자료는 train 2,699행 그대로, 새 특징원(27B 층)만 바꿈. 묶음 구조 가정 없음(R79 해당 없음) |
| PC fold OOF(H55 · H57 q8v7 · glm9v3), 같은 베이스 L24 머리 다시 맞춤(H23) | H55 · H57 · H23 | 공개 어댑터 OOF가 아니라 정직한 LoRA 끈 베이스 특징. **위험(H57 교훈): 같은 27B 베이스의 LoRA 분류기 q38r4가 Cq에 이미 있음 → 새 정보 없을 수 있음.** 그래서 p를 낮게(0.15) 잡고 아래 "중복" 줄을 같이 잰다 |
| V1 GLM 순위 통계(H42) | H42 | 이 카드에서 다시 하지 않음(브리프 예시였으나 H42에서 원인 아님으로 닫힘). GLM-5.3 INT4는 PC에 못 올림 |
| Kimi 층 67 · 71 · 다른 풀링 | — | **PC · 서버 CPU로는 불가**: pooled.npz에 `pool_69` 한 층(584 × 7168)만 있음(H35 · H58 모두), Kimi INT3 1.19 TB는 PC에 못 올림 → 카드 3(Kaggle, 보류) |

## 카드 1 (주, PC 1h): q38r 27B 베이스 층 풀링 정직 머리 — "Kimi 몫을 27B로 재현"과 Cq 위 새 머리

- 가설 한 줄: A가 test에서 이미 올리는 27B NF4 베이스의 **LoRA 끈 층 풀링**(층 16 · 26 · 35 · 45 · 54 · 63, masked mean · 마지막 토큰)에서 맞춘 정직 OOF 머리가 (a) Cq 낮은 확신 25 % 행에서 q38r4 위로 더 고치고, (b) Kimi INT3 L69 probe가 하던 kimi 대 나머지 몫을 재현한다.
- 바꾸는 요소 하나: 특징원(27B LoRA 끈 풀링). 머리 · 바탕 · fold는 고정.
- PC 실행: `run_pc65.sh` → `pool_h65.py`(H37 `q38r_split` 두 토막 길 재사용, **토막을 하나씩 만들고 쓰고 지움** → 최대 디스크 8.83 GB, PC df 69.1 % → 약 72.6 %(추정), 75 % 넘으면 멈춤). train 2,699행 전부, bs 4, eos 248046(H37 R 관문). 산출 `out/v21/H65/pc/pool_h65.npz`(float16, 6층 × 2풀링 × 2,699 × 5120 ≈ 330 MB).
  - 띄우기(S1): `ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H65_kimint4pc/run_pc65.sh > /dev/null 2>&1 &'`
  - 끝 표시: `out/v21/H65/pc/run.log`의 `== H65 PC DONE C PASS …` 또는 `== H65 PC FAIL: …`. 받기: `tools/workflow/wsl_sync.sh pull out/v21/H65/pc`(npz · json · log).
  - 시간(추정): 토막 만들기 2 × 약 2 ~ 4분 + 올리기 70 s · 66 s + 2,699행 × 약 0.8 ~ 0.93 s = **약 45 ~ 55분**, 하드 1.5h(timeout 5400). GPU 정점 약 8.9 GiB(H37 실측). 서버 쪽 edge RAM 3.8 GiB(fp16, 실측 패딩 토큰 398,721).
- R80 CPU dry-run(`logs/test_pool_h65.log`, **`== TEST POOL H65 PASS ==`**): 작은 무작위 Qwen3.5 64층으로 pool_h65.main 끝까지(토막 0 만들기 → 돌리기 → 지우기 → 토막 1 …), masked mean = H37 run_parts(통째 판과 검증된 길) max|d| 2.0e-4(fp16 저장), 마지막 토큰 = 통째 판 hidden_states[l][last] max|d| 4.2e-4, C 관문 PASS, 토막 지워짐, df 가드 작동. PC 사전 점검(`logs/pc_preflight.log`, GPU 안 씀, 읽기만): venv torch 2.15 cu132 · tf 5.24.1 · bnb 0.50.2 · cuda True, eos 248046 = `<|im_end|>`, pc_in sha OK, 토막 크기 8.83 · 6.28 GB, df 69.1 %, `== H65 PC PREFLIGHT OK ==`. 쉘 `bash -n` OK.
- 판정 도구(결과 오기 전에 쓰고 selftest 커밋): `judge_h65.py` — 서버 CPU 약 10 ~ 20분.
  - 머리: fold = cq_base `fold`(B0 split). 각 (층 l, 풀링 p) 12판: fold 안 StandardScaler → PCA 128 → 다항 LR(C 0.5, max_iter 2000). **판 고르기는 nested**(바깥 fold의 학습 부분 안 4-fold BA 최대 판) → 2,699행 정직 OOF log-prob H.
  - 융합: Cq′ = Cq + w · log_softmax(H) · sel(Cq와 같은 25 % 행), w ∈ {0.25, 0.5, 1.0, 1.5}는 바깥 fold 학습 부분 BA로 nested 선택. 비교 = Cq(BA 0.7302). 통계 = `J.paired`(ntl_eval 계열, 95 % 구간 · 고침 · 망침 · f · 2SD).
  - **문턱(결과 전)**: 채택 후보 = Δ ≥ max(2SD, +0.006) ∧ 아래 끝 > 0 ∧ 고침 > 망침 × 1.3 → 다음 카드(빌드 꼴: test에서 LoRA 끈 패스 추가 비용 vs q38r LoRA 켠 패스의 풀링 재사용을 PC로 재기). 묶음 = 0 < Δ < 문턱. 기각 = Δ ≤ 0 또는 **단독 머리 BA < q38r4 OOF 단독 BA − 0.10**(정보 없음 즉시 닫기).
  - Kimi 몫 줄(판정 입력에 같이 적음): H35 후보 547행(A_w top-3에 kimi)에서 kimi 대 나머지 fold 교차 LR(같은 12판 중 nested 1판)의 AUC를 **Kimi L69 정직 probe 0.8391 · F1(Kimi 우도 + GLM 기준) 0.9419**와 비교. ≥ 0.84면 "27B 풀링이 L69 probe 몫 재현" → A안(q38r 돌면 Kimi 가드로 빠짐)에 공짜 kimi 열 카드; ≥ 0.92면 Kimi 단계 대체 카드; < 0.80이면 이 갈래 닫음.
  - 중복 줄(판정 밖, 기록): 머리 argmax와 q38r4 OOF argmax 일치율, sel 행에서 H와 Q의 행별 최고 확률 상관.
  - 중간 점검: 학습이 없는 특징 뽑기라 학습 곡선 없음. 대신 run 로그에 100 배치마다 행 수 · s/행(4번 이상).
- 기대 E × p: +0.004 × 0.15 ≈ **+0.0006**(같은 베이스 중복 위험). R74상 단독 LB 탐침 대상 아님 — PASS면 다음 합친 판 재료.

## 카드 2 (서버 CPU, 약 15분): Kimi · INT4 몫이 q38r 25 % 행과 겹치는지 — H56 A안 · B안 몫 가르기

- 가설 한 줄: H56 대리(Cq 바탕)에서 Kimi KN · INT4 V1의 이득이 대부분 q38r sel 행(낮은 확신 25 %) 안에서 나면, A안(q38r 돌고 Kimi는 가드로 빠짐)이 B안 몫을 이미 거의 가졌고, 밖에서 나면 "q38r는 sel 행, Kimi는 sel 밖 행"으로 시간을 나누는 판이 새 카드다.
- 바꾸는 요소 하나: 행 마스크(sel 안 / 밖)로 H56 `proxy_h56.py`의 같은 팔(INT4@0.2946 + Kimi KN, Cq 바탕)을 다시 셈. 새 맞춤 없음, 같은 fold · 같은 W.
- 입력: `out/v21/H35/kernel_out_p0/h35` · H36 `p0_ll18.npz` · cq_base(모두 서버에 있음). 결과 수 없음 → 판단 줄만.
- **문턱(결과 전)**: Kimi KN Δ(Cq, 합친 판 − INT4만) 중 **sel 밖 행 몫 ≥ +0.0040(≈ 2SD 0.0044의 0.9, H58 Kimi 단독 2SD)** 이면 카드 2b "시간 나눔 판"(A안 + Kimi FULL을 sel 밖 행으로 큐 제한, R43 장부 다시) 설계. sel 밖 몫 < +0.0020이면 "A안이 Kimi 몫을 이미 가짐" → 59786511(B안) LB가 A안보다 높아도 Kimi 때문이라 읽지 않음(INT4 몫으로 읽음). 사이는 묶음(다른 근거 기다림).
- 쓰기 시각: 이 design 커밋 뒤 서버 CPU(nice 10, 1코어).

## 카드 3 (보류 — Kaggle GPU, 이 승인 밖): Kimi 층 67 · 71 · 마지막 토큰 풀링
- H58 커널 바이트에 `pool_67` · `pool_71` · `last_69` 저장만 더한 판(584행, Kaggle T4×2 약 0.65h). PC로 못 함(1.19 TB). 카드 1 Kimi 몫 줄이 < 0.80이고 카드 2가 "sel 밖 몫 ≥ +0.004"일 때만 의미 → 그 뒤 S1 결정(기본값: 하지 않음).

## 삭제 계획
- PC 토막(`/home/linux/jw/h65_parts`, 최대 8.83 GB)은 스크립트가 쓰고 바로 지움(실패해도 지움). 27B 베이스 19 GB는 남김(H37 · S1 몫). 서버 dry-run 산출물은 임시 폴더(자동 삭제). pool_h65.npz · json · 로그는 남김.

## 덧붙임 1 (결과 전, S1 14:4x 지적 · PC run 띄운 뒤 · pool 결과 받기 전)
- **R73 grep 빠짐 고침**: v21-H54 K2(Colab T4, 27B 베이스 LoRA 끔 **중간층** pooled → Gemini · GPT **무리 안** head, Cq 위)가 **FAIL**(GPT 0.0000 · Gemini −0.0011, 5b94f83) — 카드 1과 가장 가까운 닫힌 길. 카드 1과 다른 점: (i) 무리 안 2 ~ 4-way가 아니라 **18-way** 정직 머리를 Cq sel 행에 융합, (ii) 층 **6개**(16 · 26 · 35 · 45 · 54 · 63) × 풀링 **2개**(masked mean · **마지막 토큰**) 중 nested 고르기, (iii) **Kimi 몫 줄**(L69 probe AUC 0.8391 재현 여부)은 K2에 없던 질문. 그래도 같은 특징원이라 **p 0.15 → 0.08**, E × p ≈ **+0.0003**으로 낮춤. 문턱은 그대로.
- 판정 도구 `judge_h65.py` + selftest(`logs/selftest_h65.log`, **`== SELFTEST H65 PASS ==`**): 무작위 특징 → 기각 · Kimi AUC 0.478(갈래 닫음), 저랭크 라벨 누설 → 채택 후보 Δ +0.1205 · Kimi AUC 1.0. 앞 두 번 FAIL은 도구가 아닌 합성 자료 문제(한 차원에만 누설 → 표준화 → PCA가 지움; 누설 3은 머리 BA가 kill 규칙에 걸림)라 로그를 남김(`selftest_h65_run1_leak3.log` · `run2_leak8.log`). 문턱 · 머리 설정은 바꾸지 않음.
- 카드 2는 이 덧붙임 전에 돌렸음(`logs/card2_h65.log`, 문턱은 4e13274에 고정돼 있었음).
