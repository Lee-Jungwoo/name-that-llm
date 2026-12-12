# v21 가설 목록

기준: **v21 = Av734p20** — 공개 0.734 노트북(lightningv08 CLI V46) 비공개 사본, Open Pool 판 20(245,586행) 우리 사본 고정. 커널 `blkbeansoymilk/ntl-v20-h19-av734p20` v1, ref 59727891, **Public LB 0.734**(12-12 18:44 KST 확인, v20 0.729 대비 +0.005).
- 판정: paired SD = √(f/1600)(`tools/workflow/mde.py`), 닫기 Δ ≤ −2 SD, 채택 후보 Δ ≥ +2 SD 또는 R47 정직 OOF 이득. 규칙: `out/orchestration/spec_v21.md`(= spec_v20 이어받음).
- Av734b(V51 사본, 59731403) LB 0.732(12-12 20:2x): 0.734 아래라 기준은 Av734p20 그대로입니다.
- 공개 사본 카드(R64) 문턱: 0.736(우리 + 0.002).

## GPU 줄

| 줄 | 진행 | 대기 |
|---|---|---|
| Kaggle T4×2 (동시 GPU 세션 2, 주 30h 토 09:00 갱신, 남은 약 16h 추정) | 칸1 = v21-H12 **`ntl-v21-h12-gptp0e` RUNNING(01:5x~, stop 3.9h)** — gptp0 ~ d는 QUEUED, e에서 ipynb `metadata.kaggle.accelerator = nvidiaTeslaT4` 블록을 더하자 바로 돎 → **손으로 만든 노트북 QUEUED 원인 = 그 블록 없음(확인)**. 칸2 = v21-H2 iq4(워커가 블록 더해 새 슬러그로 넣는 중) | H14 59761747 · H15 59764307 채점 중 |
| Kaggle TPU v5e-8 (20h/주) | **이번 주 빔(Kaggle 쪽)**: 22:53 H16 지움(QUEUED 18.5h) → TPU probe tprobe1도 30분 QUEUED → 23:25 지움. 새 TPU 카드 안 지음(S8 28회 3.3). 다음 주(12-19 09:00 갱신)에 probe 먼저 | 없음 |
| WSL 3060 (PC) | H16 카드 1 FAIL(02:02) → **v21-H16 카드 3 gauss 정직 OOF 맞춤 P0 02:11 시작**(q8v5 f0..f4 + full 6벌 train 특징 → CPU gauss_oof, 상한 2h, 문턱 cead8ff 결과 전, smoke 고침 ea7a41b, GPU 95 % · 10.7GB; E×p 약 +0.0004) | PASS면 q14v5 OOF 특징 Kaggle 0.6h → prm만 바꾼 사본 |
| 서버 CPU · PC CPU | **v21-H4 아이디어 T1(R72)** ctx_c5c8436e4704, 22:4x~, CPU ≤ 2h | — |

## 진행 중 (앞 번호로 끝냄, v21 0.734 위에서 판정)

| 카드 | 상태 |
|---|---|
| v20-H20 Gemini 형제 class LM P0 | **FAIL, 닫음**(21:27): fold 0 Δ −0.0037, 고침 2 / 망침 4; head 4-way BA 0.555 < A 0.69 |
| v20-H21 Av734b | **LB 0.732 FAIL**(59731403, Av734p20 0.734 − 0.002). V51 판이 V46보다 낮음, 기준 그대로 |
| v20-H16 TPU warm-start 묶음 | QUEUED, R65 판정만 |
| v20-T K2 | 묶음(Δ +0.0072), K2-fin 안 함, 어댑터 바꾸기 길 없음(v20-H22) → 끝 |

## v21 가설

| 번호 | 가설 | 기대 LB(추정) | 상태 |
|---|---|---|---|
| v21-H1 | 공개 프런티어 검증 + 위쪽 조사(R64 · R66, CPU): romanrozen IceFire v4 두 판 best LB 확인(0.736 이상이면 pool 고정 사본 카드), zangty `ntl-oof-members-q8v5` · `q14v5` 출력이 A 멤버 정직 OOF인지(맞으면 A 스택 근사 OOF 재구성 카드 설계), 0.74 위 95팀 쪽 글 · 노트북 · 데이터셋 | (a) +0.000 ~ +0.002, (b) 판정 품질, (c) 정보 | **끝(S1 판정 12-12 19:xx, design ccb08ca · 결과 e606091)**: (a) IceFire v4 Ember best LB 0.736 확인 안 됨(공개 Code 점수순 1위 ≥ 0.734, 인용 0.735) → 사본 없음, 같은 계열(areebbb 0.734 + GLM 몫 0.55 → 0.65 · CLM_W 0.6). (b) zangty q8v5 · q14v5 = A L24 v5 어댑터의 B0 분할 OOF지만 판독이 A와 다름(argmax 일치 0.874 / 0.968), v20-H7에 A 코드 일치 B0 OOF가 이미 있음 → 새 재료 아님, 근사 OOF v2 카드 안 지음(BA 0.6428 vs 0.6402, 잡음 안). (c) ≥ 0.740 96팀(+1) · ≥ 0.760 53팀(0), 우리 279위; 0.740 위 팀원 158명의 12-10 뒤 공개 노트북 · 데이터셋 0 → "0.74 위 길은 공개에 없음" 닫음. 새 단서: shookiyama(Team Aillis 0.801) GLM-5.3 · Flash 고정밀 GGUF 공개(12-05 · 07) → v21-H2 후보 |
| v21-H2 | **GLM 칸 정밀도 올리기(후보, 조사 전)**: A의 GLM-5.3 · Flash 우도 칸은 iq3xxs 조각을 씀. shookiyama(0.801 팀)가 공개한 고정밀 GGUF(ntl-w-g8 약 0.8TB, w-f8 약 0.34TB, t4f 층 조각)로 같은 칸을 바꾸면 GLM 무리 판별이 오르는지 — T4 · 입력 크기 · 시간 장부가 먼저 | 미정(조사 뒤 매김) | **조사 끝(design 1d98fd7 · 결과 807ec48)**: shookiyama Q8(w-g8 801GB · w-f8 341GB, gguf-split 원시 조각) → R43 덮개 10.9 ~ 18.5 % → **닫음**. 남은 길 tbn12321 IQ4_XS(GLM-5.3만, A와 같은 조각 꼴 39조각 361GB, 덮개 22.1 %, 나쁜 쪽 18.6 %). 기대 LB +0.001(−0.001 ~ +0.003), P(≥ +0.002) 약 0.15, 공개 OOF상 GLM 쌍은 iq3로 이미 0.996. **S1 판정(19:5x): 칸2가 비어 있어 낮은 순위 카드로 감** → 같은 T1이 P0 커널 둘(iq3 대조 · iq4xs2, 900행, GPU 합 ≤ 2.6h) 빌드 · push. 문턱: GLM 이진 BA Δ ≥ +0.010. FAIL이면 끝 |
| v21-H3 | **Open Pool 단계 재현기(R71, S8 28회 3.1)**: 사본 셀 8 · 23 · 24 · 37의 pool 의존 칸(TF-IDF · LinearSVC · extra 표본)을 CPU로 재현. 교정 관문(결과 전): 판 22 재현이 판 20보다 Δ ≤ −2 SD(LB −0.100과 부호 맞음). 통과 시 후보 셋(① AUC > 0.9 출처 뺌 ② + adisak 109k ③ + claude_code만) 대리 Δ ≥ +2 SD · 맞춤 시간 < 1.2배면 사본 제출 1회 | 0 ~ +0.01, 약 15 % | **닫음(22:3x, S1)**: 관문 FAIL(퇴화) — Av734p20 · Av22c · V46 모두 실행 중 pool이 블렌드에 안 닿음(svc_w · tfidf_w · distort_w 0, COMP_SEC 0, comp_stack 안 돎; pool 기대 칸은 v13으로 미리 맞춘 prefit core 하나), Δ ≡ 0 → 후보 안 잼. v19-H9 −0.100은 pool 내용이 아니라 채점 런 한 번의 사건(추정). design 09ba4dd · result 8475d36 |
| v21-H4 | **우리 쪽 새 카드 찾기(R72)**: LB 민감도 표 · queue-ramp 남은 오류 · A OOF 혼동 · Av734p20 채점 런 견고성(같은 바이트가 한 런에 −0.100, v19-H9) → 카드 3 ~ 5개(E × p · R73 grep 줄) | — | **끝(22:4x)**: 카드 4장(design 73c81a3, result 2568df3). 안 판 레버 = V1 실효 덮개(느린 노드에서 S10 마감 없음 → V1 조용한 shrink). E×p: ① V1 --prefetch +0.0014 ② GSQ 시간 가드 +0.0010 ③ train 패스 미리 계산 +0.0006 ④ CLM 9h 가드 ≈0(보호). ① → v21-H8 |
| v21-H5 | 아이디어 (a) 공개 상위 커널끼리 블렌드 · 스태킹(다른 계열 확률 섞기, 공개 OOF 대리) | — | **닫음(22:5x)**: 숨은 test 코드 대회라 출력 섞기 불가, ≥ 0.730 커널은 한 계열(같은 입력 28개). A에 없는 계열은 aikhmelnytskyy cl 무리 하나(대리 M1 +0.0133이나 ATB 규칙 M2 +0.0015 FAIL), 카드 6장 E×p 모두 < +0.0005. design 9ca298d · result 572ab17 |
| v21-H6 | 아이디어 (b)+(c) 새 공개 데이터로 우리 판독기 재학습 · A 칸 교체(R65 다섯 번 FAIL과 다른 점 필수) + 형제 class LM 다른 무리로 넓히기 | — | **끝(23:0x)**: 카드 4장(design a2e5b29, result 56edc4e). sanpier GPT class LM 학습 39개 데이터셋에 adisak 없음 → GPT 넷 완전 패널 7,831개(×1.9). CPU 전이 대리 GPT BA Δ +0.0467 PASS(교정 관문은 FAIL이라 p 그대로). ① → v21-H12, ② → v21-H13, ③ 12-14 뒤, ④ 안 냄 |
| v21-H7 | 아이디어 (d) 후처리 · 클래스 사전확률 · 문턱 · test 분포 맞추기(BA 지표) | — | **닫음(22:4x, S1)**: 카드 5장 모두 대리 P0 FAIL(K5 온도 −0.0004, K2 무리 안 균형 −0.0004, K3 18-way 편향 +0.0011 → A 무게로 −0.0048 과적합, K1 Sinkhorn 재조정 −0.0015, K4 EM prior −0.0089; K6 헝가리안 v11-H1에서 닫힘). 대리 예측 수가 이미 거의 균형(클래스당 128 ~ 166). design ff216d8 · result 0ac73ee |
| v21-H8 | **V1 `--prefetch` P0**(H4 카드 1): 같은 노드 Flash · GLM-5.3 × {없음, prefetch} 400글씩. 문턱(결과 전): 점수 바이트 같음 ∧ 전체 시간 −15 % 이상 ∧ RAM < 27GB → PASS면 Av734p20 셀 29 한 줄 사본 커밋 + R69 1회 제출(나빠지지 않음 확인). GPU ≤ 1.6h, R70 probe 먼저, 칸1 | +0.003 × 0.45 = +0.0014 | **FAIL, 닫음(00:1x)**: 점수 바이트 같음, 그러나 prefetch가 V1을 +67.6 % 느리게 함(1,701 → 2,851 s, page cache 다툼 추정), RAM 3.9 GiB. 이 노드는 빨라 실효 V1 덮개 0.243 ≈ 계획 0.247. GPU 1.27h. design eba1c9d · result 7296a02. → H11 카드 3 p 0.15(E×p +0.0003), 카드 2 p 0.1 |
| v21-H9 | 아이디어 (e) 노트북 안 transductive(test self-training · 가짜 라벨 · 같은 prompt 일관성 · 할당) + (f) A에 없는 새 우도 단계(열린 가중치 무리, R43 장부) | — | **끝(23:0x)**: 카드 6장, 대리 P0 PASS 0(design aabe0fe, result 2db3f8c). test엔 prompt_id 없음, A가 묶음을 되찾아 씀. E2 묶음 안 Hungarian m3 +0.0050 ~ +0.0059(2 SD 아래, 8 rep 모두 ≥ 0) → 묶음 후보 → v21-H14. F1 참조 LM 우도: Gemma-4-12B −0.0026, Qwen3-8B −0.0018, Qwen3-4B −0.0018, Qwen3.5-2B −0.0004, Llama-8B +0.0011 모두 FAIL(공개 yuna5577 특징). E1 · E3 · F2 · F3 닫음 |
| v21-H10 | **PC: 열린 베이스 우도 특징 P0**(H9 (f) 첫 탐침): Qwen3-8B-Base NF4 글 단위 우도 통계 12열을 A 근사 OOF에 더함. 판정 judge_h10.py(결과 전 b03853e): Δ ≥ 2√(f/2699) ∧ 고침 > 망침 × 1.3. 무작위 자기 대조 Δ −0.0119(보수적 판정) | 낮음(추정 +0.001 × 0.15) | **닫음(23:2x)**: Δ −0.0041(2SD 0.0133), 고침 94 / 망침 105, 우도 단독 BA 0.12. PC 26.7분, GPU 최대 12.6 GiB, 디스크 56 % |
| v21-H11 | H4 카드 3 train 패스 미리 계산 + 카드 2 GSQ 시간 가드 장부 미리 짓기(R50, push는 H8 P0 뒤) | +0.0006 · +0.0010 | T1 ctx_a11a4c5d140a: 카드 3 빌드 · CPU 점검 21/21 PASS(design abfb053, result 0015e56; K1 trpre 0.3h · K2 trchk 0.35h, 문턱 max|ΔZtr| **K2 PASS(01:3x)**: K1 trpre3 16.5분 · K2 trchk 20.3분(GPU 0.61h), max|ΔZtr| 0.0, gauss argmax 1.0, 가짜 test 바이트 같음, 런마다 0.167h 아낌. 데이터셋 `blkbeansoymilk/ntl-v21-h11-trpre-ds` ready(77MB). result 5b89953 → Av734tp 커밋 = v21-H15 |
| v21-H12 | **GPT class LM + adisak 패널**(H6 ①): sanpier GPT 4-tag LM 어댑터에서 adisak GPT 넷 4,000패널 이어 학습 → A의 같은 칸 어댑터 · head만 교체(R51 같은 구조). 문턱: sanpier 재현 0.672±0.02, head 4-way Δ ≥ max(0.025, 2√(f/600)) ∧ 구간 아래 > 0, A_w 흉내 18-way Δ > 0 | +0.002 × 0.25 = +0.0005 | 빌드 끝(design afd27ad, result 4b05597): 데이터셋 `blkbeansoymilk/ntl-v21h12-data`(adisak GPT 완전 패널 4,000 + dev 200, CC BY 4.0), 커널 `ntl-v21-h12-gptp0`(stop 3.9h / hard 4.5h), expq `v21_h12_gptp0` queued(H14 · K1 · iq43 뒤). 판정은 S1이 judge_h12.py |
| v21-H13 | **gpt-5.5 ↔ kimi 짝 태그 LM**(H6 ②, 새 마지막 단계): PC 3060 약 2.5h. 문턱 18-way Δ ≥ 2√(f/2699) ∧ 고침 > 망침 × 1.5 | +0.0015 × 0.15 = +0.0002 | **FAIL, 닫음(01:5x)**: 18-way Δ 0(바뀐 행 0), head 2-way 0.800 < A 짝 안 0.847; dev(adisak) 0.92까지 오름 → 공식 글과 어긋남(추정). PC 123분 |
| v21-H14 | **Av734e2 = Av734p20 + E2 묶음 안 Hungarian**(H9 E2): R67 LB 탐침(R47 예외 아님, 빈 제출 칸 · 같은 추론 비용). 문턱(결과 전): LB ≥ 0.736 채택 · 0.733 ~ 0.735 묶음 · ≤ 0.732 닫음. **LB가 기준 0.734를 넘으면(0.735 등) 카드 판정과 별개로 기준 교체(v22) · 오케스트레이터에 알림**(S7 32회) | +0.002 ~ +0.005 × 약 0.15 | 커밋 `ntl-v21-h14-av734e2b` v1 PASS(5m17s, pool [245586], E2 selftest ok, design ab6bcba · result d4cdfdf) → **제출 59761747(12-13 00:46 KST, 12-12 UTC 3회째, 남은 몫 2)** 채점 중 |
| v21-H15 | **Av734tp = Av734p20 + train 패스 미리 계산**(H11 카드 3, prefetch 없음): 같은 점수 바이트, 런마다 S10 −0.167h → V1 창 늘어남(느린 노드에서만 덮개 이득). 문턱(결과 전): LB ≥ 0.735 기준 교체, 0.733 ~ 0.734 묶음, ≤ 0.732 닫음 | +0.0003(빠른 노드면 0) | 커밋 `ntl-v21-h11-av734tp` v1 COMPLETE(5m19s, pool [245586], 입력 37 absent 0, TRPRE env match True; design 9943d20 · result 7eca420) → **제출 59764307(01:4x, 12-12 UTC 4회째, 남은 1)** 채점 중 |
| v21-H16 | 아이디어: **PC 3060 카드**(A 칸 같은 꼴 · Kaggle 런 미리 계산 산출물로 V1 덮개 늘리기 · 정직 OOF 새 특징) | — | **끝(02:3x)**: 카드 1 keep 층 사본 FAIL · 카드 2 묶음 되찾기 닫음 · **카드 3 gauss 정직 OOF 맞춤 P0 경계 PASS**(PC 02:11 ~ 02:32, q8v5: 쌓기 Δ +0.0032 [+0.0009, +0.0060] ≥ max(2SD 0.0027, 0.003), 고침 8 / 망침 1; SD 과소 가능 → 경계). result 117fe45 → v21-H18 |
| v21-H17 | 아이디어: **남은 오류(GPT · Claude · Gemini · GLM 무리 안)를 가를 안 쓴 신호**(문체 · 토크나이저 비 · 같은 prompt 상대 특징 · adisak로 학습한 무리 안 CPU head), CPU 대리 바로 잼 | — | T1 ctx_96c8541e2557 02:0x |
| v21-H18 | **Av734oof = Av734tp + q8v5 gauss prm을 정직 OOF 특징에 맞춤**(H16 카드 3 B안): 배포는 prm 파일만 바뀜(채점 GPU 0). 문턱(결과 전): ≥ 0.736 채택 · > 0.734면 v22 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음. A안(q14v5도 OOF, Kaggle 0.6h)은 그 뒤 | +0.002 × 0.3 = +0.0006 | T1 ctx_25c8012243b3 02:3x: PC prm → 데이터셋 → 커밋 → S1 제출(12-12 UTC 남은 1칸) |
