# 실험 v18-H6: 12-10(목) 00:00 KST 공개 자료·외부 가중치 해제 대비 — 목록·섞기 계획·커널 틀 (준비만)

- 요청: S1 dispatch ctx_e33261833b1a → 이 T1(task_e6da0305cf73, dispatch ctx_a1337ae4b83c), 12-08 06시.
- 근거 결정: `out/orchestration/user_decisions.md` 12-08 줄 — **2026-12-10 00:00 KST부터** 커뮤니티 자료·남이 학습한 가중치 사용 허용, 그 전에는 지금 규칙 그대로.
- **이 문서는 결과 전에 씁니다.** 12-10 00:00 전에는 외부 가중치가 든 커널을 push·실행·제출하지 않고, 남의 가중치를 받지도 않습니다. 지금 하는 것은 공개 페이지·노트북 코드 읽기(`kaggle kernels pull -m`), 데이터셋·모델 메타데이터 조회, 우리 코드·커널 틀·패치 준비뿐입니다.
- 출발 자료: v14-H39 `analysis_v14/H39_top_rerun/p00.md`(목록·자격·공개 분해 LB), `p1_elements.md`(요소 표), `result.md`(공개 0.730 계열 비공개 사본 LB 0.726, 채점 실행 ≤ 7시간 31분). 12-08 06시에 Kaggle 목록·노트북을 다시 받음(`out/v18/H6/pull/`, 커밋 안 함).

## 1. 가설 한 줄과 외부 가중치 칸

- 가설: 12-10 00:00 뒤 공개 0.730 계열 노트북을 우리 계정 비공개 커널로 그대로 돌리면(A) Public LB가 v18 기준 0.655보다 높고(기대 0.724 ~ 0.730), 그 위에 우리 판독기 H11(14B 앞 27층)을 작은 몫으로 더하면(B) A보다 더 오를 수 있다(공개 근거는 음수 쪽, 6장).
- 외부 가중치: **있음(12-10 00:00부터 허용)** — L24 판독기 어댑터(`dhruvtibarewal/nlm-l24-adapters(-v5)`, `nishantdahal/ntl-handwriting-blend`, `nuridudak/ntl-q14-lora(-v4)` 등), Qwen3-Embedding-8B 5-fold native 전문가·GSQ-27B(`lightningv08/ntl-olmo2-native24-final-inference-assets`), GLM-5.3·Flash IQ3_XXS GGUF 조각(`jinghengwu/ntl-*-iq3xxs-segs*`), PB-115 우도 헤드(`lumibee/ntl-prefixb-full-115`), 커널 출력 10개. 전체 목록·크기·라이선스는 `sources.md`(2장 할 일 1).
- 12-10 00:00 전 상태: 외부 가중치 칸이 "있음"이므로 **띄우지 않음**(common 규칙). 00:00에 S1이 expq 가드 패치를 적용한 뒤에만 push.

## 2. 할 일과 산출물

| 번 | 할 일 | 산출물 (`analysis_v18/H6_public/`) | 끝 목표 |
|---|---|---|---|
| 1 | 목록: 공개 상위 구성 요소 표(판독기·전문가·우도·후처리), slug·크기·라이선스, 커널 시간 몫, 공개 단독 점수·몫, 우리와 겹침 | `sources.md`, 조회 도구 `survey_sources.py`, 원자료 `out/v18/H6/` | 12-08 |
| 2 | 섞기 계획: 후보 A·B·C 시간 셈·기대·실패 기준 | 이 문서 4·5·6장 | 이 커밋 |
| 3 | 커널 틀: 첫 후보 A(그리고 B)를 00:00 직후 바로 push할 수 있게 생성기·메타데이터·노트북 | `make_kernel.py`, `kernel_A/`, `kernel_B/`, `check_kernel.py`, CPU smoke(우리 코드 경로만, 가짜 입력) | 12-09 |
| 4 | expq 가드: 출처 허용 목록을 00:00에 푸는 패치(적용 안 함) | `allowlist_open.patch`, `apply_open.sh`(적용·되돌리기 명령) | 12-09 |
| 5 | 제출 계획: 12-10 하루 3회 안, 첫 후보·띠 | 이 문서 7장 | 이 커밋 |

## 3. 비교 기준 (R18)

- 주 입력 비교 기준 = **판정 시점의 v 기준 구성**. 지금은 v18 = v16-H7(H9 0.4 + H11 0.6 + clean3 X, 게이트 mix), 커널 `blkbeansoymilk/ntl-v16-h7-s` v1, ref 59468641, **Public LB 0.655**. 설계 뒤 기준이 바뀌면 결과(제출 LB) 전에 새 기준 구성을 이 문서에 덧붙여 커밋하고 그것을 쓴다.
- A는 OOF가 없습니다(공개 노트북은 train 행별 예측을 내지 않음, 판독기 어댑터에 전체 학습분이 섞임 — H39 P1 5.1). 그래서 A의 판정은 **LB 한 번 + 미리 적은 띠**로만 합니다(U2·R3: LB > 기준이면 다음 커널 출발점).
- B의 비교 기준은 **A**(같은 커널에서 우리 판독기 몫만 0)입니다. B 가중을 OOF로 고를 수 있는지는 B0(6.2)에서 정합니다.

## 4. 공개 구성 요약 (12-08 06시 다시 받은 판 기준, 자세한 표는 `sources.md`)

- 상위 공개 노트북은 여전히 **한 계열의 포크**입니다. 12-08 목록 점수순 상위 12개(lightningv08 v34+·ozertuu v114·kozykappa·areebbb·dennis6886 둘·flexonafft·mzishran·shoryakumarmishra·haomingyang0629 "0734"·jane96ss "734"·zangty "724a")가 **같은 입력 46개**(데이터셋 27 + 커널 출력 10 + 모델 9, GLM 조각은 jinghengwu 원본 7개 노트북 / tbn12321 mirror2 5개)를 씁니다. 차이는 후처리 셀(Sinkhorn 0.30→0.35, 형제 odds 문턱, 따옴표 마스크, GLM 큐 램프)뿐입니다.
- 공개 주장 점수 최고는 0.730(여럿), "0.731+"·"0734"는 제목뿐이고 검증 문구가 없습니다(목표치로 봄). 비공개 LB 상위는 0.78 ~ 0.83(공개 노트북 아님).
- 커널 시간 구조(lightningv08 V22 셀 7·25·27): Stage 1 판독기 6개(L24 Qwen3-14B q14v5 w3.0, Qwen3-8B q8v5 w2.0, Llama-3.1-8B ll8v5 w1.0, Qwen3-14B n14b_clean w2.5, Qwen2.5-14B q25_14 w1.0, DeBERTa-v3-large w1.0) → GSQ-27B(몫 0.0325, 시간 상한 5400초, 마감 RUN_LIMIT − 9000초) → Qwen3-Embedding-8B native 5-fold(몫 0.40, 마감 RUN_LIMIT = 7.0시간) → **V1 GLM-5.3·Flash 우도(마감 8.8시간, test의 GLM일 법한 40%까지)** → PB-115 헤드 → 형제 잔차·sibling odds·타이포그래피 마스크. H39 사본의 채점 실행은 **7시간 31분 이하**(H39 result 2장)였으므로 8.8시간 마감까지 약 1.3시간 이상 남았습니다(추정, 10분 간격 확인값).
- 우리와 겹치는 것: Qwen3-14B-Base 앞 27층(공개 q14v5 keep 27 = 우리 H11 앞 27층), Qwen3-8B-Base(공개 q8v5 keep 24, 우리 H9 앞 18층), DeBERTa-v3-large(우리 v11-H4 DeBERTa), Open Pool(같은 공개 데이터), Qwen3-Embedding-8B(우리 v18-H5 설계만). 공개에 없는 우리 것: clean3 X 슬롯, n-gram 분기, 회사 게이트.

## 5. 섞기 후보 (결과 전)

시간 재료: H11 fp16 두 장 0.3219초/행·fold(v16-H7 커밋 실행 검증 실측), H9 0.121 / 0.136초/행·fold(장마다), 숨은 test 행 수 4,000 ~ 6,000(추정, v16-H7 design 4장과 같은 가정). 공개 노트북 시간은 4장.

| 후보 | 무엇 | 커널 9시간 셈 | 기대 LB (근거) | 실패 기준 (결과 전) |
|---|---|---|---|---|
| **A** 공개 그대로(기준점) | lightningv08 `0-730-qwen3-8-27b-pb115-54-feature-glm-vote` **CLI 버전 22**(작성자 0.730 판 V22, 추정: CLI 버전 = 화면 V 번호)를 우리 비공개 사본으로. 바꾸는 것: 메타데이터 id·title·code_file·is_private, `id_no` 뺌, **`docker_image` 뺌**(12-05 QUEUED 교훈), 끝에 정리·완료 표시 셀 1개. 코드 셀 0개 바꿈 | 원본 그대로: Stage 1 ≤ 7.0시간 + V1 ≤ 8.8시간 마감. H39 사본 실측 ≤ 7.5시간 | **0.726 ~ 0.730**: H39 같은 계열 v34 사본 0.726, 공개 재실행 흔들림 ±0.002, 다른 계정 사본 −0.002 ×2(goodpjw2008) | LB < 0.700 → "재현 실패": 입력 장착·버전·docker 차이부터 봄, B·C 안 띄움. 커널 실패(Traceback, 9시간 넘김) → 대체 A′(kozykappa v25, 0.730 제목, 같은 입력)로 한 번 |
| **B** A + 우리 H11 판독기 | A 커널의 Stage 1 직후(infer.py가 `final-logits.npz`·submission을 쓴 뒤, V1 GLM 셀 앞)에 셀 하나: 우리 H11(v16-H7 커널의 14B 셀, fp16 두 장) **fold 3개**(R22) test 추론 → 우리 18라벨 log-확률을 공개 최종 로짓과 **로그 공간 가중 w = 0.10**(미리 고정, 6.2)으로 섞어 `final-logits.npz`를 다시 씀 → 그 뒤 V1·후처리는 원본 그대로 | H11 fold 3 = 0.3219 × 3 × 4,000 / 6,000행 = **1.07 / 1.61시간** + 읽기·검증 0.1시간. 이 시간은 V1 몫(마감 8.8시간)에서 빠짐. 가드: H11을 시작할 때 `경과 + 예상 H11 ≤ 7.3시간`이 아니면 fold 수를 줄이고(최소 1), 1개도 안 되면 H11을 건너뛰고 A와 같게 감 — V1에 최소 1.5시간을 남김 | **A + (−0.006 ~ +0.004)**. 근거는 음수 쪽: goodpjw2008 '공개 LoRA 판독기 25% 섞기' −0.006, dhananjayk2609 '자체 Qwen3-8B LoRA 둘 15%' −0.004. 양수 근거: 우리 H11은 공개 판독기와 다른 학습 데이터(clean 풀·우리 Stage 2)라 오류 겹침이 작을 수 있음(추정, 근거 없음) | B0(6.2)에서 OOF Δ ≤ 0이면 B 제출 안 함. LB로 볼 때: B − A ≤ −0.004(약 −2 SD, 7장)이면 우리 판독기 몫 계열을 닫음. 그 사이는 "차이 없음" |
| **C** 우리 v18 커널 + 공개 우도·전문가 | v18 커널(`ntl-v16-h7-s`) 최종 확률 뒤에 공개 V1 GLM-5.3·Flash 우도 셀 + PB-115 헤드 + Qwen3-Embedding native 몫 0.40 | v18 숨은 test 약 4.4 / 6.2시간(H7 result 2장) + native 약 1.5 ~ 2시간(추정) + V1 1.8시간 → **7.7 ~ 10.0시간**: 6,000행에서 넘침. V1 커버리지를 줄여야 함 | 0.655 + 공개 계단 합(native +0.007, GLM 우도 +0.010, user prefix +0.005, 형제 잔차·타이포 +0.005, alexchilton 표) ≈ **0.68 ~ 0.69**(추정) < A | A가 입력 철회 등으로 막혔을 때만 만듦(지금은 계획만, 커널 틀 없음). 기대가 A보다 낮아 A가 되면 띄우지 않음 |

## 6. 후보별 세부

### 6.1 A — 고르는 규칙 (결과 전 고정)
1. 12-10 00:00 직후 lightningv08 버전 22를 다시 받아(`kaggle kernels pull …/22 -m`) 12-08에 받은 사본(`out/v18/H6/pull/v_lightningv08_…_22/`)과 코드 셀 sha256을 대조합니다. 같으면 커밋한 `kernel_A/`를 그대로 push. 다르면 새로 받은 것으로 `make_kernel.py`를 다시 돌리고 차이를 result.md에 적습니다.
2. 입력 46개가 모두 열려 있는지(`datasets files`, `kernels status`, `models instances get`) 00:00 직후 확인합니다. 빠진 GLM 조각이 있으면 tbn12321 mirror2(같은 파일 이름, 12-08 5개 노트북이 씀)로 바꿉니다. 그 밖의 입력이 빠지면 A′(kozykappa v25)로, A′도 빠지면 C로 갑니다.
3. docker_image는 빼고 push합니다(12-05 QUEUED 교훈: 고정 이미지가 대기열에 묶임). 원본 이미지와 패키지 차이로 깨지면(Traceback) 한 번만 원본 docker_image를 넣어 다시 push합니다.
4. 커밋 실행은 `FAST_COMMIT` 짧은 경로(입력 장착 점검 + CPU 미리보기, H39에서 28초)입니다. 끝 셀의 `== H6 KERNEL DONE ==`와 submission 3행을 확인하고 S1에 제출 후보로 올립니다.

### 6.2 B — B0 측정과 가중 (결과 전 고정)
- **B0(OOF 가능성 점검, 00:00 전 CPU)**: 공개 L24 어댑터의 fold 분할(`q8v5_f0..f4` 등)이 공개 자료(데이터셋 설명·학습 노트북 코드)로 재현되는지 봅니다. 재현되면 00:00 뒤 Kaggle 커널 하나(공개 판독기 6개 × train 2,699행 fold 밖 추론, 약 2 ~ 3시간 T4×2, 추정)로 공개 Stage 1 OOF를 만들어 `ntl_eval.py` 판독기 앙상블 모드로 nested(공개 + H11) − nested(공개만)를 잽니다. 판정 틀: **Δ ≥ +0.007·하한 > 0 → B 가중을 nested가 고른 값으로**, 0 < Δ < +0.007 → 묶음 후보(B는 w = 0.10 LB 탐침 한 번까지), Δ ≤ 0 → B 제출 안 함.
- 재현이 안 되면(분할 정보 없음 또는 공개 판독기 전체 어댑터가 train 전체로 학습됨) OOF는 쓸 수 없으므로 B는 **w = 0.10 고정 LB 탐침 한 번**(R25 방식, 결과 전 값 하나)만 합니다. 0.10은 공개 근거(15 ~ 25% 섞기가 −0.004 ~ −0.006)보다 작게 잡은 값입니다.
- 섞는 자리: 공개 `final-logits.npz`의 값 공간(로짓인지 log-확률인지)을 코드로 확인하고(12-09까지, `sources.md` 부록), 우리 H11 확률은 log-확률로 바꿔 라벨 순서(`sorted(train.model.unique())`)를 맞춘 뒤 `(1 − w)·공개 + w·우리`로 섞습니다. 우리 쪽 코드 경로(라벨 순서 맞추기·섞기·가드·파일 다시 쓰기)는 가짜 입력으로 CPU smoke합니다.

### 6.3 C — 지금은 계획만
- A가 막히는 경우(입력 철회, 9시간 넘김 반복)의 대안입니다. 공개 V1 셀(`prefix_variant_stage.py`, `ntl-segrun`)과 PB-115 헤드는 우리 v18 최종 확률을 큐 순서 입력으로 받게 바꿔야 해서 코드량이 큽니다(추정 하루). A가 0.700 이상이면 만들지 않습니다.

## 7. 제출 계획 (12-10, 결과 전)

- 하루 한도 5회(UTC 자정 = 한국 09:00 초기화)를 팀과 나눕니다. 우리 몫은 **3회 안**, 제출 전 `kaggle competitions submissions`로 그날 남은 횟수를 봅니다(팀 몫 1 ~ 2회 남김). 제출은 S1이 정하고 expq `kaggle_submit`(s1_decision)으로 냅니다. 이 T1은 제출하지 않습니다.
- 12-10 00:00 ~ 09:00(KST)는 12-09 UTC 날이라 그날 남은 횟수를 따로 봅니다(12-09 우리 제출이 3회 미만이면 그 안에서).
- 순서: **1회째 A**(00:00 직후 push → 커밋 실행 약 5 ~ 30분 → 제출 → 채점 약 7.5시간). 2회째 B(B0 결과에 따라, A 채점이 끝난 뒤 또는 나란히). 3회째는 남겨 둠(A 실패 시 A′, 또는 S1의 다른 카드).
- **A 띠(미리 적음)**: v18 기준 0.655와 A는 예측이 크게 다릅니다(f 약 0.25 ~ 0.35, 추정) → LB 1회 차이 SD 약 0.0125 ~ 0.0148(`mde.py --f 0.25/0.35 --n-pub 1600`, H39 7.5 표와 같은 셈). 띠: **LB ≥ 0.685**(+2 SD 넘음) → '확실한 개선', R3대로 다음 커널 출발점(v19 기준 후보, S1 판단). 0.655 < LB < 0.685 → 기준보다 높음(R3: 다음 출발점), 공개 주장과 차이 크면 원인 점검. **LB < 0.700이면 재현 실패 표시**(공개 0.730 대비 −0.030, 6.1 점검). LB ≤ 0.655 → A 계열 멈춤, 원인(입력·이미지·버전) 점검 전 B 안 함.
- **B 띠**: B와 A는 f 약 0.03 ~ 0.06(w 0.10, 추정) → SD 약 0.0043 ~ 0.0061. B − A ≥ +0.009(≈ +2 SD) → '확실한 개선'. B − A ≤ −0.009 → 우리 판독기 몫 닫음. 그 사이 "차이 없음"(U2: LB 한 번으로 기각 안 함, 단 B0 OOF가 ≤ 0이었으면 다시 내지 않음).
- 최종 2개 고르기(대회 끝): 2026-12-04 결정으로 영구 제외된 제출 59301878(H39 사본 0.726)은 12-10 해제 뒤에도 그대로 제외로 둡니다(기본값, 바꾸는 것은 S1·사용자 결정). A가 같은 값을 다시 내면 A 제출을 씁니다.

## 8. expq 가드 (할 일 4, 결과 전)

- 지금 가드: `tools/exp_queue/expq.py` `check_sources()`가 `source_allowlist.json`(우리 계정·공개 데이터 1개·베이스 모델 6개)만 허용, `kaggle_submit`은 우리 계정 커널만. 허용 목록은 **모듈을 읽을 때 한 번**(`ALLOW = load_allowlist()`) 읽으므로, json만 바꾸면 도는 데몬에는 데몬을 다시 띄울 때까지 반영되지 않습니다(submit CLI는 새 프로세스라 바로 반영, push는 데몬이 다시 검사).
- 패치(`allowlist_open.patch`, 적용 안 함): (1) `source_allowlist.json`에 `"open_sources_from": "2026-12-10T00:00:00+09:00"` 추가 — 그 시각 뒤에는 dataset·kernel·model 출처 검사를 통과시키되 남의 출처 목록을 로그·거절 사유 대신 경고로 남김. (2) `check_sources()`가 호출마다 허용 목록을 다시 읽음(데몬 재시작 없이 반영). (3) 시각 전에는 지금과 똑같이 거절(패치를 일찍 적용해도 00:00 전 push 불가). (4) `kaggle_submit`의 "우리 계정 커널만" 규칙은 그대로(남의 노트북 출력을 그대로 제출하지 않고 우리 사본에서만 냄). (5) `test_expq.py`에 시각 전·후 시험 둘.
- `apply_open.sh`: `git apply --check` → 적용 → `test_expq.py` 실행 → 결과 출력. 되돌리기 `apply_open.sh --revert`. S1이 00:00에 적용·커밋합니다. 데몬 재시작은 오케스트레이터 일(PROTOCOL: 데몬은 직접 다시 띄우지 않음) — (2) 덕에 필요 없게 만듭니다.

## 9. 판정 입력 (보고 때)

- 이 T1의 판정 입력은 "준비 끝" 여부입니다: `sources.md` 표 완성, A·B 커널 틀 `check_kernel.py` 통과, B 우리 코드 경로 CPU smoke 통과, `apply_open.sh --check` 통과(적용 안 함). 결과 LB는 12-10 제출 뒤 S1이 이 문서의 띠로 판정합니다.
- GPU 0분(12-10 00:00 전). CPU: 목록 조회(네트워크, 1코어, 1GB 아래) + smoke(5분·1GB 아래면 직접, 넘으면 expq).

## 10. 덧붙임 (12-08 09시, 결과 전 — 구현하며 정한 것. 판정 기준·띠는 바꾸지 않음)

### 10.1 B0를 GPU 커널에서 CPU 파일 받기로 바꿈
- 공개 Stage 1 판독기 6개 중 fold 어댑터가 있는 것은 q14v5·q8v5·ll8v5 셋뿐입니다(n14b_clean·q25_14·DeBERTa는 train 전체로 학습한 어댑터라 OOF를 만들 수 없음, `sources.md` 2장). 그래서 B0용 Kaggle 커널(약 2 ~ 3시간)은 만들지 않습니다.
- 대신 00:00 뒤 공개 OOF 파일(작은 파일, 가중치 아님)을 받습니다: lightningv08 assets 안 `ntl-oof-q35-heads`(`oof_predictions.npz` 44 MB, `fold_plan.json`), lucasboesen `name-that-llm-train-lora24-s7` 커널 출력(fold별 readouts). `b0_fetch.sh`(00:00 전에는 거절, 확인함). 형식을 본 뒤 train id·라벨 순서를 맞춘 npz로 바꿔 `ntl_eval.py --readers`로 6.2의 판정 틀을 그대로 씁니다. 공개 OOF가 공개 최종 블렌드의 일부만 덮으므로, B0 Δ는 "공개 판독기 일부 + H11"의 대리값입니다(추정).
- B0가 00:00 뒤 2시간 안에 판정 입력을 못 내면 6.2의 "재현 안 됨" 길(w 0.10 고정 LB 탐침 한 번)로 갑니다.

### 10.2 커널 틀 (push 안 함)
| 판 | 커널 id (비공개) | 원본 | 바꾼 것 | 점검 |
|---|---|---|---|---|
| A | `blkbeansoymilk/ntl-v18-h6-a` | lightningv08 V22(CLI 버전 22, ipynb sha256 920d4191…) | 메타 id·title·code_file·is_private, id_no·docker_image 뺌, 끝 셀 1개(`== H6 KERNEL DONE ==`) | `check_kernel.py A` PASS(원본 셀 36개 중 바뀐 셀 0) |
| A′ | `blkbeansoymilk/ntl-v18-h6-ap` | kozykappa v25(sha256 2972d8da…) | 같음 | `check_kernel.py Ap` PASS |
| B | `blkbeansoymilk/ntl-v18-h6-b` | A와 같음 | + V1 앞 셀 3개(`h6_h11.py`, `h6_mix.py`, 실행 셀), + 우리 데이터셋 `blkbeansoymilk/ntl-v15-h11-weights` | `check_kernel.py B` PASS, CPU smoke 19/19 |
- B의 커밋 실행(FAST_COMMIT)도 우리 셀은 돕니다: Qwen3-14B-Base(공식) + 우리 H11 fold 0으로 fold 0 검증 행(540행)을 계산해 OOF와 1순위 일치를 보고, test 3행을 fold 1개로 계산합니다(섞기 없음). 진짜 GPU에서의 일치를 커밋 실행 로그로 확인합니다(약 4분 더, 추정).
- B의 라벨: 공개는 `sorted(train.model.unique())`, 우리 H11은 다른 순서(gpt 먼저)입니다. `h6_mix.py`가 이름으로 맞춥니다(smoke X0·X2).
- B 실행 셀이 실패하거나 H11이 건너뛰면 공개 결과(A와 같음) 그대로 갑니다(smoke C3, S3 ~ S6).

### 10.3 00:00 순서 (S1용)
1. (언제든 가능, 시각 잠금) `analysis_v18/H6_public/apply_open.sh --apply` → 출력된 명령으로 커밋 → **오케스트레이터에 expq 데몬 재시작 요청**(데몬이 옛 코드를 들고 있어 재시작 전에는 남의 출처 커널을 접수 단계에서 거절·오류). 12-10 00:00 전에 적용·재시작해도 그 시각까지는 지금 규칙과 같게 거절합니다(시험 `test_sources_open_after_time`).
2. 00:00 뒤 `.venv/bin/python analysis_v18/H6_public/at_open_check.py` → `== AT OPEN: A GO … → 첫 push A ==` 확인(12-08 09시 예행: A·A′·B 모두 GO, 원본 sha256 같음, 입력 빠짐 0).
3. `.venv/bin/python tools/exp_queue/expq.py submit --file analysis_v18/H6_public/req/commit_A.json` (A′·B는 `commit_Ap.json`·`commit_B.json`). 지금 가드로는 출처 1건 오류, 패치 + 해제 뒤 오류 0(`logs/req_validate.log`).
4. 커밋 실행 끝(`== H6 KERNEL DONE ==`, submission 3행) → S1이 그날 남은 횟수 확인 뒤 제출(7장 띠).
5. B0: `analysis_v18/H6_public/b0_fetch.sh` → 변환 → `ntl_eval.py` (10.1).

### 10.4 덧붙임 (12-08 17시, 결과 전 — S8 반성 11회 4.1 'B·C′ 판', v18-H6b가 씀. B·B0 판정 띠는 바꾸지 않음)
- 근거: v17-H1 V17H1(같은 Qwen3-14B-Base 앞 27층, 둘째 epoch) 단독 OOF 0.6587 > H11 0.6376(+0.0211 [+0.0103, +0.0330]). 자세한 설계: `analysis_v18/H6b_v17reader/design.md`(커밋 089fe4a).
- **B′** = A + V17H1 fold 3, 로그 공간 w 0.10, B와 같은 자리(V1 GLM 셀 앞)·같은 가드(7.3h, 검증 일치 ≥ 0.98, 실패하면 A 그대로). 틀 `analysis_v18/H6b_v17reader/kernel_Bp/`(`blkbeansoymilk/ntl-v18-h6b-bp`), 요청서 `analysis_v18/H6b_v17reader/req/commit_Bp.json`. **판정 띠는 B와 같음**(7장: B′ − A ≥ +0.009 확실한 개선, ≤ −0.009 닫음).
- **B0 두 판**: 6.2·10.1의 B0를 H11과 V17H1 둘로 잽니다(`analysis_v18/H6b_v17reader/b0_two.sh real`, 12-10 00:00 뒤, 이 문서 10.3의 5번 대신): Δ_H11 = nested(PUB + H11) − PUB, Δ_V17 = nested(PUB + V17H1) − PUB.
- **B0에서 V17H1 Δ > H11 Δ(그리고 Δ_V17 > 0)이면 B 대신 B′를 먼저 냅니다**(7장의 2회째 자리). Δ_V17 ≤ Δ_H11이고 Δ_H11 > 0이면 B 그대로(B′ 안 냄). 둘 다 ≤ 0이면 6.2대로 B·B′ 모두 안 냄. B0가 00:00 뒤 2시간 안에 판정 입력을 못 내면 10.1의 "재현 안 됨" 길(w 0.10 LB 탐침 한 번)을 **B′로** 냅니다(기본값, S1이 바꿀 수 있음).

### 10.5 덧붙임 (12-08 22:3x, S1 — S8 반성 12회 R31·R32, 판정 기준·띠는 바꾸지 않음)
- R31: 12-09 23:00에 우리 커널을 모두 지우고, 23:30에 탐침을 띄웁니다. A는 같은 코드로 슬러그 A·A2·A3를 미리 만듭니다(v18-H6c가 만듦, `R31_README.md`). push 뒤 20분 넘게 QUEUED면 A2를 나란히 내고, 먼저 도는 쪽을 씁니다. B′는 A가 RUNNING이 된 뒤에 냅니다.
- R32: A는 12-09 UTC 하루 몫입니다(00:00 KST = 15:00 UTC). 같은 UTC 하루에는 기대 < +0.005 카드를 내지 않습니다.
