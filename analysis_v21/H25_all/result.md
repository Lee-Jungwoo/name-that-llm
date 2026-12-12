# v21-H25 result: Av734all 합친 대리 **FAIL** → 내지 않음 (세 단계 Δ +0.0120 < T 0.0184)

판정 제안: **FAIL(design c5a59eb 4장)**. Av734all은 push · 제출하지 않습니다. 미리 지은 빌드(6bc77dc)는 남깁니다. 단독 LB 넷(H14 · H15 · H18 · H19)이 다 나온 뒤 함께 닫을지는 S1이 정합니다.
- 커밋: design `c5a59eb` → 1단계 `dd6faf5` → 빌드 `6bc77dc` → 이 결과.

판정 입력: 세 단계 합친 Δ +0.0120 [+0.0051, +0.0187](고침 304 / 망침 197, 2 SD 0.0069) < T = max 단독 0.0115 + 0.0069 = 0.0184 → FAIL. 이 틀의 단독 값은 gauss −0.0003 [−0.0021, +0.0015](19 / 22), rcc +0.0089 [+0.0022, +0.0160], E2 +0.0081 [+0.0042, +0.0120]입니다. 참고로 rcc → E2(gauss 없음)는 +0.0152 [+0.0081, +0.0225]입니다(T 0.0187 아래).

- 2026-12-13 04:4x KST. T1 v21-H25(task_6cd2a3af57ed, dispatch ctx_a1a047d5028d). design `c5a59eb`(결과 전: 문턱 · 경계 규칙).
- 비교 기준: v21 = Av734p20(LB 0.734). 대리 기준은 B0 A 근사 OOF(wBA 0.6402)입니다.
- 자원: 서버 CPU 약 2분(`nice -n 10`, 2스레드; 대리 24 s, smoke 30 s). GPU 0, 제출 0.

## 1. 1단계 대리 (`proxy_all.py`, `logs/proxy_all.log`, `logs/proxy2_noGauss.json`)
- 틀:
  - 반복 20 × 프롬프트 150 × 3행 = 9,000행입니다.
  - 묶음은 capped_agglo thr 0.15로 되찾았습니다. 같은 프롬프트 쌍의 재현율은 평균 0.845입니다.
  - 2 SD = max(paired, 2 × 프롬프트 군집 bootstrap SD)입니다.

| 비교 | BA 전 → 후 | Δ | 95 % 구간 | 고침 / 망침 | 2 SD | 반복 Δ ≥ 0 |
|---|---|---|---|---|---|---|
| rcc 단독(이 틀) | 0.6419 → 0.6508 | +0.0089 | [+0.0022, +0.0160] | 207 / 126 | 0.0069 | 0.85 |
| E2 단독(이 틀) | 0.6419 → 0.6500 | +0.0081 | [+0.0042, +0.0120] | 156 / 85 | 0.0039 | 0.80 |
| **rcc → E2 (Δ2)** | 0.6419 → 0.6571 | **+0.0152** | **[+0.0081, +0.0225]** | 331 / 195 | 0.0072 | 0.85 |
| (참고) rcc → E2, 참 프롬프트 묶음 | 0.6419 → 0.6587 | +0.0169 | [+0.0096, +0.0242] | 338 / 187 | 0.0074 | 0.95 |
| (참고) E2 몫, rcc 위 | 0.6508 → 0.6571 | +0.0063 | [+0.0025, +0.0103] | 145 / 90 | 0.0040 | 0.80 |

- 무리별 바뀜 비율(rcc, A 무리 답 행 중)은 GPT 8.2 % · Claude 3.4 % · Gemini 2.6 % · GLM 13.0 %입니다(json `fam_change_share`). MAXCH로 건너뛴 판은 0입니다.
- **design 4장 판정 (gauss 없이)**:
  - 다시 잰 단독(rcc +0.0089, E2 +0.0081)은 원 측정 최댓값 +0.0115보다 작습니다. 그래서 T = 0.0115 + 0.0072 = **0.0187**입니다.
  - Δ2 + gauss 상한 0.0060 = **0.0212 ≥ T** → **NEED_GAUSS**(경계 FAIL 아님).
  - Δ2(0.0152) 하나로는 T에 못 닿습니다. 세 단계를 직접 재야 PASS/FAIL이 정해집니다.

## 2. (지난) S1 결정 요청 — S1 04:3x 승인, PC 05:11 DONE(17분, 특징 지움)
- `run_pc25.sh`: PC GPU 약 17분(q8v5_f0..f4 전체 행 특징, H18S와 같은 feats_q8 호출) + CPU 약 5분(`gauss_frame.py`, 같은 표본의 gauss 기준 · 후보 점수)입니다. 상한 1h, 특징은 끝나면 지웁니다.
- 산출 `out/v21/H25/gauss_scores.npz`(약 3 MB)를 서버 같은 경로로 가져오면 `proxy_all.py out/v21/H25/proxy3 --gauss out/v21/H25/gauss_scores.npz`로 판정합니다(1분 안).
- smoke(서버, 가짜 특징 D 300): gauss_frame 6 s → proxy --gauss 끝까지 돎, ix 일치 assert 통과.
- 답이 없을 때 기본값(design 3장): GPU 안 씀 → 미결, 내지 않음.

## 4. 세 단계 대리 (`logs/proxy3.log`, `logs/proxy3_all.json`; gauss_scores.npz sha256 `9e504f5f…`, PC run_pc25.sh)
- 서버 CPU 3분(`nice -n 10`, 2스레드).
- 같은 표본 9,000행입니다. 기준은 A 근사 L + 0.073 · gauss(in-sample fit)이고, 후보는 OOF fit gauss → rcc → E2입니다.

| 비교 | BA 전 → 후 | Δ | 95 % 구간 | 고침 / 망침 | 2 SD |
|---|---|---|---|---|---|
| gauss 단독(OOF − in-sample fit, 쌓기) | 0.6420 → 0.6416 | −0.0003 | [−0.0021, +0.0015] | 19 / 22 | 0.0018 |
| **세 단계 합침** | 0.6420 → 0.6539 | **+0.0120** | **[+0.0051, +0.0187]** | 304 / 197 | 0.0069 |

- **판정(design 4장)**:
  - T = max(0.0115, rcc 0.0089, E2 0.0081, gauss 0.0032 · −0.0003) + 2 SD 0.0069 = **0.0184**입니다.
  - Δ 0.0120 < T → **FAIL**. 구간 아래 끝은 > 0입니다.
- 읽기(추정):
  - 이 틀에서 gauss OOF 맞춤은 효과가 없습니다(−0.0003). H16 · H18S의 +0.0032는 기준이 표본 반복 200 · 300번대(fold 안 표본)였고, 이 틀의 프롬프트 150개 전체 표본에서는 재현되지 않았습니다.
  - 합친 판이 rcc → E2(gauss 없음) +0.0152보다 낮습니다. 기준에 in-sample gauss가 들어가면 rcc · E2가 고칠 행이 조금 줄어드는 것으로 봅니다(겹침).
  - rcc · E2 두 단계만 합친 것도 문턱(0.0187)에는 못 닿습니다. R74 기준으로는 합친 판 하나도 통과하지 못했습니다.

## 삭제함
- scratchpad smoke(가짜 특징 5 × 2,699 × 300 fp16 약 8 MB · 점수 npz) · make_h25 가짜 실행 폴더(수 MB). PC 특징 약 0.9 GB(run_pc25.sh가 지움).
- 남김: `out/v21/H25/gauss_scores.npz`(2.5 MB, 대리 점수), `out/v21/H25/proxy/` · `proxy3/` json, `kernel_Av734all/`(push 안 함, 단독 LB 뒤 다시 쓸 수 있음).

## 3. Av734all 미리 빌드 (S1 04:3x 요청, push 안 함; `make_h25.py`, `logs/make_h25.json`) — MAKE PASS
- 노트북 `kernel_Av734all/ntl-v21-h25-av734all.ipynb`(sha256 `3b60ff46…`, 44셀)는 Av734oof(H18, `59c85251…`)에 세 가지를 더한 것입니다. 모두 출처 바이트 그대로입니다.
  - H19 c(`88671a39…`)의 셀 A를 pool assert 셀 바로 뒤에 넣었습니다.
  - 후처리 셀(Av734p20 셀 34) 바로 뒤에 H19 셀 B → H14 E2 셀(e2b `015591fb…`) 순서로 넣었습니다.
  - infer.py: H18 판(TRPRE)에 H14 e2_assign + write_pred(S)를 넣었습니다. 그 안에서 H19 Gte 저장 블록이 E2 블록보다 앞에 옵니다(호출 두 곳은 H14와 같음).
- 점검:
  - N: Av734oof 대비 다른 셀은 infer.py뿐입니다. `l24_predict` 원문이 같으므로 TRPRE 키의 l24 sha도 그대로입니다. compile도 됩니다.
  - M: 메타 차이는 id · title · code_file · dataset_sources(+ resid-ds)입니다. ipynb `metadata.kaggle`은 trimmed 다섯 키이고 docker는 없습니다.
  - F(가짜 test 600행, 셀 B → E2 셀 exec): rcc 38행 → E2 18행이 바뀌었고 = 직접 계산(decide → e2_assign)과 같습니다. npz · gte가 없으면 둘 다 건너뛰어 바이트가 그대로입니다. E2 FAST selftest가 돌고, write_pred가 Gte 두 파일을 저장하고 E2를 적용합니다(S 없으면 그대로).
  - R: `req/av734all.json`(FAST_COMMIT, timeout 1.0) · `req/submit_av734all.json`(s1_decision) expq validate 오류 0.
- 새 슬러그 `blkbeansoymilk/ntl-v21-h25-av734all`은 S1 승인 뒤 push합니다(대리 PASS일 때만).
