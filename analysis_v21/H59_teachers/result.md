# v21-H59 result: 한 바탕 여러 선생 증류 우도 대조 — FAIL(① 즉시 닫음)

design `d75f2be` · judge `66b649a`(둘 다 결과 전). PC 3060 run 13:44:45 ~ 14:35:48(S1 띄움, git de44d9a), **6/6판 · GPU 51분**, 받기 34 GB(끝나고 모두 지움). 서버 CPU 약 25분(R76 · dry-run · 판정). 제출 0.

**판정 입력 줄(`logs/judge_h59.log` 원문)**: `판정 입력: H59 ① A_CG 0.4848 A_KG 0.5448; Cq 위 짝 head Δ -0.0004 [-0.0011, 0.0] 고침 0/망침 1 2SD 0.0007 섞음 +0.0004 → FAIL`

## 숫자
- ① 짝 AUC(train 날것, 방향은 결과 전에 정함): **A_CG 0.4848**(GLM 둘 300 대 Claude 다섯 750, C_CG = NLL_opus − NLL_glm), **A_KG 0.5448**(kimi 150 대 gpt-5.5 150, −C_KG). 둘 다 0.62 아래 → **결과 전 규칙대로 즉시 닫음.**
- 참고(판정 밖): 특징 하나씩 AUC 최고 GLM vs Claude d_glm 0.5574, kimi vs gpt-5.5 C_KG 0.5448. R3d-03 ① 패널 LR 5-fold AUC GLM vs Claude **0.5523**(문턱 0.75).
- ② Cq(BA 0.7302) 위 nested 짝 head: CG Δ −0.0004 [−0.0011, 0.0] 고침 0 / 망침 1(적용 479행, fold w 0.2 · 0.3 · 0.9 · 0.7 · 0.2), KG Δ 0.0000(w 모두 0, 적용 144행), 합침 **Δ −0.0004**, 섞음 대조 +0.0004.
- 판마다 nll/토큰(PC 로그, 토큰 가중): opus 3.834 · glm 3.541 · kimi 3.486 · base 3.470 · gemini 3.793 · dsv4f 3.686. 행 평균 NLL: base 3.634 · opus 4.018 · glm 3.708 · kimi 3.641 · gemini 3.955 · dsv4f 3.862.
- 왜(추정): 학생들은 바탕과 다르기는 함(행 NLL corr vs base 0.973 ~ 0.987, ΔNLL 표준편차 0.13 ~ 0.19, opus · glm ΔNLL 서로 corr 0.51). 그러나 그 이동이 선생 집과 맞지 않음 — 추론 · 수학 trace로 학습한 "증류 일반 이동"이 산문 답 문체를 옮기지 못했다는 R1d-01 카드의 위험 그대로. 가중치도 바탕과 거의 같음(R76 텐서 대조에서 증류판 r ≥ 0.997).

## 실행 기록
- 외부 가중치(design 표): Qwen3.5-9B 바탕 · Claude-Opus-4.6 v2 · GLM-5.1 · Kimi-K3 · Gemini-3.1-Pro · DeepSeek-V4-Flash 증류, 모두 Apache-2.0, GGUF Q4_K_M sha256 고정(`models_h59.py`). 받기 386 · 81 · 210 · 132 · 182 · 194 s.
- 판마다 셈 1,561/1,561행, 237 ~ 238 s(0.152 s/행), 올리기 55 ~ 57 s, GPU 7.12 GiB(정점 8.12 GiB). 정상성 FAIL 없음.
- 파일: `out/v21/H59/pc/nll_{base,opus,glm,kimi,gemini,dsv4f}.npz`(각 0.89 MB; md5 35d1ecda · 7d9cbb92 · 677082e7 · 83ee2b25 · e9ceb694 · 562232dc, PC · 서버 같음) · `nll_*.log` · `run.log` · `judge_h59.json`.
- R76 · R80 · smoke: design 참고(`logs/r76_head.log`, `logs/r76_tensors.log` 여섯 PASS, `logs/test_nll_h59_f32{1,0}.log`, `logs/dryrun_real_kimi.log`, `logs/pc_smoke_h59.log`).

## 다음
- **닫음 제안.** R1d-01 카드 규칙대로 같은 P0에 묶인 R1d-03(Kimi 큐 증류 순위) · R1d-04(27B Opus 증류 대조) · R1d-07(Claude 형제 대조)도 닫힘(① A_CG 0.48 < 0.68). R3d-03(패널 AUC 0.55 < 0.75, opus 열 단독 cen_opus 0.515 · d_opus 0.532)도 닫음.
- 남는 것: PC 7B ~ 9B "추론 증류" 학생 우도 계열은 집 경계를 못 가름 → 같은 꼴 카드(다른 증류 학생 · 더 큰 바탕)는 R73 grep에 이 줄을 붙여 거름.

## 삭제함
- PC `/home/linux/jw/h59_gguf/*.gguf` 6개(34.0 GB, 스크립트가 셈 뒤 바로 지움; 남은 것 `*.dl.log` 6개 수 KB). 서버 scratch `kimi.gguf`(5.78 GB, R80 dry-run) · dry-run 부분 npz.
- 남김: nll npz · 로그 · judge json. PC venv-ntl에 gguf 0.19.0(uv --no-deps) 남김, 토크나이저 `/home/linux/jw/models/Qwen3.5-9B-tok`(20 MB) 남김(다른 Qwen3.5 카드용, 작음).
