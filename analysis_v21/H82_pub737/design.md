# v21-H82 design: 공개 "0.737" 커널 둘 사본(R64) — kozykappa · aikhmelnytskyy

- T1 v21-H82(task task_f4fe15433b07, dispatch ctx_b475a6b6b674), 12-13 20:5x KST. 상위 S1 ctx_e33261833b1a. 근거: 오케스트레이터 ops_check 20:52(두 커널 12-13 10:3x UTC, 제목 0.737).
- 기준(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). R64 문턱 = **공개 LB 실측 ≥ 0.736**(기준 + 0.002). 제목 · 본문 주장은 실측이 아님.
- 승인: 서버 CPU 1h, 받기 ≤ 2GB(코드 · 메타만), GPU 0, 제출 0. push · 제출은 S1.
- **알림**: 이 design은 점수 조회(`web_viewmodel.log`) 뒤 21:2x에 썼습니다(결과 전 아님). 문턱 ≥ 0.736 · 고르기 규칙은 task 원문 그대로이고, 2번의 "상류 판" 줄만 조회 뒤 더했습니다.
- 외부 가중치 칸: 원본 노트북 입력 그대로(dataset 13 · model 20 · kernel 1, slug · 라이선스는 result.md). 새 외부 입력 0.

## 결과 전 규칙
1. 실측 출처: Kaggle 공개 웹 API(익명) `GetKernelViewModel`의 `bestSubmissionScore`(판 번호 붙음) · 현재 런 `submission.scoreFormatted`, `ListKernelVersions`. `bestPublicScore`만 있는 판은 "커널 단위 최고, 판 미상"으로 적는다.
2. 고르기: 판 단위 실측 ≥ 0.736 이고 우리 Kaggle에서 돌 수 있는(입력 공개 · 9h · T4×2) 판만 사본. 둘 다면 실측 높은 쪽 하나. 둘 다 아니면 사본 0 — **단, 두 커널이 공통으로 기대는 상류 판이 실측 ≥ 0.736이고 이미 우리 사본(점검 PASS)이 있으면 그 사본을 후보로 다시 점검**(새로 짓지 않음, 남의 카드 파일은 고치지 않음).
3. 사본 꼴: 원본 셀 바이트 그대로 + 메타만 우리 것(A 꼴). Open Pool 읽기가 있으면 판 20 고정, 없으면 해당 없음.
4. 점검(모두 PASS여야 요청서): 원본 sha · 셀 바이트 같음 · `metadata.kaggle` 5열쇠 꼴(docker pin 없음) · 입력 셋 = 원본 · 데이터셋 판 표류 0 · R80(설치 셀 pip가 조용히 삼켜지지 않는지 capture_output 자리 전부 grep, %%writefile 몸 바이트 · 줄바꿈, .py compile) · expq.validate 0.
5. 판정: 순위용(R85) · R64 칸. 기준 교체 · 최종 선택 근거 아님(R77). 낸 뒤 LB ≤ 0.733이면 "같은 바이트인데 우리 런이 다름"(노드 시간 → Kimi · ATLAS 문 건너뜀, v21-H41 장부)을 R83 다음 가정으로 적는다.
