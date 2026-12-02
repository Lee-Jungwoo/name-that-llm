# 실험 14-H9 결과: 어려운 쌍 DeBERTa 이진 전문가 (쌍 질량 보존 재분배)

작성: S3 "v14 실험 H9" (dispatch ctx_608a68fe4c14), 2026-12-03. 숫자는 로그에서 그대로 옮깁니다. **판정은 S2가 합니다**(이 문서에는 쓰지 않습니다).

## 1. 실행 기록

| 항목 | 값 |
|---|---|
| 노트북 | `name_that_llm_v14_H9.ipynb` (생성 `make_v14_H9.py`, v11-H4 노트북 md5 aeb225d1…의 셀 0~21 + H9 셀 2개) |
| 실행 사본 | `out/v14/H9/run/p0.ipynb` (gem), `main.ipynb` (glm, fg53, fgfl) (`colab/make_deb_run.py all`) |
| 시작 가중치 | `out/v11/H4/ntl_deb_v11h4_stage1.pt` (Stage 1b, md5 7e8c71a25a23d3d0ec04957bab563d6c, 읽기만) |

### 진행 기록
- 2026-12-03 01:2x: h9_eval selftest(R1·R2·R4·R5)와 p0_eval selftest를 서버에서 짧게 직접 확인했습니다(각 1분 안). 공식 selftest는 expq `v14_h9_selftest`로 냈습니다.
- smoke(`smoke_cpu.py`)는 expq `v14_h9_smoke_cpu`로 냈으나 앞에 무거운 작업(S5 감사, H7, H3)이 있어 1~2시간 대기가 예상되어,
  S2 지시(msg_a82597ab69c7)로 **서버에서 직접** 돌렸습니다(nice 10, OMP/MKL 2스레드, MemAvailable 3GB 아래면 멈추는 감시 포함, 로그 `logs/smoke_cpu.log`).
- smoke 1회차(01:22~01:29): 점검 35/36. 틀린 하나는 T1 줄 검사 문자열이었습니다(smoke venv scikit-learn 1.9.1에서 StratifiedGroupKFold 분할이 커널과 달라 "False"가 찍힘. 실행 사본은 그래서 oof_v4.npz fold를 씀). smoke 검사만 고쳤습니다(노트북은 그대로).
- smoke 2회차(직접, S2 지시 msg_835fe214a432): **점검 37/37 맞음, 467초, "== SMOKE 끝 =="**. 진짜 짝 파일 정제 뒤 행 수 gem 12,332 / glm 11,660(low 1,223행 제외) / fg53 6,714(low 1,193행 제외) / fgfl 9,134, 누수 0행, E1 스텝 771 / 729 / 420 / 571, train 쌍 단위 gem·glm 150짝, fg53·fgfl 149짝 + 1행. T3 머리 복사 차이 0, 이어 하기 산출물 = 처음부터 끝까지 산출물(최대 차이 0).
- 큐의 v14_h9_smoke_cpu는 취소했습니다. 공식 selftest v14_h9_selftest는 큐에 그대로 둡니다.
- 2026-12-03 01:51:24 S4(ctx_ea59e09f0ee3)에 gem P0 Colab 요청(msg_dd9ce524ee7a, 본문 out/v14/H9/req/s4_request_p0.md), requests.md 기록.
