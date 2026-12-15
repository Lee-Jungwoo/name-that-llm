# v22-H10 banany338 small-experiments-explained v2(실측 0.740): V51과 같은지 · 다르면 R64 사본 (설계, 결과 전 — 커널 런 · LB 전)

- 가설 한 줄: banany338 `name-that-llm-0-738-small-experiments-explained` **V2**("0.738 code + Kimi/ATLAS pair fusion", 판 실측 0.740)의 채점 경로를 바이트 사본으로 내면 우리 LB가 기준 Avkir 0.737보다 R64 문턱(+0.002) 위.
- v22 기준 구성(R18): Avkir(kirilltym V27 바이트 사본, LB 0.737). 채점 중: H8 banany V4 사본 59887986, H9 kozykappa V51 사본 59891383.

## 받은 것 (`kaggle kernels pull -m …/2` · 지금 판, 조회만) · 판별 실측 (`web_scores.py` · `web_viewmodel.py`, 익명 웹 API 조회만)
| 판 | sha256(ipynb) | 이름 · 상태 | 실측 |
|---|---|---|---|
| banany v2 (scriptVersionId 382818318) | bad97fd4… | "V2: 0.738 code + Kimi/ATLAS pair fusion", COMPLETE, 23 s(FAST_COMMIT) | **0.740**(bestSubmissionScore = V2) |
| banany v1 · v3 · v4 | — | n_exact 7(v1 취소) | bestSubmissionScore가 V2라 ≤ 0.740 |
| banany v5 · v6(지금 판, run 382976557) | e027e55b… (v6) | "kozykappa 0.741 code + explanation" | v6 제출 59891888 채점 중 |
- 라이선스: API licenseName 없음. 첫 셀 크레딧 = kirilltym V27(Apache-2.0) ← evgendvorkin; 모듈 머리 "Apache-2.0"(siddhantrajhans pipeline-code). pair fusion 출처 주석 "kalidenaiarys (Adaptive Prompts V1, 0.738)".

## 계열 · diff (`diff_h10.py` → `logs/diff_h10.log`, `logs/diff_v*_vs_*.diff`)
- **V27 계열**: 모듈 39 중 37 바이트 같음(V27 · Avkir · H8), pinned dataSources 35 = V51(sourceId까지).
- **v2 vs kozykappa V51(= 우리 H9, 59891383)**: 채점 경로 **다름**. V51은 `sibling_variant.py`(+57) + `duel_apply` 끝 sibling 재선택 블록; v2는 그것이 없고 대신 pair fusion. 주석 1줄 말고 non-writefile 셀은 같음.
- **v2 vs H8(Avkir + MIX_FROM 6 = banany V4)**:

| 곳 | 줄 | 뜻 |
|---|---|---|
| `duel_apply.py` | +30 −0 | `PAIR_FUSION = True` · `fuse_pair()`: Kimi가 적용된 행 중 ATLAS 가까운 쌍(1·2위, kimi-/gpt-/glm- 아닌 쌍)에서 margin = logit 차 + PROBE_WEIGHT × Kimi probe 차로 1·2위를 다시 매겨 `propose` 전에 logits를 바꿈(현재 답이 그 margin 쪽일 때만, 3위는 둘 아래로 둠) |
| `kimi_apply.py` | +5 −2 | `apply_vote`가 (id, labels, previous, idx, probe) hint를 돌려주고 `plan.PAIR_HINT`로 넘김(실패 · 건너뜀이면 None) |
| non-writefile | +18 −1 | MIX_FROM 주석 1줄 + 끝 읽기 전용 요약 셀(제출 파일 안 바꿈, V51에도 있음) |
- 채점 줄 약 35 → R85′(≤ 2줄) 아님, **R64만**(판 실측 0.740 ≥ 0.739).
- v6(지금 판) vs V51: `sibling_variant.py` 2줄(REDUCE_CLAUDE True · JOINT_FAMILIES gemini만) = kozykappa V55 설정(실측 0.738) → 사본 안 함.

## 판단(결과 전 규칙 적용)
- v2 ≠ V51 → 중복 아님. R64: 판 실측 0.740 ≥ 0.739 → **v2 셀 바이트 사본 1칸**.
- 두 변경(V51 sibling · v2 pair fusion)을 합친 판은 새 빌드(R95‴ 공백 중 새 빌드 0, R47) → 짓지 않음. LB 뒤 S1 몫.

## 빌드 (`make_h10.py`)
- kernel_H10 = banany v2 ipynb(bad97fd4…) 셀 그대로 + 우리 metadata(H8 · H9와 같은 kernel-metadata.json 입력 35, `metadata.kaggle` = H8 5키: T4, 인터넷 끔, GPU 켬).
- R80 점검: 코드 셀 == v2(순서 · 바이트), 입력 slug == v2 == V51, pinned sourceId == V51, 파이썬 셀 파싱, pip 없음, `PAIR_FUSION = True` · `MIX_FROM = 6` 있음 · `sibling_variant` 없음.
- 외부 가중치: H8 · H9와 같은 입력 35(각자 라이선스, 우리 계정 아님 — 12-09 해제로 허용, 기록만).

## 예산 · 실행
- Kaggle GPU: FAST_COMMIT 커밋 하나(약 3 ~ 6분, hard 0.5h), 노트북 T4×2. QUEUED 10분이면 R45″ 스크립트 판(`make_h10s.py`). 서버 CPU 수 분. 받기 < 5 MB.
- 감시 `watch_h10.sh`(nohup, Claude 없이, 5분 폴, 12h 상한): 먼저 COMPLETE인 판 → submission.parquet 확인 → 다른 판 지움 → expq submit(R64 1칸, 요청자 S1) → Orca status.
- 제출 ≤ 1. 12-15 UTC 칸: 00:55 UTC 기준 그날 제출 0(지난 둘은 12-14 21:29 · 23:33 UTC).

## LB 문턱(결과 전)
- ≥ 0.739 → R64 두 번 읽기 첫 읽기 통과(기준 교체는 S1). H9(V51) 결과와 함께 S1이 고름.
- 0.738 → 잡음 안, 기준 안 바꿈.
- ≤ 0.737 → 무승부 · 다시 안 냄.
