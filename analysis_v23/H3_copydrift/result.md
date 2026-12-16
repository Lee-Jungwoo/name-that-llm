# v23-H3 결과: kalidenaiarys v5 바이트 사본 LB 0.730(원본 실측 0.743, −0.013) 원인 — S1 12-16 15:0x

**결론(추정, 강함)**: 원인은 우리 사본 빌드가 원본 notebook metadata의 **환경 고정(docker_image byod sha · dataSources datasetVersion 고정)을 떼고 최신 Kaggle 이미지로 돌린 것**으로 봅니다. 같은 V5 계열을 Kaggle UI로 fork한 남의 판(bigbag1983 ntl-0743-fork v1 · csvyyds ntl-743-lv-kimi-atlas-fork v1 · helen0 ntl-v52-p743 v1)은 모두 판 실측 **0.743**을 재현했습니다. 우리 사본만 0.730입니다.

## 확인한 것 (배제)
| 후보 | 결과 |
|---|---|
| 점수 귀속(다른 판의 점수를 v5로 잘못 봄) | 아님 — GetKernelViewModel bestSubmissionScore = **v5 0.743**(scriptVersionId 383039501), 현재 v7도 0.743 |
| 코드 차이 | 아님 — 코드 셀 56 = 56, 바이트 같음 |
| 입력 자료 판 차이 | 아님(거의) — dataset_sources 13개 모두 lastUpdated ≤ 12-12(v5 런 12-15 11:15Z 전), kernel_sources estopadilla/ntl-glm-prefix-ab 11-15 v2 그대로, model_sources는 판 번호 고정 |
| **환경 고정 뗌** | **차이 있음** — 원본 kernel-metadata `docker_image gcr.io/kaggle-private-byod/python@sha256:2757e0c7…`, notebook metadata.kaggle `dataSources`(datasetVersion id 34개 고정). 우리 사본은 metadata.kaggle 다듬은 5키(H8 꼴) → 이미지 · 판 고정 없음 = 채점 때 최신 이미지 |

## 같은 꼴 장부 (우리 바이트 사본 vs 원본 실측)
| 사본 | 원본 실측 | 우리 LB | 차 |
|---|---|---|---|
| Avkir(kirilltym V27) | 0.737 | 0.737 | 0 |
| banany4(banany338 V4) | 0.738 | 0.738 | 0 |
| koz51(kozykappa V51) | 0.741 | 0.741 | 0 |
| banany2(banany338 small-exp V2, Kimi/ATLAS pair fusion) | 0.740 | **0.736** | −0.004 |
| kalidenaiarys v5(dual family + Kimi fusion) | 0.743 | **0.730** | −0.013 |
- 어긋난 둘은 모두 Kimi 쪽 융합(kimi_apply · duel_apply 고침)이 든 판입니다. 이미지 · 라이브러리 차이에 민감한 길로 봅니다(추정). 시간 가드(우리 노드가 느려 Kimi가 빠짐)도 남은 후보지만, Kimi가 빠지면 바탕(≈ 0.738 ~ 0.741) 근처로 돌아가야 하므로 −0.013(바탕 아래)은 '단계가 잘못 돎' 쪽에 더 맞습니다(H56 0.684 꼴).

## 한 일
- **autopilot 멈춤**(pid 4066629, 12-16 15:0x, 원래 상한 18:00) — 같은 꼴(최신 이미지 바이트 사본) 자동 제출이 칸을 쓰지 않게. watch.log에 'AUTOPILOT END: S1 멈춤'.

## 다음 수 (제안)
1. **사본 빌드 규칙 고침(R100 제안)**: 바이트 사본은 원본 metadata의 docker_image · dataSources(datasetVersion) 고정을 **그대로 둔다**. QUEUED가 나면(12-13 H19 꼴) 스크립트 커널 · 다른 슬롯으로 — 고정을 떼는 것은 마지막 수, 떼면 R88 리허설(Kimi · ATLAS rows_scored > 0, 단계 시간)을 먼저.
2. **가르는 시험 1칸**: kalidenaiarys v5를 고정 그대로(이미지 · 판) 다시 사본 → LB 0.743이면 원인 확정, 다시 0.730이면 시간 · 노드 쪽.
3. dennis6886 v42(실측 0.744)는 같은 docker 2757e0c7 계열 — 고정 그대로 사본일 때만 후보. 그 전에는 내지 않음.
4. autopilot 다시 켜기는 1 · 2 뒤(관문 ⑥ '환경 고정 유지' 추가).
