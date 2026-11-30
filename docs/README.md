# Name That LLM: 대회 준비 과정 전체 정리

v1부터 최종 버전 v11까지, 그리고 v11·v12의 가설 실험까지 이 대회를 위해 준비해 온 과정을 정리한 문서의 목차입니다. 내용은 모두 아래 링크의 하위 문서에 있습니다. 2026-12-01 기준으로 최종 제출은 v11(Public LB 0.610)이고, v12는 가설 12개 중 채택한 것이 없어 제출하지 않았습니다.

## v1~v11 공통

| 문서 | 다루는 것 |
|---|---|
| [1. 사용 데이터셋](01_datasets.md) | 대회 데이터, 18개 라벨, Open Pool과 갱신 이력, 채택하지 않은 외부 데이터, 전처리, 가중치 데이터셋 |
| [2. 학습 fold와 검증 fold 분할](02_fold_split.md) | `prompt_id` 그룹 5-fold, 홀드아웃과 OOF, 누수 주의점, 환경에 따라 달라지는 분할 |
| [3. 모델 구조](03_model_architecture.md) | n-gram 분기, Qwen3 LoRA 분기, 블렌딩, 프롬프트 중심화 |
| [4. 실험 방법](04_experiment_method.md) | 지표, 학습·제출 환경, 설정 체계, 검증 수치를 재고 비교하는 규칙, 제출과 기록 절차 |

## 버전별 변화

| 문서 | 다루는 것 |
|---|---|
| [5. v1 → v11 변경과 개선 분석](05_version_history.md) | 버전마다 바뀐 것, 검증 BA와 Public LB의 변화, 개선 기여 분해(+0.159), 효과가 없었던 시도, 현재 상태, 배운 점 |
| [7. 버전별 모델 구조 다이어그램](07_architecture_by_version.md) | v1~v11 구조를 버전마다 그림 한 장으로(v9~v11은 구조가 v8과 같아 학습·후처리 변경만), 직전 버전 대비 바뀐 곳 표시 |
| [11. 가설 실험 (v11·v12)](11_hypotheses_v11_v12.md) | 가설 24개의 운영 구조, 판정 방법과 잡음, v11 구성 결정, v12 결과(채택 없음), 남은 후보 |

## 분석과 계획

| 문서 | 다루는 것 |
|---|---|
| [6. 회사별 혼동 행렬 (v4, v7, v8, v11)](06_company_confusion.md) | 회사 내부 혼동 행렬을 OOF 2,699개 기준으로 다시 그린 것, 회사 단위 적중률, 헷갈린 쌍, 모델별 recall |
| [8. 아직 헷갈리는 모델 쌍: 지문의 차이](08_hard_pairs.md) | v8 OOF에서 가장 헷갈리는 8쌍의 문체·표지 차이, 설명 가능한 분류기, v8이 틀린 지문의 특징(길이 의존 포함). v10 OOF로 다시 본 결과(어려운 네 쌍은 v9·v10에서도 오르지 않음, 풀 출처 교란 점검) |
| [9. 난제 쌍 데이터 증강 조사](09_aug_pairs.md) | v11 때 어려운 쌍을 위해 조사한 공개 데이터와 품질 점검 |
| [10. v12 난제 쌍 데이터 증강](10_aug_pairs_v12.md) | 무료 API로 만든 데이터(NVIDIA NIM glm-5.3-flash 519행), 새 공개 데이터, 풀 정제 필터와 이진 전이 AUC |
| [외부 데이터 수집 계획](외부데이터_수집.md) | 18개 모델 전체를 대상으로 한 외부 데이터 수집 계획 |

## 원본 기록

| 문서 | 다루는 것 |
|---|---|
| [README.md](../README.md) | 접근 요약과 실행 방법 |
| [EXPERIMENTS.md](../EXPERIMENTS.md) | 실험 1~10, 11-H1 ~ 11-final, 12-H1 ~ 12-H12의 상세 기록 (제출 커널 로그 기준 수치) |
| [analysis_v4/report.md](../analysis_v4/report.md) | v1~v4 비교, 모델별 recall, 혼동 쌍 |
| [analysis_intra_org/report.md](../analysis_intra_org/report.md) | 같은 회사 모델 간 차이 분석 |
| [analysis_intra_org/experiment_plan.md](../analysis_intra_org/experiment_plan.md) | 헷갈리는 쌍 손실 실험 계획 |
| [analysis_v6/report.md](../analysis_v6/report.md) | 회사 게이트 비교 실험 |
| [analysis_pool/](../analysis_pool/) | n-gram 풀 표본 크기 실험과 누수 점검 (v8의 근거) |
| [analysis_v7/](../analysis_v7/), [analysis_v8/](../analysis_v8/), [analysis_v9/](../analysis_v9/), [analysis_v10/](../analysis_v10/) | 버전별 Colab 실행 도구, 노트북 생성·점검 스크립트, 커널 로그, 저장된 OOF |
| [analysis_v11/](../analysis_v11/), [analysis_v12/](../analysis_v12/) | 가설별 설계(`design.md`, 판정 기준), 코드, 로그. v11 최종 구성은 `analysis_v11/v11_final/`, v12 가설 목록은 [analysis_v12/hypotheses_v12.md](../analysis_v12/hypotheses_v12.md) |
| [tools/exp_queue/](../tools/exp_queue/README.md) | v11·v12의 CPU·Kaggle 실험 큐 데몬 |
| [stylometric_features.md](../stylometric_features.md) | 문체 통계 피처 후보 |
| [name_that_llm_high_scorers_report.md](../name_that_llm_high_scorers_report.md) | 상위권 참가자의 구조와 학습 전략 조사 (v11·v12 가설 절반의 출처) |

## 노트북

[v1](../name_that_llm_v1.ipynb) · [v2](../name_that_llm_v2.ipynb) · [v3](../name_that_llm_v3.ipynb) · [v4](../name_that_llm_v4.ipynb) · [v5](../name_that_llm_v5.ipynb) · [v6](../name_that_llm_v6.ipynb) · [v7](../name_that_llm_v7.ipynb) · [v8](../name_that_llm_v8.ipynb) · [v9](../name_that_llm_v9.ipynb) · [v10](../name_that_llm_v10.ipynb) · [v11](../name_that_llm_v11.ipynb) (최종)

가설 실험 노트북(`name_that_llm_v11_H*.ipynb`, `name_that_llm_v12_H*.ipynb`)은 버전이 아니라 가설 하나씩의 실험입니다.
