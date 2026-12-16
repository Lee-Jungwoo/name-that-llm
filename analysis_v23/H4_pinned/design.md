# v23-H4 design (결과 전): R100 가르는 시험 — 공개 판 바이트 사본을 환경 고정 그대로 (S1 12-16 15:1x, T1 task_7cd5bcdc02f1)

## 가설 한 줄
우리 kalidenaiarys v5 바이트 사본(ntl-r98-kalidenaia-dualfamilypr-v5)이 LB 0.730(원본 실측 0.743)으로 떨어진 것은 **실행 Docker 이미지가 달랐기 때문**이다(원본 31481 `2757e0c7…` / 우리 31523 `fc720c15…`). 원본 이미지를 고정한 같은 바이트 사본은 0.743을 재현한다.

## 바꾸는 요소 하나
`kernel-metadata.json`의 `docker_image` = 원본 런 이미지, `docker_image_pinning_type` = `"original"`. 입력 출처는 원본 런이 실제로 mount한 판 번호로 고정한다(아래 2장: 결과적으로 지난 사본과 같은 판이므로 **실제로 다른 것은 이미지 하나**). 셀 바이트 = 원본(pull 파일 그대로, sha 아래).

## 1. 원본 metadata (Kaggle 웹 GetKernelViewModel `kernelVersionId` = 채점된 런, 익명 조회 · `kaggle kernels pull -m`)
| | kalidenaiarys v5 (실측 0.743) | dennis6886 v42 (실측 0.744) | 우리 옛 사본 ntl-r98-kalidenaia-dualfamilypr-v5 (LB 0.730) |
|---|---|---|---|
| 런 | scriptVersionId 383039501, 12-15 03:48Z, COMPLETE, uptime 227 s (FAST_COMMIT 미리보기) | 383139218, 12-15 08:35Z, COMPLETE, uptime 212 s | 12-15 12:02Z |
| 실행 이미지 (runInfo) | dockerImageVersionId **31481**, `gcr.io/kaggle-gpu-images/python@sha256:2757e0c7d1e0…` | **31481**, 같은 `2757e0c7…` | `pull -m` docker_image `kaggle-private-byod/python@sha256:fc720c15545e…` (= 31523, 아래 관찰) |
| kernel pinning | DOCKER_IMAGE_PINNING_TYPE_ORIGINAL, originalDockerImageId 31481 | ORIGINAL, 31481 | (지정 없음 = 최신) |
| kernel-metadata docker_image (pull -m) | `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f` | 같음 | fc720c15… |
| machine_shape · GPU · internet | NvidiaTeslaT4 · on · off | 같음 | 같음 |
| notebook metadata.kaggle | dockerImageVersionId 31508, accelerator nvidiaTeslaT4, dataSources 35개(competition 1 · datasetVersion 13 · kernelVersion 1 · modelInstanceVersion 20) | **없음**(pull 파일 metadata = kernelspec만) | H8 꼴 5키(이미지 · dataSources 없음) |
| 런이 mount한 datasetVersion (runInfo dataSources) | 21119693 · 21159757 · 21203279 · 21251556 · 21532459 · 21536432 · 21537243 · 22662151 · 22706711 · 23934402 · **24003291** · 24019209 · 24019273 | 같은 13개 id (mount 경로 일부는 옛 꼴 `/kaggle/input/<slug>`) | 판 지정 없음 → 12-15 최신 |
| kernelVersion | 369866875 = estopadilla/ntl-glm-prefix-ab **v2** | 같음 | 최신 = v2 |
| modelInstanceVersion 20 | kernel-metadata에 판 번호 포함(`…/int3-t4-p7/2` 등) | 같음 | 같음 |
| 셀 | ipynb sha256 `453d7a2823c3…`, 코드 셀 56 | ipynb sha256 `10eb5a531637…`, 코드 셀 51 | 코드 셀 = 원본 v5 (H3) |
| 라이선스 | viewmodel license None, 노트북에 표기 없음 | None, 표기 없음 | — |

**datasetVersion id → 판 번호** (`ds_versions.py`, Kaggle API; 로그 `logs/ds_versions.log`): 13개 중 12개는 판이 v1 하나뿐. lightningv08/ntl-olmo2-native24-final-inference-assets만 판 34개: **24003291 = v34**(12-12 01:39, id 순서로 siddhantrajhans v1 12-12 07:38 = 24019209 앞 · v33 뒤 유일). notebook metadata에 적힌 23972653 = **v33**(12-11 14:28; sanpier v1 12-11 01:56 = 23934402 와 v34 사이 유일).

### 결과 전 관찰 (H3 고침 둘)
1. **v5 런은 olmo2 v34를 mount했다**(runInfo 24003291). notebook metadata의 23972653(v33)은 fork 때 남은 낡은 값이다. 따라서 우리 옛 사본(판 지정 없음 → 최신 v34)과 원본은 **입력 판이 같았다**. v33 → v34 차이는 `gpt-tag-contrast/*.json` 3개 추가뿐이며(`files_*_v33/34.tsv` diff) v5 코드는 이 경로를 읽지 않는다(grep 0). → 남은 환경 차이는 **이미지 하나**(31481 vs 31523).
2. H3의 "UI fork 3개가 0.743 재현"(bigbag1983 · csvyyds · helen0)은 kalidenaiarys v5가 아니라 **banany338 small-experiments V7 계열**의 fork이다(옛 사본 대비 diff 148,256 B로 banany338 v7과 같음, kalidenaiarys v5 셀과 다름). csvyyds는 31523(fc720c15)에서 0.743을 냈으므로 "31523이면 다 떨어진다"는 아니다 — kalidenaiarys 코드(Kimi 융합 · duel_apply)가 이미지에 민감한지가 이 시험의 질문이다.

## 2. 우리 사본: 그대로 둔 것 / 바꿀 수밖에 없는 것
| 항목 | 처리 |
|---|---|
| ipynb 바이트 | pull 파일 **그대로 복사**(sha 같음, notebook metadata.kaggle 포함 — kalidenaiarys는 31508 · 35 dataSources 원문, dennis는 없음 원문). CLI가 push 때 outputs 비우고 source 합치는 것은 Kaggle 쪽 동작 |
| `docker_image` | 원본 pull -m 값 그대로 `gcr.io/kaggle-private-byod/python@sha256:2757e0c7…` (거절되면 runInfo 꼴 `gcr.io/kaggle-gpu-images/python@sha256:2757e0c7…`로 한 번 더, 결과에 적음) |
| `docker_image_pinning_type` | `"original"` (새로 넣음: 원본 kernel의 pinning 값과 같음) |
| `dataset_sources` | 13개 모두 **판 번호 고정** `owner/slug/N` — v1 12개 + `lightningv08/ntl-olmo2-native24-final-inference-assets/34` (원본 **런**이 mount한 판) |
| `kernel_sources` | `estopadilla/ntl-glm-prefix-ab/2` (런의 kernelVersion 369866875 = v2) |
| `model_sources` · `competition_sources` · machine_shape · enable_gpu · enable_internet(false) · language · kernel_type · keywords([]) | 원본 그대로 |
| 바꿀 수밖에 없는 것 | `id` · `title`(slug와 맞춤) · `code_file`(파일 이름) · `is_private: true` · `id_no` 뺌 |
| 슬러그 | `blkbeansoymilk/ntl-v23-h4-kalv5pin` · `blkbeansoymilk/ntl-v23-h4-den42pin` |

push 뒤 확인: push 응답 · `kaggle kernels pull -m <우리 커널>`의 docker_image가 `2757e0c7…`인지(지난 사본은 이 값이 fc720c15였음). 2757e0c7이 아니면 **제출하지 않고** 결정 요청.

## 3. 0.744 판 고르기 → **dennis6886 v42**
| 판 | (a) 이미지 | (b) 남의 재현 기록 | (c) 라이선스 | (d) 런 |
|---|---|---|---|---|
| **dennis6886 v42** | **31481 2757e0c7 = kalidenaiarys v5와 같음** | **3개**: areebbb v47 "Exact dennis6886 V42"(코드 차 빈 줄 3개, 31508) 0.744 · banany338 v11(꼬리 증명 셀 11줄 → 2줄만 다름, 31523) 0.744 · mizeroluckygall v21(같은 꼬리 차이, 31523) 0.744 | 표기 없음 | 커밋 212 s, 원본 0.744 계열 원조 |
| areebbb v47 | 31508 | dennis v42의 재현 자체 | 없음 | 174 s |
| banany338 v11 · mizeroluckygall v21 | 31523 | dennis v42의 재현 | 없음 | 235 s |
| evgendvorkin v47 | 31481 | 없음(dennis 셀 51개 + 424줄 덧붙임) | 없음 | 359 s |
| aikhmelnytskyy v40 | 31499 | 없음, 자기 데이터셋 2개 추가 | 없음 | 490 s |
| kishor1123 v1 | 31481 | 없음(셀 크게 다름 +1852 −1134) | 없음 | 404 s |
- 까닭: (a)와 (b)를 모두 만족하는 판은 dennis v42 하나. 이 채점 경로가 31481 · 31508 · 31523 세 이미지에서 0.744를 냈으므로 이미지 민감도가 낮다(추정) → 기준 후보로 가장 안전. (d) 채점 런 시간은 공개 값이 없음; 커밋 런은 FAST_COMMIT 미리보기라 시간 차이 정보가 없다(같은 V27 계열 파이프라인, 9h 안 — 0.744 원본이 채점 끝났으므로).

## 4. 판정 (결과 전, 숫자 고정)
- **K = ntl-v23-h4-kalv5pin LB**: 0.742 ~ 0.744 → **R100 확정**(원인 = 이미지; 입력 판은 이미 같았음). ≤ 0.733 → 원인은 시간 · 노드 쪽(R100 기각). 0.734 ~ 0.741 → **미결**(R64‴ 두 번 읽기).
- **D = ntl-v23-h4-den42pin LB**: ≥ 0.743 → v24 기준 후보(S1 판정). ≤ 0.741 → 참고. 0.742 → 참고(S1).
- 덧붙임(해석만): K가 R100 확정이고 D ≥ 0.743이면 사본 규칙 R100 + autopilot 관문 ⑥으로 충분. K 미결 · 기각이면서 D ≥ 0.743이면 "Kimi 융합 판만 불안정" 쪽.
- 주 비교 기준(R18): 판정 시점 v23 기준 koz51 LB 0.741.

## 5. 예산 · 실행
- 서버 CPU: 빌드 · R80 점검 몇 분. Kaggle GPU: 커널 2개, 각 커밋 런 = FAST_COMMIT 미리보기(원본 227 s · 212 s) ≪ 원본 + 1h. 채점 런은 제출 때 Kaggle 쪽. 받기: 커널 출력 각 < 5 MB.
- push는 expq(`kaggle_kernel`, timeout_h 1.0, QUEUED 포함). QUEUED 10분(다른 우리 커널 RUNNING이면 5분) → R45 같은 바이트 새 슬러그 + 옛 것 지움 → 그래도 막히면 스크립트 커널 꼴(make_h9s 꼴, 같은 docker_image · 판 고정) → 그래도 막히면 결정 요청(기본값: 고정 뗀 판은 **내지 않음**).
- 감시: `watch_h4.sh` nohup — 두 커널 각각 COMPLETE + submission.parquet 확인 + 우리 커널 pull -m docker_image = 2757e0c7 확인 → `req/submit_*_auto.json`(s1_decision, 메시지에 원본 · 판 · 'R100 pinned copy') → expq submit. ERROR/CANCEL · 이미지 불일치 · 상한(WAIT_H 6h)이면 제출 없이 끝, 로그.
- 제출 ≤ 2(오늘 UTC 우리 제출 0, 12-16 06:14Z 확인). autopilot은 다시 켜지 않음.
- 외부 가중치(12-09 해제): 원본 두 판의 dataset 13 · model 20 · kernel 1 그대로(slug · 판 위 표), 라이선스 표기 없음(공개 노트북 · 공개 데이터).
