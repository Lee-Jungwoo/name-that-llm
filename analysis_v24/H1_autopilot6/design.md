# v24-H1 design (결과 전): autopilot(R98′)에 R100 관문 ⑥ · 고정 사본 빌드 넣고 다시 켬 (S1 12-16 23:0x, T1 task_444e415b3c2f)

## 가설 한 줄
v23-H4가 R100(바이트 사본은 원본 채점 런의 환경 그대로)을 확정했으므로(고정 사본 2 / 2 실측 재현 0.743 · 0.744, 고정 뗀 사본 0.730 · 0.736), autopilot이 **원본 채점 런의 docker 이미지 · 입력 판을 그대로 고정한 사본만** 내게 하면 공개 0.745+ 판이 나올 때 그 실측을 LB로 가져온다(+0.001 이상).

## 바꾸는 것 (`tools/workflow/pub_measured_watch.py` · `.sh`)
1. **빌드 = make_h4 꼴**(`analysis_v23/H4_pinned/make_h4.py`): ipynb = `pull -m` 파일 바이트 그대로(옛 빌드는 metadata.kaggle을 H8 5키로 바꾸고 JSON 다시 씀), kernel-metadata = 원본 `pull -m` 값에서 `id · title · code_file · is_private(true)`만 바꾸고 `id_no` 뺌, `docker_image` = 원본 값, `docker_image_pinning_type: "original"`, `dataset_sources` · `kernel_sources` = 원본 **채점 런**이 mount한 판 번호(`owner/slug/N`), model_sources는 원래 판 번호 포함.
2. **채점 런 찾기**: 걸린 판 v가 웹 `bestSubmissionScore`면 그 `kernelSessionUrl`의 `scriptVersionId`, 현재 판이면 `kernelRun.id` → `GetKernelViewModel{kernelVersionId: 런}`(v23-H4 `web_vm_v5try.log`에서 이 꼴만 그 런을 돌려줌)로 런 정보: `kernelRun.kernelVersionNumber`(= v 확인), `runInfo.dockerImageDigest` · `dockerImageVersionId`, `dataSources`(DATASET_VERSION id · KERNEL_VERSION id · MODEL_INSTANCE_VERSION mountSlug), `kernel.dockerImagePinningType`.
3. **입력 판 번호**:
   - kernel: KERNEL_VERSION id(= 그 커널의 런 id) → `GetKernelViewModel{kernelVersionId}`의 `kernelVersionNumber`(확정).
   - model: mountSlug 끝 판 번호(확정) = 원본 model_sources(대소문자 무시).
   - dataset: Kaggle API 판 목록(`ds_versions.py` 꼴). 판 하나뿐 → v1(확정). 여럿 → **런 시각 이전 마지막 판**(추정) + **id 순서 검사**: 같은 런의 판 하나뿐인 dataset들(id ↔ 날짜 확정)로 datasetVersion id 앞뒤 날짜 구간을 만들고, 고른 판의 날짜가 그 구간 밖이면 '판 불확실' FAIL. (v23-H4 수작업 결과 olmo2 = v34와 같은 규칙.) 웹 `GetDatasetHistory`는 익명으로 `totalItems`만 줘서(12-16 탐침) 쓰지 않음.
4. **관문 ⑥ 새로 — 환경 고정 = 원본 채점 런**: 사본 kernel-metadata의 (a) docker_image digest = 런 `dockerImageDigest`(또는 `pull -m` docker_image, 둘이 다르면 FAIL), (b) `docker_image_pinning_type = original`, (c) dataset · kernel · model 출처 집합과 판 번호 = 런 mount 값(빠짐 · 더함 · 판 다름 · 판 불확실 → FAIL). 원본에 docker_image가 없으면(최신 이미지로 채점된 판) 그대로 통과하되 로그에 '이미지 고정 없음(원본 최신)' 표기. 런 정보를 못 읽으면 FAIL(까닭 로그).
   - push 뒤 제출 전 덧검사(v23-H4 `watch_h4.sh` 꼴): 우리 커널 `pull -m`의 docker_image digest = 원본 런 digest가 아니면 **제출 안 함**(로그 '⑥ push 뒤 FAIL').
   - R45″ 스크립트 판도 같은 kernel-metadata(이미지 · 고정 · 판) 그대로.
5. **관문 ① 고침** (아래 3장).
6. ⑤ 이미 낸 사본에 v23-H4 고정 사본 `ntl-v23-h4-kalv5pin` · `ntl-v23-h4-den42pin` 더함(dennis v42 자체는 다시 내지 않음).
7. `.sh` 상한 UNTIL 기본값 = **2026-12-23 15:00 KST**(다음 주간 리셋). S1 멈춤 = kill(그대로).

## 3. 관문 ① 다시 봄
- 지금 ① 'V27 바이트 같은 %%writefile 모듈 ≥ 35개'는 공개 0.744 판 7개 모두 FAIL(20/35 · 20/38 · 33/41 …, watch.log 12-16). 0.744 계열은 dennis6886 v42에서 갈라져 V27과 같은 모듈이 20개 안팎이다.
- R100 뒤 근거: 사본 재현은 계보와 무관 — 고정 뗀 사본 5개 중 재현(Avkir · H8 · H9 · H10 …)과 하락(kalidenaiarys v5 0.730 · 0.736)을 가른 것은 이미지(v23-H4 K: 코드 셀 같고 이미지만 다름 → 0.730 vs 0.743), 고정 사본 2 / 2 재현. 따라서 ①을 '재현 보증'으로 둘 근거는 없고, 재현 보증은 ⑥(환경 고정)이 맡는다.
- ①의 남는 몫: autopilot이 **재현이 관찰된 계열 안**에서만 혼자 내게 하는 울타리. 재현이 관찰된 판(Avkir = V27 39/39, kalidenaiarys v5 36/40 vs V27, den42pin 35/35 vs den42pin)은 모두 V27 또는 den42pin과 같은 모듈 비율 ≥ 0.90.
- 받아 둔 공개 판 25개(실측 0.743 ~ 0.744, `out/v22/autopilot/*/pull`, 12-16 23:1x 셈): max(V27 같은 수, den42pin 같은 수) / 후보 모듈 수 — 0.80 이상 22개, kirilltym v35 0.54, piloli rune-fork 0.49, pablodiegoo v30 0.40(모든 모듈에 한 줄씩 덧붙임).
- **결정: ① = '%%writefile 모듈 중 v24 기준(den42pin) 또는 V27과 바이트 같은 비율 ≥ 0.50'**(분모 = 후보 모듈 수, 두 기준 중 큰 쪽). 까닭: 계보 울타리는 남기되(모듈을 절반 넘게 갈아엎은 판은 S1이 손으로 봄) 숫자 35개 고정을 0.744 계열 크기(35 ~ 43개)에 맞게 비율로. '원본 실측 ≥ 문턱 + 고정 일치'는 이미 걸린 판 조건 + ⑥이므로 ①로 따로 두지 않음.
- 이 고침은 제출을 넓히는 쪽 → **자동 제출 UTC 하루 1칸 · 문턱 = 우리 최고 + 0.001(지금 0.745) 그대로**. 문턱은 바꾸지 않음.

## 4. 숫자 확인 (실행 때 로그로)
- 우리 최고 = COMPLETE LB에서 읽음 → 0.744(59953643)여야 함, 문턱 0.745. 다르면 결정 요청.
- 오늘(UTC 12-16) 우리 제출 수: our_best의 n_today(예상 2, v23-H4 둘).

## 5. dry-run 판정 (결과 전 숫자)
- dry-run 한 번(`tick --dry-run`, push · 제출 0, state 안 씀): watch.log에 감시 목록 수 · 걸린 판(≥ 0.745) 수 · 관문 ①~⑥ 결과.
- **실패 기준**(하나라도면 다시 켜지 않고 결정 요청): (i) 우리 최고 ≠ 0.744 또는 문턱 ≠ 0.745, (ii) 감시 목록 0 또는 실측 조회 전부 실패, (iii) 자가 시험에서 ⑥이 dennis6886 v42 (런 383139218)에 대해 PASS가 아님 또는 만든 kernel-metadata가 `analysis_v23/H4_pinned/kernel_den42pin/kernel-metadata.json`과 id · title · code_file 빼고 다름, (iv) 자가 시험에서 ⑥이 옛 고정 뗀 사본 꼴(docker_image 고정 없음 / dataset 판 없음)을 FAIL로 못 잡음, (v) 코드 예외.
- 걸린 판이 0이어도 실패 아님(그대로 켜 둠, 다음 회차 1h마다).
- 자가 시험(`selftest`): den42 pull 폴더로 ⑥ · ① · 빌드를 돌려 위 (iii)(iv) 확인, 네트워크는 웹 viewmodel · 데이터셋 판 목록 조회만.

## 6. 예산 · 승인
- 서버 CPU 1h 안. 제출 0(이 세션 직접). 다시 켠 autopilot의 자동 제출은 관문 ①~⑥ ALL PASS · UTC 하루 1칸 · 문턱 0.745. 받기 ≤ 2GB(pull 판당 ≤ 100MB 그대로).
- 외부 가중치: 없음(코드 고침만). autopilot이 사본할 공개 판의 출처는 그 판 meta.json · license.txt에 기록(12-09 해제 규칙).
