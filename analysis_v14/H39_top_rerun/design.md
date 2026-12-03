# 실험 14-H39 설계: 상위권과의 거리 진단 — 공개 고득점 노트북을 그대로 다시 돌려 같은 LB에서 재고, 우리 파이프라인과 요소별로 비교

작성: S2 "실험 설계 v14-H39" (dispatch ctx_a65844882d7c), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체(docs/05 12번 '아직 설명 못 함'). 자원: Kaggle GPU ≤ 9h 1회 + 제출 1회(S1이 H39 스펙으로 미리 승인), 나머지 CPU·조사.
**실행 전에 쓴 문서입니다. 3장(고르는 규칙), 4장(허용 변경), 7장(판정)의 숫자와 규칙은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 목적

- 리포트(`name_that_llm_high_scorers_report.md` 30행)는 우리와 비슷한 구성(Open Pool + 2-Stage LoRA + TF-IDF + 중심화)의 점수대를 0.660~0.684로 적습니다. 우리 최고는 Public LB 0.610(v11)입니다.
- v11·v12·v14에서 리포트 요소 대부분과 새 아키텍처·데이터 30여 개를 시험했지만 거리는 설명하지 못했습니다. v14에서는 SK·G2 경로 이득이 LB로 옮겨지지 않는 일도 반복됐습니다(v13-H1 SK +0.0033 → LB 0.605, H29 G2 경로 +0.0038 → LB 0.606).
- 진단 가설: **공개 노트북 하나를 손대지 않고 우리 계정으로 다시 돌려 같은 LB에서 재면**, 거리가
  - (a) 실제로 있는지(공개 점수가 우리 계정·지금 환경에서도 나오는지),
  - (b) 있다면 어느 요소(데이터·백본·사전학습 가중치·후처리·버그)에서 오는지
  가를 수 있습니다. 결과는 H40("우리에게 없는 요소 하나를 v11에 이식")의 후보를 고르는 근거가 됩니다.
- 진단 가설이라 채택/기각 대신 **"거리가 실재하는가"와 "후보 요소 목록"**으로 마감합니다(7장).

## 2. 기준 (v11)

| 항목 | 값 | 출처 |
|---|---|---|
| Public LB | 0.610 (ref 59129199) | 커널 `blkbeansoymilk/name-that-llm-v11` v1 |
| 게이트 뒤 OOF BA | 0.6427(커널) / 0.6420(로컬 h4_eval) | `analysis_v11/H4_deb_stage1_ep2/h4_eval.py` |
| 게이트 + Sinkhorn(SK) OOF BA | 0.6446 | v14-H37 R4 |
| 구성 | v10 n-gram(v8) + LoRA v9(Qwen3-4B) + DeBERTa H4 + 블렌드 0.6/0.2/0.2 + 회사 게이트 + test G2 γ(n_c) | `name_that_llm_v11.ipynb` |
| 공개 LB 잡음 | 같은 구성 변형 0.605~0.610, 표본 잡음 ±0.005 이상(추정) | v13-H1·v14-H29 |

## 3. P0-0 조사 (비용 0, CPU·Kaggle API만)

### 3.1 S2가 미리 본 것 (2026-12-03 16:43, 참고만, 고르기는 S3가 3.3 규칙으로)
- `kaggle kernels list --competition name-that-llm --sort-by scoreDescending` 상위 30개 중 제목에 **0.730**을 단 노트북이 여럿입니다(`lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote`, `ozertuu/0-730-residual-sibling-gating-pb115-hybrid`, `areebbb/0-730-the-model-lineup`, `kozykappa/0-730-glm-queue-ramp-curly-free-glm-queue` 등). 리포트의 0.684보다 높습니다.
- 메타데이터를 받아 본 5개(lightningv08, ozertuu 0.689, areebbb, flexonafft Kiro, dhananjayk2609)는 **같은 입력 묶음**을 씁니다: 데이터셋 약 27개(사전학습된 LoRA 어댑터 `dhruvtibarewal/nlm-l24-adapters(-v5)`, `nuridudak/ntl-q14-lora(-v4)`, `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head`, 미리 학습한 SVC `nuridudak/ntl-svc-prefit-pool-v4n`, 추가 생성 데이터 여러 개, `jinghengwu/ntl-glm53-iq3xxs-segs-a/b`·`ntl-flash-iq3xxs-segs` 등), 커널 출력 10개(`lucasboesen/name-that-llm-train-*` 등), 모델 9개(Qwen3 4B/8B/14B base·instruct, Qwen2.5 7B/14B, Qwen3-Embedding 8B, Llama-3.1-8B). 한 스택을 포크한 계열로 보입니다(추정).
- 그래서 상위 노트북은 대부분 **남이 미리 학습한 가중치로 추론만** 하는 구조일 가능성이 큽니다(추정). 이 경우 "거리"의 상당 부분은 우리 파이프라인 요소가 아니라 **공개된 학습 산출물(어댑터·생성 데이터)의 양**일 수 있습니다. P1에서 이것을 가릅니다.
- `jinghengwu/ntl-glm53-iq3xxs-segs`는 이름만 보면 GLM-5.3 양자화(IQ3_XXS) 관련입니다. v14-H28은 "공개 타깃 모델은 제출 커널에 못 올림"으로 기각했습니다. 이 데이터셋이 **가중치 조각인지, 그 모델로 만든 생성 텍스트인지** 확인합니다(P1 G항, 추정 상태).

### 3.2 S3가 할 일
1. `kaggle kernels list --competition name-that-llm --sort-by scoreDescending --page-size 100`(필요하면 `--page 2`), 그리고 `--search "Who am I"`, `--search "0.684"`, `--search nlm-v27`, `--user`(리포트 이름: Pengyi Peng, Roman Tamrazov, Dhruv Tibarewal)로 찾습니다. 목록을 `out/v14/H39/p00_list.txt`에 그대로 저장합니다.
2. 상위 **20개**와 리포트 이름 노트북에 대해 `kaggle kernels pull <ref> -p out/v14/H39/pull/<ref_>/ -m`(노트북과 메타데이터만, 각 ~0.3MB)으로 받아 다음을 기록합니다.
   - 공개 점수: 제목·설명·노트북 첫 셀에 적힌 값(이하 "주장 점수"). Kaggle API로 공개 점수를 직접 못 읽으면 "주장"이라고 적습니다.
   - 버전 수와 마지막 실행 시각(`kaggle kernels status`, 목록의 lastRunTime).
   - 라이선스: 노트북 라이선스(Kaggle 기본 Apache 2.0, 노트북에 다른 표기가 있으면 그것), 입력 데이터셋마다 `kaggle datasets metadata <ref>`의 licenses, 모델은 모델 카드 라이선스. 확인 못 한 것은 "미확인".
   - 입력 공개 여부: 데이터셋·커널 출력·모델 각각이 지금 공개로 열리는지(`kaggle datasets files <ref>` / `kaggle kernels status <ref>`가 권한 오류 없이 되는지). 크기 합(데이터셋 files의 크기 합, 가능하면).
   - 실행 시간: 노트북 출력 로그나 셀 출력에 남은 시간, 없으면 "미확인". 가속기(T4×2, P100), 인터넷 여부.
   - 구성 요약(한 줄): 백본·분기, 학습 여부(학습함 / 추론만), 후처리(중심화, Sinkhorn, 게이트, 잔차 등).
   - 출력 파일 이름(`submission.csv` / `.parquet`)과 /kaggle/working에 큰 파일을 쓰는지(코드 검색: `to_parquet`, `np.save`, `torch.save`, `save_pretrained`, `/kaggle/working`).
   - 노트북이 포크인지(첫 셀의 "forked from", 메타데이터) — 같은 계열은 묶어 표시.
3. 공개 **분해 실험(ablation) 노트북**을 읽어 요소별 LB 차이를 옮겨 적습니다(비용 0). 최소: `goodpjw2008/name-that-llm-paired-lb-ablations-lb-0-730`, `alexchilton/name-that-llm-0-730-what-moved-the-board`, `flexonafft/ntl-when-the-ensemble-disagrees`, `mzishran/name-that-llm-when-token-scores-change-the-call`. 숫자는 노트북에 적힌 그대로, 출처 ref와 함께 적습니다.
4. 표 `out/v14/H39/p00_table.md`와 요약을 `analysis_v14/H39_top_rerun/p00.md`(커밋)에 씁니다. 노트북 원문은 커밋하지 않습니다(`out/`에만 둠).

### 3.3 다시 돌릴 노트북 고르기 (실험 전 고정)
자격(모두 만족해야 함):
- E1 입력(데이터셋, 커널 출력, 모델)이 **모두** 지금 공개로 열린다. 비공개·삭제·빈 문자열 슬러그가 하나라도 있으면 탈락(빈 문자열만 있는 항목은 메타데이터에서 빼도 입력이 같으면 자격 유지, 이때 그 사실을 적음).
- E2 라이선스가 비상업 연구용 복사 실행을 허용한다(Apache 2.0, MIT, CC BY(-SA), CC0, 대회 데이터, 모델 라이선스가 사용 허용). "미확인"이 있으면 그 입력만으로 탈락시키지 않고 결과에 "미확인"으로 적습니다. 명시적으로 금지하는 라이선스면 탈락.
- E3 대회 제출 조건(인터넷 끔, 가속기 T4/P100)으로 돌고, 원 노트북이 제출에 쓰인 흔적(주장 점수)이 있다. → 9시간 안에 돈다고 봅니다. 노트북 안에 9시간을 넘긴다는 기록이 있으면 탈락.
- E4 공개 노트북이 우리 데이터 우회(대회 test 정답 사용, 누수 파일)를 쓰지 않는다. 코드에서 test 라벨을 읽는 흔적이 있으면 탈락하고 그 사실을 적습니다.

순위: 주장 점수 내림차순 → 같은 점수면 **투표 수(totalVotes) 많은 것** → 그래도 같으면 마지막 실행이 최근인 것. 1위를 **R1 후보**, 2위를 **R2 후보(대체)**로 정합니다.

참조 노트북(돌리지 않음): 리포트 'Tier 2'에 해당하는 노트북(Tamrazov 'Who am I?', Pengyi Peng 0.684)을 찾으면 같은 표에 넣고, P1 요소 표에서 "우리와 가까운 구성"의 비교 대상으로 씁니다. 이것을 따로 돌리는 것은 이 가설 밖입니다(필요하면 S1에 별도 가설로 제안).

## 4. P0 재실행 (Kaggle GPU ≤ 9h, 1회)

### 4.1 허용 변경 (이 밖은 손대지 않음)
1. `kernel-metadata.json`: `id`를 `blkbeansoymilk/ntl-v14-h39-rerun`, `title`을 `ntl-v14-h39-rerun`, `code_file` 이름, **`"is_private": true`**. `dataset_sources`·`kernel_sources`·`model_sources`·`competition_sources`·`enable_gpu`·`enable_internet`·`machine_shape`·`docker_image`(있으면)는 원본 그대로. 빈 문자열 항목만 뺄 수 있습니다(뺐으면 적음).
2. 노트북 **맨 끝에 셀 하나 추가**(앞 셀은 바이트 단위로 같음):
   - /kaggle/working 파일 목록과 크기 출력,
   - 제출 파일(`submission.*`)과 2GB 이하 총량 안의 작은 산출물(OOF·로그·csv·npz, 파일마다 200MB 이하)은 남기고, **그 밖의 200MB 넘는 파일은 지움**(우리 서버 디스크 보호, 예측에는 영향 없음),
   - `print("== H39 RERUN DONE ==")`.
   - 제출 파일이 없으면 `print("== H39 FAIL: no submission ==")`.
3. 앞 셀 동일성은 `analysis_v14/H39_top_rerun/check_copy.py`로 확인합니다: 받은 원본 ipynb와 우리 ipynb의 코드 셀 소스가 마지막 추가 셀 말고 모두 같음(바뀐 셀 0), 메타데이터 차이 목록 출력.
- 커널 출력(kernel_sources)은 메타데이터에 버전이 없어 **지금 최신 버전**이 붙습니다. 원본이 쓴 버전과 다를 수 있으므로 각 출처의 현재 버전 번호를 기록합니다(재현 차이 원인 후보).
- 원 노트북의 버전: `pull`은 최신 버전을 받습니다. 주장 점수가 어느 버전 것인지 적힌 경우 그 버전과 받은 버전이 같은지 적습니다.

### 4.2 실행
- expq `kaggle_kernel` 하나: `kernel_dir` `out/v14/H39/kernel`(남의 노트북이라 git 제외 폴더에 둠), `download_dir` `out/v14/H39/rerun_out`(없거나 빈 폴더), `outputs` = 제출 파일 경로, `done_marker` `== H39 RERUN DONE ==`, `fail_marker` `== H39 FAIL`, `timeout_h` 9.
- push 때 실행은 공개 test(3행)로 돕니다. 숨은 test 채점 실행은 제출 때 Kaggle이 따로 돌립니다. 둘 다 이 가설의 GPU 승인(≤ 9h 한 번 + 제출 1회) 안입니다.
- 받기 전 `df -h /home`으로 남은 공간을 확인합니다(5GB 넘게 받지 않음, 4.1의 정리 셀로 2GB 이하가 목표).
- **대체 규칙**: R1이 push 단계에서 실패하면(입력 없음, 환경 오류, OOM 등) 원인을 적고, **지금까지 쓴 GPU 시간 합이 3시간 미만일 때만** R2로 한 번 더 시도합니다. 그 밖(3시간 이상 쓰고 실패, R2도 실패)은 S2에 escalation합니다. 코드는 고치지 않습니다(4.1 밖 변경 금지).

### 4.3 제출 (S1이 H39 스펙으로 미리 승인한 1회)
- 조건(모두): 커널이 done이고 로그에 Traceback이 없음, 제출 파일의 행 수 = 공개 test 행 수(3), 열이 `id`, `model`이고 `model` 값이 18라벨 안, check_copy가 "바뀐 셀 0".
- expq `kaggle_submit`: `"s1_decision": true`, competition `name-that-llm`, 커널 `blkbeansoymilk/ntl-v14-h39-rerun`, push한 버전, 파일 = 제출 파일 이름, 메시지 `"v14-H39 diagnostic rerun of <원본 ref> (unmodified, private copy)"`. **1회만.**
- Public LB는 `kaggle competitions submissions name-that-llm`으로 확인합니다(기다릴 때는 백그라운드 명령). 채점 실패(Notebook Threw Exception, Timeout 등)면 그 상태를 그대로 적습니다. 다시 제출하지 않습니다.

## 5. P1 비교 (CPU, 비용 0)

### 5.1 같은 지표로 맞추기 (가능할 때만)
- 재실행 출력이나 노트북 로그에 **train 행별 예측(OOF)**이 있으면: id를 맞춰 우리 fold(`analysis_v4/oof_v4.npz` fold)로 BA를 냅니다. 우리 지표 함수는 `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`를 import해서 씁니다(게이트 뒤·SK, 프롬프트 30개 단위 paired bootstrap 1,000회, v11 대비 Δ).
- 그 예측이 out-of-fold인지(학습에 train 전체를 넣은 가중치로 train을 예측하면 in-sample) 코드로 확인합니다. **in-sample이면 비교하지 않고 "비교 불가(in-sample)"로 적습니다.** 노트북이 스스로 찍은 CV 값은 그 정의와 함께 옮겨 적기만 합니다.
- OOF가 없으면 5.1은 "해당 없음".

### 5.2 요소별 차이 표 (행은 고정)
`analysis_v14/H39_top_rerun/p1_elements.md`. 열: 요소 / v11 / R1(다시 돈 노트북) / 참조(Tier 2 노트북, 찾았으면) / 근거(코드 셀 번호·데이터셋 ref) / 공개 분해 LB Δ(3.2-3, 있으면) / 우리가 쓸 수 있나(입력 공개·라이선스·T4 9h·3060 12GB).

| 묶음 | 행 |
|---|---|
| A 데이터 | Stage 1 풀 출처·크기·정제 규칙, 추가 생성 데이터(데이터셋별 행 수·라벨), train을 학습에 쓰는 방식(fold / 전체) |
| B 백본·분기 | 분기 목록(백본, 크기, LoRA/동결/인코더), 층 절단(몇 층), 입력 최대 길이, 분기 수 |
| C 학습 | 노트북 안에서 학습하는지, 미리 학습한 가중치를 받는지(어느 데이터셋), 학습 길이(epoch·step) |
| D 블렌드·게이트 | 블렌드 방식(가중 고정 / 투표 / 스태킹), 회사·형제 게이트, 잔차 보정(V40A류) |
| E 후처리 | 프롬프트 중심화(묶음 추정 방식), Sinkhorn(ρ 등), 라벨 사전 보정, GLM 큐 램프 등 이름 붙은 규칙 |
| F test 추론 | fold 평균 여부, TTA, 길이 처리 |
| G 타깃 모델 직접 사용 | `ntl-glm53-iq3xxs-segs` 등이 무엇인지(가중치 조각 / 생성 텍스트 / 우도 점수), 커널에서 어떻게 쓰는지, v14-H28 판정과 어긋나는지 |
| H 버그·조건 차이 | v11 쪽에서 의심되는 차이(예: 토크나이저 자르기, 라벨 순서, 확률 보정)를 코드 비교로 찾은 것. 확인 안 된 것은 "(추정)" |

### 5.3 다음 가설 후보 목록 (H40 입력)
- v11에 **없는** 요소마다 한 줄: 요소, 근거 등급, 예상 이득, 비용, 바로 쓸 수 있는지.
  - 근거 등급: **A** = 공개 분해 노트북에 LB Δ가 있음, **B** = 상위 노트북 대부분에 있음(Δ 없음), **C** = 일부에만 있음.
  - 정렬: A 먼저(Δ 큰 순), 그다음 B, C. 같은 등급이면 비용 작은 순.
- 상위 3개를 H40 후보로 제안합니다. "공개 사전학습 가중치를 받아 추론만 하는 분기"는 따로 표시합니다(우리 파이프라인 개선이 아니라 공개 산출물 사용이라 S1이 정할 일).

## 6. 산출물

| 경로 | 내용 | 커밋 |
|---|---|---|
| `analysis_v14/H39_top_rerun/design.md` | 이 문서 | 예 |
| `analysis_v14/H39_top_rerun/spec_S3.md` | S3 스펙 | 예 |
| `analysis_v14/H39_top_rerun/p00.md` | P0-0 표 요약·고른 노트북·이유 | 예 |
| `analysis_v14/H39_top_rerun/check_copy.py`, `make_copy.py` | 복사본 만들기·동일성 점검 | 예 |
| `analysis_v14/H39_top_rerun/kernel-metadata.json` | 우리 메타데이터 사본(기록용) | 예 |
| `out/v14/H39/kernel/` (ipynb + kernel-metadata.json) | 남의 노트북 복사본, expq `kernel_dir` | **아니오** — 남의 코드를 우리 저장소에 올리지 않음 |
| `analysis_v14/H39_top_rerun/p1_elements.md`, `result.md` | P1 표, 결과 | 예 |
| `out/v14/H39/` | 목록, pull 원문, 재실행 출력, 로그 | 아니오 |

## 7. 판정 (실험 전 고정)

진단 가설이라 채택/기각이 없습니다. 아래 두 줄로 마감합니다.

### 7.1 거리 실재 여부 (재실행 Public LB = L)
| 경우 | 조건 | 결론 문구 |
|---|---|---|
| D-실재 | L ≥ 0.640 | "거리 실재" (v11 0.610과의 차 L − 0.610을 적음) |
| D-일부 | 0.610 < L < 0.640 | "거리 일부 실재(작음)" |
| D-없음 | L ≤ 0.610 | "거리 없음 — 공개·리포트 점수는 다른 조건(버전·입력 버전·환경)" |
| D-불가 | 커널·채점 실패(대체 포함) | "판정 불가" + 원인 |

### 7.2 공개 점수 재현 여부 (주장 점수 = C)
- |L − C| ≤ 0.005 → "재현됨". 0.005 초과 → "재현 안 됨"과 원인 후보(4.1 커널 출력 버전 차이, 환경 차이 등, 추정 표시).

### 7.3 후보 요소 목록
- 5.3의 표와 상위 3개 H40 후보.

### 7.4 S1에게 넘길 것 (판정에 쓰지 않음)
- L > 0.610이면: "R1 출력과 v11을 섞는 판"은 **별도 가설**로 제안만 합니다(S1이 정함).
- L > 0.610이면 이 제출이 우리 최고 Public LB가 됩니다. **최종 제출 두 개 고르기(Private LB용)는 이 가설 밖**이며 S1·사용자가 정할 일이라고 적습니다. 남의 노트북을 그대로 돌린 것이므로 최종 선택에 넣을지는 대회 규칙(공개 노트북 사용 허용 여부)과 함께 판단할 일입니다.
- v14 LB 후보 규칙(G2 test 경로 Δ̄ > 0, P7 ≥ −0.003)은 이 제출에 적용하지 않습니다. 진단 목적의 S1 사전 승인 제출입니다.

### 7.5 v15 개정에 따른 해석 띠 (2026-12-04 추가, 제출 59301878 채점 결과가 나오기 전에 커밋)
- v15 개정(spec_v15.md "제출")은 LB 차이를 예상 SD와 함께 읽으라고 합니다. 이 제출은 개정 전에 나갔으므로, **채점 결과가 나오기 전인 지금** 띠를 적습니다. 7.1·7.2의 판정 기준은 그대로이며 바꾸지 않습니다.
- 기준: v15 Public LB 0.615(1회 값). v11 계열 네 제출 평균은 0.608입니다.
- 숨은 test에서 v11과 재실행 예측의 고침·망침은 알 수 없습니다(재실행 OOF 없음, 5.1 해당 없음). 그래서 f를 범위로 둡니다(추정). L이 0.64~0.73이면 고침 − 망침만 0.03~0.12이므로 f는 0.15~0.35로 봅니다.
- `tools/workflow/mde.py --f <f> --run-sd 0.002` (Public 약 1,600행 추정, 같은 코드 흔들림 0.002는 공개 노트북 값):

| f (추정) | LB 차이 SD | +2 SD |
|---|---|---|
| 0.15 | 0.0099 | +0.020 |
| 0.25 | 0.0127 | +0.025 |
| 0.35 | 0.0149 | +0.030 |

- 띠: **L − 0.615 ≥ +0.030**(가장 넓은 f에서도 +2 SD 이상, 즉 L ≥ 0.645)이면 "v15와 차이 있음"으로 적습니다. 0.615 + 0.020 ≤ L < 0.645이면 "f에 따라 2 SD 경계"로, 그 안쪽은 "v15와 차이 없음(잡음 안)"으로 적습니다.
- 이 띠는 보고에 "몇 SD"를 함께 적는 데만 씁니다. 7.1의 D-실재 문턱(0.640)은 미리 정한 대로 둡니다.

## 8. 비용·라이선스·디스크

- GPU: Kaggle ≤ 9h 1회(대체 포함 합 ≤ 9h) + 숨은 test 채점 실행 1회. 제출 1회(하루 한도 5회 안, expq가 확인).
- 라이선스: 노트북·데이터셋·모델 라이선스를 p00.md 표에 적고 result.md에 출처(원본 ref, 작성자, 버전, 라이선스)를 적습니다. 커널은 비공개로만 둡니다. 우리 이름으로 공개하지 않습니다. 남의 노트북 원문은 저장소에 커밋하지 않습니다.
- 디스크: 서버 여유 약 25GB. 노트북·메타데이터만 받습니다(합 수십 MB). 입력 데이터셋은 받지 않습니다(Kaggle 안에서만). 커널 출력은 정리 셀로 2GB 이하, 받기 전 `df` 확인. 판정 뒤 삭제 후보와 크기를 result.md에 적습니다(직접 지우지 않음, 자기가 만든 `out/v14/H39/`의 임시 파일은 예외).

## 9. 위험

- 상위 노트북이 남의 커널 출력(kernel_sources)을 최신 버전으로 받으므로, 그 출처가 바뀌었으면 점수가 다를 수 있습니다(7.2에서 원인으로 적음).
- 입력이 많아(데이터셋 27개 등) Kaggle 입력 디스크·RAM 한도에서 실패할 수 있습니다. 대체 규칙(4.2)으로 한 번만 다시 합니다.
- Kaggle GPU 주간 한도: H32가 같은 주에 Kaggle GPU를 씁니다. expq가 GPU 커널을 한 번에 하나씩 돌립니다. 한도가 모자라면 S2에 escalation합니다.
- 진단 결과가 "공개 사전학습 산출물의 양"으로 나오면, 그 요소는 우리 파이프라인을 고쳐서 얻을 수 있는 것이 아닐 수 있습니다. 이 경우 H40 후보에 "공개 산출물 사용" 표시를 붙여 S1이 정하게 합니다.
