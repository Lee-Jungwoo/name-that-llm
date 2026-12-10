# v20-H3 결과: native P0 뒤 깔기 + R51 후보 넓히기 (CPU만, GPU 0, push·제출 없음)

작성: T1 "실험 v20-H3" (task_5ac1aeb81ff7, dispatch ctx_483215e64a0d), 2026-12-10 15:5x ~ 16:3x KST. design **da4d8fc** → 할 일 1 **7fc3f65** → 이 파일.
비교 기준 줄: v20 = Av20c(`ntl-v19-h3-av20c` v1, LB 0.729).

## 판정 제안
- **할 일 1: 통과.** design 2장의 세 조건이 다 됐습니다.
  1. 데이터셋을 올렸습니다.
  2. 커널과 요청서를 빌드했습니다.
  3. check_swap에 공개 폴더를 넣으면 PASS, 망친 사본은 4/4 FAIL입니다.
- **할 일 2: 새 통과 칸 0.** → **A 안 다시 학습 길은 native 하나입니다.**
  - native 말고는 공식 fold와 맞는 공개 OOF가 있는 칸이 없습니다(design 조건 ii).
  - 그래서 이 카드는 탐침을 빌드하지 않았고, 12-11 0.86h에 낼 H3 후보도 없습니다.

## 할 일 1 — native 뒤 깔기

### 1.1 데이터셋 `blkbeansoymilk/ntl-v20h2-data` (`logs/upload_v20h2_data.log`)
- 새로 만들었습니다(전에는 없었음, status 403). **판 v1**, datasetId 14227976, `isPrivate true`, CC-BY-SA-4.0(Open Pool 원 라이선스).
  - 12-10 15:56:33에 ready가 됐습니다.
  - 파일은 `rows_nq8_p0.parquet` 2,765,427바이트, sha256 `248589da…f6a0`입니다.
- 올리기 전 점검(로그 그대로): `rows 5004 … labels 18 per label 278 278 | train key overlap 0 exact text overlap 0 ystsuji rows 0`.
- 행은 모두 Open Pool 판 20의 공개 글입니다. **train.csv 글은 들어 있지 않습니다**(키 겹침 0, 글 완전 일치 0).
- 올린 방식은 앞선 ntl- 데이터셋과 같습니다(`datasets create -p … -t`, `-u` 없음 = 비공개).
- H2 `kernel_nq8f0`이 이 데이터셋을 입력으로 씁니다. 이제 P0를 낼 수 있습니다.

### 1.2 fold 1 ~ 4 커널·요청서 (빌드만, `make_nq8_folds.py`, `logs/make_nq8_folds.log`)
- 회귀 점검: 같은 빌더로 f0을 다시 만들면 H2 `kernel_nq8f0` 노트북과 **바이트가 같습니다**(`regression: f0 rebuild == H2 kernel_nq8f0 (bytes)`).
- 노트북 셀 1은 A 셀 14와 바이트가 같습니다(assert). f1 노트북은 f0과 실행 셀 한 줄 `FOLD`만 다릅니다.

| 판 | 커널(slug) | 입력 | 상한 | 요청서 | GPU 시간(추정, H2 셈) |
|---|---|---|---|---|---|
| 한 fold 한 커널 | `ntl-v20-h2-nq8f1` · `f2` · `f3` · `f4` (`kernel_nq8f{k}/`) | 4(대회 + assets + `ntl-v20h2-data` + 모델) | stop 3.0h, hard 3.3h | `req/nq8f{k}.json`(timeout 3.8h) | fold마다 1.7 ~ 2.5h → 4 fold **6.8 ~ 10.0h**, 세션 4개 |
| 두 fold 한 커널 | `ntl-v20-h2-nq8f12` · `nq8f34` | 4 | fold마다 stop 3.0h·hard 3.3h, 합 hard 6.6h. 남은 시간이 1h보다 적으면 다음 fold를 시작하지 않고 `== H2 FAIL` | `req/nq8f12.json`·`nq8f34.json`(timeout 7.1h, done `== PAIR DONE [1, 2] ==`) | 세션마다 3.4 ~ 5.0h → **6.8 ~ 10.0h**, 세션 2개 |
| (P0) | H2 `kernel_nq8f0` | 4 | stop 3.0h, hard 3.3h | `req/nq8f0.json`(이번에 만듦) | 1.7 ~ 2.5h |

- 두 판의 차이:
  - GPU 시간은 같습니다. fold마다 자식 프로세스가 몸통을 다시 읽어 약 49초가 그대로 듭니다.
  - 두 fold 판은 세션·QUEUED 처리(R45)가 둘 줄어듭니다.
  - 대신 첫 fold 결과를 3.4 ~ 5.0h 뒤에야 받습니다. 한 세션이 깨지면 두 fold를 함께 잃을 수 있습니다.
  - **기본 권고: 두 fold 판.** 쿼터가 빠듯한 주라면 한 fold 판으로 fold마다 멈출 수 있습니다.
- 요청서의 `requester_dispatch`는 `REPLACE_WITH_SUBMITTER_DISPATCH`입니다. 내는 세션이 바꾸지 않으면 expq가 거절하도록 일부러 넣었습니다.
- 다음 주 장부는 H2 `next_gpu_card.md` 3장 그대로입니다.
  - K2 P0 PASS(남는 약 6h)면 P0만 하고, fold 1 ~ 4는 그다음 주에 합니다.
  - K2 FAIL(약 22h)면 P0 + fold 1 ~ 4로 8.5 ~ 12.5h입니다. 22h 기준 39 ~ 57%라 위 끝은 50%를 넘습니다.
  - 그때는 R50에 따라 fold 3·4(`nq8f34`)를 다음 주로 넘기고, B안은 K2 B안 (나) A′-full입니다(H2 그대로).

### 1.3 AN8 커널 `ntl-v20-h3-an8` (`make_an8.py` → `kernel_AN8/`, `logs/an8_diff.txt`)
- Av20c 사본에서 바뀐 것은 셀 8 경로 문자열 하나와 입력 하나뿐입니다. 셀 수 38은 같고, 바뀐 셀은 `[8]`입니다.
- **바이트 diff**(로그 그대로):
  ```
  bytes: ipynb 320087 -> 320068 (-19); one replacement at byte offset 27368: b"t('/kaggle/input/**/ntl-native-q8-multidepth-fivefold-0679/manifest.json" -> b"t('/kaggle/input/**/ntl-native-q8-v20h2/manifest.json"; other 27368 + 292681 bytes identical: True
  ```
  kernel-metadata: `id`·`title`·`code_file` → `ntl-v20-h3-an8`, `dataset_sources` 끝에 `"blkbeansoymilk/ntl-native-q8-v20h2"` 한 줄.
- 입력 **47 ≤ 50**(데이터셋 28 + 커널 10 + 모델 9), docker_image 없음, `is_private true`.
- base ipynb sha256은 `9f4574d0…58bb`, AN8은 `ea780570…18e8`입니다.
- lightningv08 assets는 GSQ·prefit 때문에 그대로 둡니다. 우리 폴더 이름이 달라서 `NATIVE` glob은 우리 것만 잡습니다.
- `group_embed_assets`도 `NATIVE`를 읽습니다(base 작은 파일). 그래서 우리 폴더에 공개 base 파일을 바이트 그대로 둡니다.
- 커밋 실행 요청서는 `req/commit_AN8.json`입니다(done `== H6 KERNEL DONE ==`).
- **주의(셀 23 `infer.py`)**: native 단계 예외는 `NATIVE SKIPPED`로 삼켜지고, native 없이 제출이 만들어집니다.
  - 그래서 바꿔 끼운 판은 check_swap PASS가 먼저입니다.
  - 채점 로그에 `native q8 at share 0.4`가 있고 `NATIVE SKIPPED`가 없는지 봐야 합니다.

### 1.4 check_swap (`check_swap.py`)
- 대조 항목:
  - 필수 파일 17개
  - manifest `classes` 18개 순서
  - base 작은 파일 6개 sha256
  - fold 가중치 머리: 키 524개 = 공개 머리 = `base/config.json`으로 따로 셈한 `NativeQ8.expected` 꼴, 모두 F32·shape, 값 유한
  - calibration 키 구조와 A의 assert(`plain_scale`·`centered_scale` > 0, 0 ≤ `selected_centered_weight` ≤ 0.5, `centered_head_trained`, `not outer_labels_used`)
  - 공개와 바이트가 같은지(= 안 바뀜 경고)
- 공개 폴더를 받아 무결성을 봤습니다(`logs/pub_integrity.log`). `manifest file_hashes 40/40 match`입니다.
  - Kaggle CLI가 `base/vocab.json`만 내려주지 않았습니다(출력 "1994", 파일 없음).
  - 그래서 저장소 안 사본 `out/v18/H4/smoke/tiny/vocab.json`을 썼습니다. sha256 `ca10d7e9…0910`이 공개 `download_complete.json` 값과 같습니다.
- **공개 폴더 → PASS** (`logs/check_swap_public.log`): `files: ref 42, cand 42, required 17 missing 0 … fold0: keys 524 (ref 524, expected 524) keyset same, shape/dtype diffs 0, vs expected 0, non-finite 0 … == CHECK_SWAP PASS (0 fails, 0 warns) ==`.
- **망친 사본 → FAIL 4/4** (`logs/check_swap_selftest.log`): 키 하나 빠짐(`plain.bias`), lora_B shape 바뀜, calibration `plain_scale` 빠짐, manifest classes 순서 바뀜. `== SELFTEST OK (4/4 broken copies caught) ==`.
- **공개 가중치를 지운 뒤에도 PASS** (`logs/check_swap_noref_weights.log`): shape는 config에서 셈한 꼴, 바이트 같음은 공개 manifest `file_hashes`로 봅니다.
- 조립·올리기: `build_an8_ds.py`를 씁니다.
  - fold 0 ~ 4 커널 출력을 모아 `ntl-native-q8-v20h2/`를 조립합니다(공개 작은 파일은 하드 링크). 그다음 check_swap을 돌립니다.
  - `--upload`는 PASS이고 **5 fold 모두 공개와 바이트가 다를 때만** 비공개로 올립니다(`--dir-mode zip`).
  - Kaggle이 zip을 폴더로 푸는지는 추정입니다. 올린 뒤 파일 목록에 `fold{k}/trainables.safetensors`가 없으면 FAIL로 멈춥니다.
  - `--simulate`(공개 가중치로 조립 경로만 시험)는 PASS였습니다(`logs/build_an8_ds_simulate.log`).

### 1.5 LB 띠 (AN8, 미리 적음 — design 2장)
- 기준 Av20c 0.729입니다. AN8 − 0.729 ≥ **+0.005**면 채택 후보, ≤ **−0.004**면 닫음, 그 사이는 기록만 합니다(흔들림 ±0.002).
- R47: 5 fold 정직 OOF 이득이 있으면 AN8은 Public Δ가 띠 안이어도 최종 2개 중 하나 후보입니다.

### 1.6 정직 비교 위험 점검 (`extra_fold_near.py`, `logs/extra_fold_near.log`)
- 걱정: P0 추가 5,004행은 **모든** train 프롬프트에 가까운 순(closest-first)으로 골랐습니다. 그래서 fold k 검증 주제와 가까운 행이 fold k 학습에 들어갈 수 있습니다.
- 잰 값: 추가 행마다 train 글 TF-IDF 최근접을 찾았습니다.
  - cos 중앙 0.207, 90% 0.257, **최대 0.323**입니다.
  - 최근접이 fold k 검증 행인 비율: fold 0은 1,076행(21.5%)이고 그중 cos ≥ 0.3은 **0**, cos ≥ 0.5도 0입니다.
  - fold 1 ~ 4는 19.0% / 13.9% / 17.4% / 28.1%이고, cos ≥ 0.3은 3 / 6 / 2 / 0입니다.
- 판단(추정): 주제 겹침이 약합니다(nishantdahal 거름 문턱 0.3 아래). P0 Δ가 부풀 위험은 작습니다. 행을 바꾸지 않습니다.
- fold 4는 근접 행 비율이 28.1%로 가장 높습니다. 5 fold 결과에서 fold 4 Δ만 크면 이것부터 의심합니다.

## 할 일 2 — R51 후보 넓히기 (`survey.md`)

| 칸 | 몫 | 판정 | 핵심 이유 |
|---|---|---|---|
| native Q8 | 0.40 | **통과**(H2) | 공개 OOF, fold = 공식, warm-start 8.7 ~ 12.3h |
| q14v5 | 3.0/10.5 | 닫음(H2) | OOF 없음·fold 모름, 11.8 ~ 99h |
| q8v5 | 2.0/10.5 | 닫음 | OOF 없음·fold 모름(warm-start 5.6 ~ 8.2h는 (iv) 안), 753177 |
| ll8v5 | 1.0/10.5 | 닫음 | 위와 같음(6.3 ~ 9.3h) |
| n14b_clean OQ4(0.72) | 2.5/10.5 중 | 닫음 | 전체 학습 하나, OOF 글만(0.6361), stage 1 풀 비공개, 11.7 ~ 72h |
| n14b_clean N14B(0.28) | 2.5/10.5 중 | 닫음 | 전체 학습 하나, OOF 없음, 21 ~ 31h |
| q25_14 | 1.0/10.5 | 닫음 | OOF 없음, 반대 근거가 바로 이 칸(753177: 교체 LB −0.004) |
| deb | 1.0/10.5 | 닫음 | OOF 없음(전체 학습 하나). (iii)·(iv)는 됨(2.3 ~ 3.6h), 기대 +0.001 안팎 |
| OQ1 | 0 | 닫음 | 몫 0(찾아 출력만 함) |
| GSQ-27B | 0.0325 | 닫음 | `official_OOF_available false`, 59 ~ 115h |
| prefit 코어 | 0 | 닫음 | svc·tfidf·distort 가중 0 |
| PB-115 머리 | (V1 큐) | 닫음 | 커널 안에서 실행마다 다시 맞춤, 바꿀 가중치 없음 |

- 통과 0 → **"A 안 다시 학습 길은 native 하나"**. K0식 탐침은 빌드하지 않았습니다(design 규칙).
- **12-11 사라지는 쿼터 0.86h 제안(R46)**: 이 카드가 낼 것은 없습니다.
  - native P0(1.7 ~ 2.5h)는 0.86h에 안 들고, 이어 학습할 체크포인트도 없습니다.
  - 규칙 밖 메모(빌드 안 함): S1이 정보 얻기에 쓰겠다면 **v5 어댑터 fold 확인 탐침**(q8v5_f0..f4 × train 2,699행 추론, 0.45 ~ 0.64h 추정)이 유일한 후보입니다.
  - 이 탐침은 q8v5·ll8v5·q14v5 조건 (ii)를 채울 수 있습니다. 하지만 기대값이 작아 권고는 "내지 않음"입니다(survey 3장).

## 판정 입력
판정 입력: 할 일 1 PASS(`ntl-v20h2-data` v1 ready 5,004행·train 겹침 0, fold 1~4 + 두 fold 커널·요청서 빌드·f0 회귀 바이트 같음, AN8 바뀐 셀 [8] 문자열 1곳 −19바이트 + 입력 1개 = 47, check_swap 공개 PASS·망친 사본 4/4 FAIL) / 할 일 2 새 통과 0(12칸 중 native만 통과, 나머지 공개 OOF·공식 fold 없음 또는 몫 0) → A 안 다시 학습 길은 native 하나, 0.86h에 낼 H3 탐침 없음.

삭제함: `out/v20/H3/pub/ntl-native-q8-multidepth-fivefold-0679/fold{0..4}/trainables.safetensors` 857 MB(check_swap 대조용으로 받은 공개 가중치, 판정 뒤 지움. 다시 받으려면 `out/v20/H3/dl_native.sh`). 하드 링크 임시 폴더 `out/v20/H3/{ref_small,sim_outputs,an8ds_sim,v20h2ds}`(0 MB 추가). 남김: `out/v20/H3/pub/`의 작은 공개 파일 37개(약 31 MB: manifest·base·calibration·split 등, `build_an8_ds.py`·check_swap 기준), `out/v20/H3/meta/`, `out/v20/H3/pull/`.
