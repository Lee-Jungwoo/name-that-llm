# v21-H41 결과: kirilltym V27 통째 사본 `Avkir` 준비 PASS + 저자가 그 뒤 낸 V31 사본 `Avkir31`도 준비 (12-13 07:4x)

design `ad70763`(결과 전). 서버 CPU 약 26분(`nice -n 10`; 공유 서버 load 10 ~ 15라 벽시계는 약 50분), 받기 약 9 MB(가중치 본문 0), GPU 0, 제출 0, Kaggle push 0.

## 판정 제안 (판정은 S1)

- **사본 준비: PASS(둘 다)**. `Avkir`(V27, 입력 35)와 `Avkir31`(V31, 입력 25) 모두 셀 바이트 그대로이고 메타만 우리 것입니다. FAST_COMMIT 흉내, 입력 · 판, R76, expq.validate까지 통과했습니다. 요청서는 썼지만 expq에 넣지 않았습니다.
- **공개 LB: 미확인.** 커널 `bestPublicScore`는 **0.706**입니다(07:31에 다시 봄). 판별 점수는 API로 볼 수 없습니다. V25 ~ V31 중 공개 LB가 붙은 판은 확인하지 못했습니다. Code 점수순 100위 안에도 없습니다. **R64(≥ 0.736 확인)는 못 채웁니다.**
- **새로 안 것: 저자가 V27을 이미 대체했습니다.** V28 "repeated authors"(상태 없음) → V29 "GLM and Kimi without the ATLAS vote"(COMPLETE) → V30(취소) → **V31 "GLM family calibration from V30"**(22:19 UTC = 07:19 KST, 07:33에도 커밋 런 상태 없음). 지금 최신 V31은 **Kimi와 ATLAS를 뺐습니다.** V31 = V26(INT4 GLM + DP) + **GLM 공통 offset 0.50**입니다.
- **장부 경고(결과 전 규칙대로 적음)**: 우리 S10 6.7h(추정)에서는 V27의 Kimi 문이 열리지 않습니다. 남는 시간이 1,073 s인데 3,000 s가 필요합니다. ATLAS는 833 ~ 1,373 s로 최소 780 s를 겨우 넘습니다. 그래서 이 노드에서 **Avkir ≈ V26 + DP + ATLAS(일부) − A의 GPT 문체 LM · 전체 글 머리**입니다. 저자가 V29 · V31에서 Kimi · ATLAS를 뺀 것도 같은 방향입니다(추정).
- 권고(S1 몫): 낸다면 R67 탐침 1칸은 **Avkir31**이 더 맞습니다. 저자 최신판이고, Kimi · ATLAS가 시간 안에 안 도는 칸이 없고, 입력도 25개라 가볍습니다. 둘 다 R64는 미충족이고, LB 문턱은 design 그대로입니다.

## 1. 저자 CPU 스크립트 재현 (문턱 ① ~ ④: **모두 정확히 같음**)

| 스크립트 | 저자 값 | 우리 값(`logs/`) | 결과 |
|---|---|---|---|
| `check_duels.py --keep-kimi` | 471쌍 · 47 바뀜 · 25 고침 · 10 망침, BA 0.66906 → 0.67461, ATLAS 단독 0.42709 | 471 · 47 · 25 · 10, **0.66906 → 0.67461**, 0.42709, 쌍 log loss 0.66074 → 0.64088, prompt bootstrap 95 % [+0.0011, +0.0100], fold별 [5, 0, 2, 4, 4] | 같음 |
| `check_glm.py` | IQ3 0.20955 · INT4 **0.18079**, AUC 0.90437 → 0.93861, 형제 0.99093 → 0.99284, Δ 95 % [−0.04234, −0.01531] | 같은 숫자 전부(fold별 손실까지) | 같음 |
| `check_kimi_plan.py` | close 177 중 104 → 177, GLM 참 300 중 298 → 297, 124,154 position | 104/177 → 177/177, 298 → 297, cap 124,154 | 같음 |
| `check_prompt_dp.py` | 예시 0.25 · 0.5625 · 0.1875 / 0.6667 · 0.1458 · 0.1875, 집합 988 · 12,616 · 106,762 · 262,144 | 같음(시간만 노드 차) | 같음 |
| (V31) `check_glm.py --family-only` | GLM 고름 332 → 301, family loss 0.12443 → 0.12097, BA 0.72167 → 0.72502, 31 바뀜(12 고침 · 3 망침), fold [0, 1, 4, 3, 1] | 같은 숫자 전부, offset 0.67412, 809쌍 | 같음 |

- 재현 방법: 저자 코드는 고치지 않았습니다. LightGBM `n_jobs=4`가 공유 서버에서 멈칫거려 `run_check_glm.py`가 fit 직전에 `n_jobs=1`만 넣습니다. 결과 숫자에는 영향이 없습니다. tokenizers · lightgbm은 scratch에 따로 깔았습니다. Qwen3-4B-Base `tokenizer.json`은 HF에서 받았고, sha256 `c0382117…`가 우리 8B 사본과 같습니다.
- 이것은 **train 재현**입니다. 저자도 "test 점수는 채점 런만 잰다"고 적었습니다. LB 근거로 쓰지 않습니다.

## 2. R76 · 입력 (문턱 ⑤: PASS, `logs/r76_kir.log` 35/35, `logs/dataset_versions.log`, `logs/input_licenses.log`)

| 묶음 | 확인한 것 | 결과 |
|---|---|---|
| Kimi INT3 8 instance | manifest sha256 8개 = 저자 `PART_HASHES`. 조각 94개 크기 = manifest bytes. config · tiktoken sha가 맞음. 열쇠 형 {BF16, F16, F32, I32} ⊆ `kimi_reader.DT`. 산출물 3개(kimi_prefix · kint3_fusion · kprobe_d9_69) sha = 저자 | PASS(v21-H35 머리 기록 재사용) |
| GLM INT4 6 instance | layer_000..077 + top 1개, `pb_train_int4_d9.parquet` · `glm_prefix_ids.txt` · tokenizer sha = 저자 `DIGESTS`, 머리 형 {BF16, F16, F32, U8} ⊆ `glm_reader.GDT` | PASS(v21-H36 머리 기록 재사용) |
| ATLAS 4B | config · oof sha = 저자. 어댑터 머리(스트림 앞부분만): 열쇠 361 = 36층 × 5 target × {A, B} + prefix, prefix [18, 8, 2560], F32, 파일 끝 = 518,202,304 B | PASS(본문 sha `a5af76fc…`는 받지 않아 못 봄) |
| 판 | 데이터셋 13개 중 12개는 v1뿐, lightningv08은 v34(V27 실행 전부터 최신), estopadilla v2 = V27 고정 run 369866875, 모델은 메타에 판이 있음(Kimi p7 v2) | 우리 슬러그만 push해도 같은 바이트 |

## 3. Av734p20과 대조 (R75) — design 3장 표 그대로 확인, 요약

- **같음**: S10 판독기 6개와 무게, prefit 표 3개(svc4 12 · tfidf 0.25 · distort 0.10), native 0.40, GSQ 3.25 %, group 0.70, sinkhorn, APEX(형제 잔차 · 활자 · Fable 되돌림 · 형제 odds 0.55). AST 비교에서 `adapter` · `gsq_*` · `native_q8` · `ntl660_readout` · `pipe` · `pngy_residual` · `qwen_groups` 모듈의 바뀐 줄은 0입니다.
- **Avkir에 새로 켜진 것**: S10 마감(native 7.0h · GSQ 시작 4.5h · 5,400 s), DP + MIX_FROM 10, V1 INT4 스트림(512캡, α 0.55, 184k), Kimi(0.10 probe + offset, 104k), ATLAS 결투(0.40, 차 < 1.75). V31은 Kimi · ATLAS 대신 GLM offset 0.50을 씁니다(V1 읽은 행만, `0.50 × w3`).
- **A에만 있고 Avkir에 없는 것**: CLM의 **GPT 문체 n-gram LM**(`gpt_writing_style.py`), **전체 글 머리**(`p_full`), **같은 prompt 결정**. CLM_W도 0.5 → 0.60으로 바뀝니다. design 규칙대로 "사본 + 그 단계" 판은 짓지 않았습니다.
- **Open Pool**: Avkir · Avkir31 모두 pool 입력과 pool 읽기가 0입니다. 그래서 판 20으로 고정할 칸이 없습니다(N3). A의 pool도 블렌드에 닿지 않았습니다(v21-H3).

## 4. 9h 장부 (`logs/ledger_h41.log`, (추정))

| S10(h) | V1 끝(h) | Kimi(남음 s, 문 3,000 / 4,000) | CLM | ATLAS(남음 s, 최소 780) |
|---|---|---|---|---|
| 5.75 | 7.22 | 4,493 → 전체 | 돎 | 2,405 |
| 6.0 | 7.47 | 3,593 → probe만 | 돎 | 2,345 |
| **6.7(우리 추정)** | **8.17** | **1,073 → 건너뜀** | 돎 | **833 ~ 1,373(CLM 0.40 ~ 0.25h)** |
| 7.0 | 8.47 | 건너뜀 | 건너뜀 | 1,193 |

- V1(INT4 1,450 s + 맞춤 145 s + Flash 512캡)은 Kimi 예약이 있으면 1.472h, 없으면 1.570h입니다. Kimi probe가 돌려면 S10 ≤ 6.16h, 전체가 돌려면 ≤ 5.89h여야 합니다. 저자 노드가 우리보다 0.5h 이상 빨라야 Kimi가 돕니다.
- V31: S10 6.7h이면 V1이 8.27h에 끝나고 CLM 창은 27분입니다(20분 필요). S10 7.0h이면 CLM 창이 9분이라 CLM을 건너뜁니다.

## 5. 사본 (`make_avkir.py` · `check_avkir.py`, `logs/check_avkir.log` == CHECK AVKIR PASS ==)

| | Avkir | Avkir31 |
|---|---|---|
| 원본 | V27 run 381952214, ipynb `3394f032…` | V31 run 381967601, ipynb `759537ed…` |
| 커널 | `blkbeansoymilk/ntl-v21-h41-avkir`(비공개), ipynb `af2b6d0a…`, 92셀 | `blkbeansoymilk/ntl-v21-h41-avkir31`, ipynb `0519304a…`, 66셀 |
| 바뀐 것 | kernel-metadata(id · title · code_file · is_private, docker_image · id_no 지움), ipynb `metadata.kaggle` 5열쇠 꼴(원본 isGpuEnabled false · dataSources · dockerImageVersionId 지움) | 같음 |
| 점검 | N1 ~ N6b · M1 ~ M5 · R1 ~ R4 모두 PASS. FAST_COMMIT 흉내: 공개 3행 → 빠른 길 · done 표지 · 3행 제출. rerun 환경변수 · 바이트 1개 바뀜 → 빠른 길 거부 | 같음. 추가로 X1 · X2(V31 − V27 = Kimi · ATLAS 파일 11개 빠짐, 바뀐 모듈 3개뿐) |
| 요청서 | `req/avkir.json`(0.5h, done "Public example only…") | `req/avkir31.json` |

- push 순서(S1이 정할 때): `expq` 요청서를 넣으면 FAST_COMMIT으로 약 3분 걸립니다(저자 커밋 178 · 173 s). 그 뒤 제출 1칸입니다. 우리 커널 2개가 RUNNING이면 R45 · R70을 따릅니다.

## 판정 입력 (로그 원문)

```
판정 입력: v21-H41 사본 준비 PASS(Avkir V27 · Avkir31 V31) | 공개 LB 미확인(bestPublicScore 0.706, R64 미충족) | CPU 재현 5/5 정확(결투 +15 · 0.66906→0.67461, loss3 0.20955→0.18079, Kimi 104→177/177, DP, V31 family 332→301 BA 0.72167→0.72502) | R76 35/35 | 장부 S10 6.7h: Kimi 건너뜀(1,073 s < 3,000), ATLAS 833~1,373 s | A에만: GPT 문체 LM · 전체 글 머리 · 같은 prompt 결정 | design ad70763
```

## 삭제함

- `analysis_v21/H41_kirilltym/a_files/`(240 KB, A ipynb에서 다시 뽑을 수 있는 diff용 사본). 체크포인트 · 캐시는 만들지 않았습니다.
- 남긴 것: 저자 코드 추출본 `nbfiles/` · `nbfiles31/`(재현 스크립트 실행용), `out/v21/H41/ext/`(8.6 MB, gitignore: ATLAS config · oof · 어댑터 머리, kprobe, 4B 토크나이저), 로그. scratch(`pylib` · 웹 응답)는 저장소 밖이고 세션이 끝나면 사라집니다.
