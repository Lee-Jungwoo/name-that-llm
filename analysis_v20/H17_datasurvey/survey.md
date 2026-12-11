# v20-H17 조사 표: Open Pool 판 22 밖 공개 데이터 (12-12 04:30 ~ 06:00 KST 조회)

작성: T1 "실험 v20-H17". 설계 `design.md` b2d70fa(결과 전), 덧붙임 b9767cb(셈 전). 읽기 · 받기만 했고 Kaggle GPU · TPU · 유료 API는 쓰지 않았습니다. 검색어는 대회 이름 · 라벨 이름 · 일반어만 썼습니다(train 글 없음).

## 0. 무엇을 봤나

| 단계 | 범위 | 숫자 |
|---|---|---|
| Kaggle 검색 | `kaggle datasets list -s <q> --sort-by updated`, 검색어 37개(대회 이름 · `ntl` 류 14개, 라벨 이름 18개 + `fable` · `luna terra sol` · `llm attribution` 등), 결과가 빌 때까지 모든 쪽 | 고유 데이터셋 2,406개. 그중 판 22 출처(`source_dataset` 76 + `also_in` 포함 85개) 83개 |
| 거르기 | 이름 · 제목에 ntl / name-that-llm / nlm 류, 가중치 · 어댑터 · 특징 · OOF 이름 아님, 크기 < 0.52 GB | 198개 → 파일 목록(`datasets files`)으로 표 파일 있는 것 162개 → 판 22 사본(`*open-pool*`, `tbn12321/bk-*` 백업) 21개 빼고 **141개 받음**(표 파일 약 4.0 GB, 받은 뒤 가중치 파일 지움) |
| 범용(대회와 무관한) Kaggle 후보 | 라벨 이름이 든 범용 데이터셋 173개(예: `botcanlearn/fable5-*`, `saeedabc/dtap-bench-claude-opus-4-6`, `kishor1123/gpf-matched-news-*`, Socbench `*fable-5-traces` 사본들) | 에이전트 · 코드 · CoT 궤적 → design 6장대로 "꼴 다름", 받지 않음 |
| HF | `api/datasets?search=` 23개 검색어 | 고유 651개. 대회용 9개 중 글 데이터 6개 받음(`HLDKNotFound/name-that-llm-dataset`, `sangramrout/name-that-llm-halo-train`, `rijal028/ntl-balanced-80-20-comp-priority`, `nguyenhuucongzz01/ntl-pool-nuri-v1`, `9mark9/ntl-train-pool`, `cdtmc/ntl`). 나머지(`halley1812/name-that-llm-artifacts`, `yauwes/name-that-llm-sota-artifacts`, `taylorseries/ntl-reader14b`)는 가중치 · 노트북뿐 |
| 읽기 | `scan.py`(1,083 파일, 글 열 · 라벨 열 자동 고르기) + `scan_extra.py`(olegzholobov wide 표 녹이기, sangramrout 대화 꼴) | 라벨 맞는 행 6,263,789, 고유 글 키 886,283 |
| 셈 | `count_new2.py`(design 2장 규칙 + 정보 열), `poolsim.py`(판 22와 TF-IDF 최대 cos 표본) | 아래 2 · 3장 |

- **라벨 맞추기 규칙**(`scan.py` `map_label`): 소문자 → 공급자 접두사(`anthropic/`, `openai/`, `google/`, `z-ai/`, `moonshotai/`, `qwen/` 등) 뺌 → `_` · 공백 → `-` → claude 이름의 점을 `-`로(`claude-opus-4.6` → `claude-opus-4-6`) → 끝 날짜 · `:free` 뺌 → 18개 이름과 정확히 같으면 그 라벨. 별칭은 `gemini-3.1-pro` → `gemini-3.1-pro-preview`, `qwen3.8-max-preview` → `qwen3.8-max` 둘뿐입니다. 모호한 이름(`claude`, `gemini-flash`, `gpt-5.6`, 숫자 라벨만)은 버렸습니다. 같은 글 키에 라벨이 둘 이상이면 그 키는 모두 뺐습니다(13,536키).
- **글 키** = NFKC · 공백 정리 · casefold sha256(`analysis_v20/H2_cellretrain/pool_overlap.key`와 같음).
- **판 22 출처인 85개**는 받지 않았습니다(판 22 `source_dataset` · `also_in`으로 이미 들어감). 그중 판 22(12-08) 뒤 새 판이 올라온 것은 **0개**입니다(검색 결과 `lastUpdated` 기준).
- 옛 Open Pool 판(로컬 판 13 · 판 20 · `data/open-pool`)에만 있고 판 22에 없는 키는 0개였습니다. 판 22는 옛 판을 모두 품습니다.

## 1. 데이터셋 표

- 열 뜻: "판 22 · train · test 밖" = 고유 키 중 판 22 · train · test 어느 것과도 키가 겹치지 않는 수. "모음판" = 키의 50 % 넘게 판 22와 겹치는 데이터셋(남의 데이터를 모은 판). 새 행은 키마다 모음판이 아닌 출처에 먼저 붙였습니다. "새 행(대회 꼴, 정리 뒤)" = 라벨 충돌 · 판 22 · train · test 키 겹침 · 앞 25단어 키 겹침 · TF-IDF train cos ≥ 0.3을 뺀 뒤의 수이고, olegzholobov는 short 보기(40 ~ 250단어 기계 거르기)만 셌습니다.
- 라벨별 행(18열)은 `per_ds_labels.csv`(데이터셋 × 대회 라벨, 고유 키 수)에 있습니다. 같은 열의 원표는 `survey_table.csv`입니다.
- 판: Kaggle은 판 번호를 API가 주지 않아 **12-12 조회 때 최신 판의 갱신 시각**을 적었습니다. HF는 커밋 sha 앞 8자리입니다. 라이선스 "?"는 새 행이 100 미만이라 메타데이터를 따로 조회하지 않은 것입니다.

| # | slug | 올린 이 | 판(갱신, 12-12 조회 최신) | 라이선스 | 고유 글 키 | 라벨 수(최소~최대 행) | 판 22 키 겹침 | train·test 키 겹침 | 판 22·train·test 밖 | 모음판 | 새 행(대회 꼴, 정리 뒤) | 그중 30-300단어 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `adisak/name-that-llm-generated-passages-18-models` | adisak | 2026-12-03 16:05 | CC BY 4.0 | 111,480 | 18 (130~9,217) | 488 | 0 | 110,992 |  | 110,837 | 110,836 |
| 2 | `abdelghanyrageh/ntl-extra-merged` | abdelghanyrageh | 2026-10-18 02:25 | other | 30,506 | 18 (336~5,222) | 7,716 | 0 | 22,790 |  | 22,778 | 22,778 |
| 3 | `liuyihuileo/ntl-external-training-candidates-18` | liuyihuileo | 2026-11-16 06:07 | CC-BY-SA-4.0 | 52,659 | 18 (1,318~5,695) | 32,626 | 0 | 20,033 | 예 | 18,294 | 3,060 |
| 4 | `coiland1/ntl-master-20k` | coiland1 | 2026-10-26 13:30 | CC0-1.0 | 20,000 | 18 (1,110~1,112) | 0 | 2,375 | 17,625 |  | 17,274 | 17,274 |
| 5 | `alisheryusufov/name-that-llm-13k-api-responses-with-provenance` | alisheryusufov | 2026-12-07 14:03 | CC BY 4.0 | 13,141 | 18 (82~1,811) | 0 | 0 | 13,141 |  | 13,117 | 13,091 |
| 6 | `markbarney/ntl-matched-passages-five-models-1k` | markbarney | 2026-12-05 20:53 | CC-BY-SA-4.0 | 12,968 | 8 (0~2,000) | 0 | 0 | 12,968 |  | 12,912 | 12,912 |
| 7 | `ayhampar/ntl-ft-olmo-pair` | ayhampar | 2026-10-22 11:44 | CC-BY-SA-4.0 | 116,371 | 18 (3,884~9,803) | 85,275 | 0 | 31,096 | 예 | 11,405 | 11,405 |
| 8 | `aboodps/ntl-top10-bundle` | aboodps | 2026-11-02 19:18 | CC-BY-SA-4.0 | 212,300 | 18 (5,067~21,903) | 184,593 | 2,699 | 25,008 | 예 | 11,173 | 11,173 |
| 9 | `enaimaan/ntl-openai-generated-responses` | enaimaan | 2026-10-29 23:03 | other | 9,719 | 4 (0~2,704) | 0 | 0 | 9,719 |  | 9,634 | 9,633 |
| 10 | `riccapucho/gaggle-ntl-superset-v1` | riccapucho | 2026-11-02 18:55 | CC-BY-SA-4.0 | 252,849 | 18 (5,581~24,926) | 195,981 | 0 | 56,868 | 예 | 8,587 | 8,583 |
| 11 | `9mark9/ntl-train-pool` (HF) | 9mark9 | 2026-12-06 (sha 29cefa45) | 없음(표기 없음) | 46,614 | 18 (878~3,917) | 32,222 | 2,699 | 11,693 | 예 | 7,868 | 7,855 |
| 12 | `rijal028/ntl-balanced-80-20-comp-priority` (HF) | rijal028 | 2026-10-21 (sha 357f4131) | 없음(표기 없음) | 20,350 | 18 (400~3,221) | 9,754 | 2,699 | 7,897 |  | 7,684 | 7,684 |
| 13 | `hark99/name-that-llm-datasets` | hark99 | 2026-12-09 13:13 | other | 6,842 | 2 (0~3,421) | 0 | 0 | 6,842 |  | 6,842 | 6,842 |
| 14 | `mathleteutd/ntl-public-pool-v2` | mathleteutd | 2026-11-07 13:05 | CC-BY-SA-4.0 | 233,934 | 18 (4,475~22,336) | 203,768 | 0 | 30,166 | 예 | 5,833 | 5,833 |
| 15 | `cyx061124/ntl-pool-v2` | cyx061124 | 2026-12-01 12:35 | other | 220,161 | 18 (5,324~13,664) | 204,569 | 0 | 15,592 | 예 | 4,927 | 4,927 |
| 16 | `olegzholobov/name-that-llm-response-corpus` | olegzholobov | 2026-10-15 16:20 | other | 207,355 | 18 (2,602~39,521) | 0 | 0 | 207,355 |  | 4,412 | 4,412 |
| 17 | `nulldata/ntl-bullshitbench-v2-paragraphs` | nulldata | 2026-10-14 23:02 | other | 4,095 | 16 (0~565) | 0 | 0 | 4,095 |  | 4,092 | 4,092 |
| 18 | `nischaydnk/ntl-topic-synthetic-18llms` | nischaydnk | 2026-11-11 00:31 | CC0-1.0 | 4,137 | 18 (137~294) | 0 | 0 | 4,137 |  | 4,068 | 4,064 |
| 19 | `keisukefujiwara/nlm-extra-gen` | keisukefujiwara | 2026-11-17 09:03 | CC0-1.0 | 3,840 | 12 (0~320) | 0 | 0 | 3,840 |  | 3,796 | 3,796 |
| 20 | `colajia/ntllm-vertex-gemini-aug` | colajia | 2026-12-02 01:07 | CC0-1.0 | 5,597 | 3 (0~2,199) | 3,290 | 0 | 2,307 | 예 | 2,251 | 2,251 |
| 21 | `gtuli12/ntl-own-pool` | gtuli12 | 2026-11-04 18:12 | CC-BY-SA-4.0 | 242,586 | 18 (4,950~24,189) | 215,315 | 0 | 27,271 | 예 | 2,031 | 2,031 |
| 22 | `jeevajoji/name-that-llm-extra-passages-226k` | jeevajoji | 2026-11-09 07:26 | apache-2.0 | 255,013 | 18 (5,234~25,350) | 228,157 | 0 | 26,856 | 예 | 1,912 | 1,912 |
| 23 | `coltondowning/ntl-panel-completion` | coltondowning | 2026-12-10 04:32 | CC0-1.0 | 1,745 | 2 (0~1,134) | 0 | 0 | 1,745 |  | 1,743 | 1,743 |
| 24 | `ankiteshtiwari/ntl-curated-pool` | ankiteshtiwari | 2026-10-23 19:40 | unknown | 83,756 | 18 (3,165~6,317) | 56,531 | 0 | 27,225 | 예 | 1,661 | 1,661 |
| 25 | `supercontainer/ntl-self-generated-official-format-2026-12-09` | supercontainer | 2026-12-10 02:29 | unknown | 1,470 | 7 (0~420) | 0 | 0 | 1,470 |  | 1,435 | 1,435 |
| 26 | `coltondowning/ntl-panel-completion-targets` | coltondowning | 2026-11-23 23:09 | CC0-1.0 | 1,556 | 2 (0~1,215) | 0 | 0 | 1,556 |  | 1,275 | 649 |
| 27 | `rushkiller/name-that-llm-v2-r22` | rushkiller | 2026-12-04 03:08 | CC-BY-SA-4.0 | 2,286 | 18 (127~127) | 0 | 0 | 2,286 |  | 1,265 | 1,265 |
| 28 | `ghazarosbarseghyan91/ntl-host-gpt56-siblings` | ghazarosbarseghyan91 | 2026-12-10 15:20 | CC BY 4.0 | 1,182 | 3 (0~394) | 0 | 0 | 1,182 |  | 1,175 | 1,175 |
| 29 | `ankiteshtiwari/ntl-exact-corpus-v1` | ankiteshtiwari | 2026-11-21 06:28 | CC0-1.0 | 17,432 | 14 (0~3,641) | 16,591 | 0 | 841 | 예 | 807 | 794 |
| 30 | `prvsiyan/ntl-train-regen-normalised-v1` | prvsiyan | 2026-10-24 21:10 | CC BY 4.0 | 2,700 | 18 (150~150) | 208 | 0 | 2,492 |  | 773 | 773 |
| 31 | `leotang09/name-that-llm-fleet-corpus` | leotang09 | 2026-10-29 23:53 | CC0-1.0 | 810 | 3 (0~270) | 0 | 0 | 810 |  | 734 | 734 |
| 32 | `shakshamkarkiii/ntl-own-matched-b1` | shakshamkarkiii | 2026-11-13 09:07 | CC BY 4.0 | 701 | 12 (0~72) | 0 | 0 | 701 |  | 689 | 689 |
| 33 | `c0nn1e/ntl-qwen38-max-thinking-passages` | c0nn1e | 2026-12-06 16:24 | CC-BY-SA-4.0 | 469 | 1 (0~469) | 0 | 0 | 469 |  | 469 | 469 |
| 34 | `futbolsoka/ntl-master-balanced-pool` | futbolsoka | 2026-11-07 22:51 | CC0-1.0 | 34,793 | 18 (1,932~1,933) | 27,226 | 2,699 | 4,868 | 예 | 357 | 357 |
| 35 | `sambitpadhan/ntl-original-matched-regime-pilot` | sambitpadhan | 2026-10-25 23:42 | other | 348 | 12 (0~36) | 0 | 0 | 348 |  | 348 | 348 |
| 36 | `lourenswalters/ntl-community-vetted-05` | lourenswalters | 2026-11-12 20:41 | other | 20,300 | 17 (0~2,001) | 11,741 | 0 | 8,559 | 예 | 300 | 300 |
| 37 | `markbarney/ntl-matched-passages-four-models` | markbarney | 2026-11-22 00:03 | other | 597 | 4 (0~150) | 0 | 0 | 597 |  | 230 | 230 |
| 38 | `ahmedberatozer/ntl-pool-v4` | ahmedberatozer | 2026-10-21 06:22 | CC-BY-SA-4.0 | 71,925 | 18 (2,195~6,437) | 62,318 | 0 | 9,607 | 예 | 159 | 159 |
| 39 | `nguyenhuucongzz01/ntl-pool-nuri-v1` (HF) | nguyenhuucongzz01 | 2026-11-21 (sha 706926ce) | 없음(표기 없음) | 123,265 | 18 (3,285~10,796) | 101,983 | 0 | 21,282 | 예 | 139 | 135 |
| 40 | `tyz123456/ntl-compact-answer-provenance-20261017` | tyz123456 | 2026-10-17 02:10 | ? | 371 | 12 (0~36) | 0 | 0 | 371 |  | 11 | 8 |
| 41 | `fleongg/ntl-quality-selected-public-svc-pool` | fleongg | 2026-10-22 08:49 | ? | 40,129 | 18 (840~3,490) | 33,630 | 0 | 6,499 | 예 | 8 | 8 |
| 42 | `danilaswag/ntl-bullshitbench-v2-stress` | danilaswag | 2026-11-19 12:06 | ? | 350 | 13 (0~71) | 0 | 0 | 350 |  | 6 | 6 |
| 43 | `ifuurh/name-that-llm-community-only-20261029` | ifuurh | 2026-10-29 15:13 | ? | 81,874 | 18 (3,437~6,304) | 69,529 | 0 | 12,345 | 예 | 4 | 4 |
| 44 | `zibowang819/ntl-v1-artifacts` | zibowang819 | 2026-10-21 07:16 | ? | 38,267 | 18 (1,310~3,444) | 35,786 | 0 | 2,481 | 예 | 3 | 3 |
| 45 | `gougou1/ntllm-709-extra` | gougou1 | 2026-11-13 17:29 | ? | 10,044 | 18 (226~709) | 9,845 | 0 | 199 | 예 | 1 | 1 |
| 46 | `sharipov7ar/ntl-same-prompt-passages-benchmarks-proxy` | sharipov7ar | 2026-10-22 14:51 | ? | 751 | 12 (0~112) | 715 | 0 | 36 | 예 | 1 | 1 |
| 47 | `olegzholobov/name-that-llm-response-corpus [quarantine_luna]` | olegzholobov | 2026-10-15 16:20 | other | 74,693 | 1 (0~74,693) | 0 | 0 | 74,693 |  | 0 | 0 |
| 48 | `ayhampar/ntl-ft-pair` | ayhampar | 2026-10-22 08:45 | ? | 116,371 | 18 (3,884~9,803) | 85,275 | 0 | 31,096 | 예 | 0 | 0 |
| 49 | `ayhampar/ntl-ft-rnd` | ayhampar | 2026-10-21 17:49 | ? | 116,371 | 18 (3,884~9,803) | 85,275 | 0 | 31,096 | 예 | 0 | 0 |
| 50 | `ayhampar/ntl-ft-sib` | ayhampar | 2026-10-21 17:46 | ? | 116,371 | 18 (3,884~9,803) | 85,275 | 0 | 31,096 | 예 | 0 | 0 |
| 51 | `ankiteshtiwari/ntl-curated-pool-routed` | ankiteshtiwari | 2026-10-23 20:12 | ? | 83,752 | 18 (3,165~6,318) | 56,528 | 0 | 27,224 | 예 | 0 | 0 |
| 52 | `ankiteshtiwari/ntl-curated-pool-80k` | ankiteshtiwari | 2026-10-23 19:52 | ? | 70,424 | 18 (2,517~5,826) | 47,896 | 0 | 22,528 | 예 | 0 | 0 |
| 53 | `ozertuu/ntl-recovery-frozen-cv-20261025` | ozertuu | 2026-10-25 19:36 | ? | 78,482 | 18 (2,488~6,886) | 65,359 | 2,699 | 10,424 | 예 | 0 | 0 |
| 54 | `joannaciesielski/ntllm-external-v1` | joannaciesielski | 2026-11-05 23:10 | ? | 127,836 | 18 (3,639~16,160) | 119,690 | 0 | 8,146 | 예 | 0 | 0 |
| 55 | `samarth1006/nthl-pool-v6` | samarth1006 | 2026-10-25 21:49 | ? | 57,795 | 18 (2,574~3,424) | 49,814 | 0 | 7,981 | 예 | 0 | 0 |
| 56 | `anilmittal/ntl-clean-master-pool` | anilmittal | 2026-11-26 04:37 | ? | 166,346 | 18 (673~20,798) | 160,224 | 0 | 6,122 | 예 | 0 | 0 |
| 57 | `prvsiyan/ntl-public-in-style-pool-v1` | prvsiyan | 2026-10-26 20:59 | ? | 38,642 | 18 (1,231~3,316) | 37,087 | 0 | 1,555 | 예 | 0 | 0 |
| 58 | `arnabkarmakar/ntl-pinned-060` | arnabkarmakar | 2026-10-30 00:44 | ? | 13,893 | 18 (245~2,081) | 12,785 | 0 | 1,108 | 예 | 0 | 0 |
| 59 | `ankiteshtiwari/ntl-exact-extra-v1` | ankiteshtiwari | 2026-11-21 10:03 | ? | 17,419 | 14 (0~3,639) | 16,591 | 0 | 828 | 예 | 0 | 0 |
| 60 | `ankiteshtiwari/ntl-exact-corpus-v3` | ankiteshtiwari | 2026-11-23 01:13 | ? | 17,009 | 9 (0~3,639) | 16,236 | 0 | 773 | 예 | 0 | 0 |
| 61 | `aromalvk/ntl-extra-merged` | aromalvk | 2026-10-22 17:10 | ? | 15,761 | 18 (245~1,288) | 15,156 | 0 | 605 | 예 | 0 | 0 |
| 62 | `samarth1006/nthl-pool-v10` | samarth1006 | 2026-10-29 21:21 | ? | 54,401 | 18 (65~8,741) | 53,946 | 0 | 455 | 예 | 0 | 0 |
| 63 | `hongjianhe/ntl-v16-public-input-snapshot` | hongjianhe | 2026-11-03 14:14 | ? | 190,698 | 18 (3,278~21,607) | 190,304 | 0 | 394 | 예 | 0 | 0 |
| 64 | `morginalium/name-that-llm-clean-pool-v1` | morginalium | 2026-11-02 09:05 | ? | 190,588 | 18 (3,278~21,550) | 190,304 | 0 | 284 | 예 | 0 | 0 |
| 65 | `chesteryuan/ntl-dataset-modify` | chesteryuan | 2026-10-27 06:21 | ? | 2,699 | 18 (149~150) | 0 | 2,498 | 201 |  | 0 | 0 |
| 66 | `ankiteshtiwari/ntl-exact-corpus-v2` | ankiteshtiwari | 2026-11-22 07:44 | ? | 5,358 | 12 (0~600) | 5,179 | 0 | 179 | 예 | 0 | 0 |
| 67 | `zakirkhanaleemi/name-that-llm-benchmarks-proxy-generations` | zakirkhanaleemi | 2026-10-19 10:03 | ? | 834 | 8 (0~186) | 724 | 0 | 110 | 예 | 0 | 0 |
| 68 | `harshitkmr/ntl-pool-s3` | harshitkmr | 2026-11-02 04:04 | ? | 66,052 | 18 (504~6,000) | 66,011 | 0 | 41 | 예 | 0 | 0 |
| 69 | `cosmorin/name-that-llm-audited-external-response-sample` | cosmorin | 2026-12-10 22:16 | ? | 180 | 18 (10~10) | 162 | 0 | 18 | 예 | 0 | 0 |
| 70 | `mohitnehete2005/ntl-external-clean` | mohitnehete2005 | 2026-11-02 05:09 | ? | 3,736 | 18 (150~245) | 3,720 | 0 | 16 | 예 | 0 | 0 |
| 71 | `HLDKNotFound/name-that-llm-dataset` (HF) | HLDKNotFound | 2026-12-02 (sha aeb0991b) | 없음(표기 없음) | 51,600 | 18 (2,862~2,871) | 49,050 | 2,550 | 0 | 예 | 0 | 0 |
| 72 | `adityashukla1908/ntl-q8pool` | adityashukla1908 | 2026-12-10 17:42 | ? | 158,551 | 18 (4,967~9,150) | 155,852 | 2,699 | 0 | 예 | 0 | 0 |
| 73 | `arshianrax/name-that-llm-dataset` | arshianrax | 2026-11-04 17:23 | ? | 2,699 | 18 (149~150) | 0 | 2,699 | 0 |  | 0 | 0 |
| 74 | `cdtmc/ntl` (HF) | cdtmc | 2026-12-10 (sha dbddbb15) | 없음(표기 없음) | 2,699 | 18 (149~150) | 0 | 2,699 | 0 |  | 0 | 0 |
| 75 | `mahapatraashok/name-that-llm` | mahapatraashok | 2026-10-28 10:16 | ? | 2,699 | 18 (149~150) | 0 | 2,699 | 0 |  | 0 | 0 |
| 76 | `mansianilkadam/name-that-llm-data` | mansianilkadam | 2026-11-09 22:31 | ? | 2,699 | 18 (149~150) | 0 | 2,699 | 0 |  | 0 | 0 |
| 77 | `mercurydust/ntllm-chatgpt-a-b` | mercurydust | 2026-11-06 06:36 | ? | 2,699 | 18 (149~150) | 0 | 2,699 | 0 |  | 0 | 0 |
| 78 | `qiuzilang/ntl-dataset` | qiuzilang | 2026-10-16 11:06 | ? | 2,699 | 18 (149~150) | 0 | 2,699 | 0 |  | 0 | 0 |
| 79 | `rayanbabur/ntl-curated-pool` | rayanbabur | 2026-11-20 12:28 | ? | 54,000 | 18 (3,000~3,000) | 54,000 | 0 | 0 | 예 | 0 | 0 |
| 80 | `sangramrout/name-that-llm-halo-train` (HF) | sangramrout | 2026-12-10 (sha 35fec1df) | CC BY-SA 4.0 | 121,276 | 18 (4,827~6,850) | 118,577 | 2,699 | 0 | 예 | 0 | 0 |
| 81 | `satoengineer/name-that-models` | satoengineer | 2026-12-10 18:16 | ? | 2,699 | 18 (149~150) | 0 | 2,699 | 0 |  | 0 | 0 |
| 82 | `souhardyatalukdar/ntl-data` | souhardyatalukdar | 2026-11-06 14:12 | ? | 2,699 | 18 (149~150) | 0 | 2,699 | 0 |  | 0 | 0 |
| 83 | `suyuchuan/name-that-llm-train-style-features-csv` | suyuchuan | 2026-11-16 06:33 | ? | 2,699 | 18 (149~150) | 0 | 2,699 | 0 |  | 0 | 0 |
| 84 | `tensura911/ntl-v101-tpu-data` | tensura911 | 2026-11-27 07:25 | ? | 215,809 | 18 (3,541~21,322) | 215,809 | 0 | 0 | 예 | 0 | 0 |

## 2. 새 데이터 셈 (design 2장 규칙, `logs/count_new2.log` · `logs/strict_count.log`)

| 단계 | 행(고유 글 키) |
|---|---|
| 라벨 맞는 고유 키(모든 받은 데이터셋) | 886,283 |
| 라벨 충돌 뺌 | 872,747 |
| 판 22 원본(348,023) · train · test 글 키 겹침 뺌 | 562,846 |
| 앞 25단어 키가 판 22 · train · test와 같은 것 뺌(거의 같은 글) | −4,361 |
| 정리 규칙 ③ TF-IDF train 최대 cos ≥ 0.3 뺌 | −9,455 → **549,030**(모든 꼴) |
| 그중 olegzholobov all 보기에만 있는 범용 벤치 · 코드 · 에이전트 글(꼴 다름) / quarantine_luna | 243,705 / 5 |
| **대회 꼴 새 행(판정 셈)** | **305,320**(30 ~ 300단어 289,391) |
| 엄격 셈: 모음판에만 있는 키 뺌 | 227,599 |
| ‥ 라이선스 CC · MIT · Apache만(other · unknown · 표기 없음 뺌) | 170,127 |
| ‥ train 프롬프트 재생성 · 패널 채우기 데이터셋 뺌(`prvsiyan/ntl-train-regen-normalised-v1`, `coltondowning/ntl-panel-completion(-targets)`) | 166,336 |
| ‥ 이름 · 설명에 proxy(Kaggle Benchmarks proxy 생성)인 데이터셋 뺌 | 162,540 |
| ‥ train 글을 품은 데이터셋 뺌 | 145,266 |
| ‥ 30 ~ 300단어 | **145,235** |

엄격 셈의 출처: `adisak/name-that-llm-generated-passages-18-models` **110,836**, `alisheryusufov/name-that-llm-13k-api-responses-with-provenance` 13,091, `markbarney/ntl-matched-passages-five-models-1k` 12,912, `nischaydnk/ntl-topic-synthetic-18llms` 4,064, `rushkiller/name-that-llm-v2-r22` 1,265, `ghazarosbarseghyan91/ntl-host-gpt56-siblings` 1,175, `leotang09/name-that-llm-fleet-corpus` 734, `shakshamkarkiii/ntl-own-matched-b1` 689, `c0nn1e/ntl-qwen38-max-thinking-passages` 469.

엄격 셈 라벨별: gpt-5.6-luna 11,757 · gpt-5.6-terra 11,697 · gpt-5.6-sol 10,926 · glm-5.3-flash 10,146 · gpt-6-astra 9,256 · gpt-5.5 9,045 · kimi-k3 8,701 · claude-fable-5 8,533 · qwen3.8-max 8,506 · claude-opus-5 7,805 · claude-sonnet-5 7,805 · claude-opus-4-8 7,681 · claude-opus-4-6 7,107 · gemini-3.6-flash 6,719 · gemini-3.7-flash 6,640 · gemini-3.1-pro-preview 6,532 · glm-5.3 4,921 · **gemini-3.8-flash 1,458**(가장 적음).

### 2.1 판 22와 거의 같은 글인가 (`poolsim.py`, `logs/poolsim.log`)
- 출처마다 표본 300행의 판 22 최대 TF-IDF cos(word, english stop, sublinear, min_df 2): 전체 표본 cos ≥ 0.8은 **0.9 %**, ≥ 0.5는 19.5 %입니다. adisak는 중앙값 0.199, ≥ 0.8 0 %, ≥ 0.5 1.0 %로 판 22와 거의 겹치지 않는 새 글입니다. cyx061124 · ayhampar(모음판)만 ≥ 0.8이 6 ~ 15 %입니다.
- 0.4 ~ 0.5 무리(markbarney, ankiteshtiwari 등)는 같은 프롬프트에 다른 모델이 답한 글로 봅니다(추정).

### 2.2 adisak 데이터셋 점검 (parquet 하나만 받아 보고 지움)
- `adisak/name-that-llm-generated-passages-18-models`: CC BY 4.0, 12-03 16:05 판, 111,480행 23열. 설명: 올린 이가 2026-10 ~ 11월 **유료 API로 직접 생성**(route: openrouter 50,037 · openai-batch 42,041 · anthropic-batch 12,493 · vertex 6,909), 프롬프트 9,012개(다른 LLM이 씀, 대회 글 없음), 29 ~ 282단어(중앙 100), 생성 달 10월 109,538 · 11월 1,942, reasoning 설정 provider default 102,289 · low 8,701 · high 490.
- served_model 불일치로 보인 5,368행은 `anthropic/claude-opus-4.6` 꼴 이름 차이뿐입니다(실제 불일치 0, 추정 아님: 값 확인). `possible_reroute_to_gemini_3_8` = 1,776행(모두 gemini-3.7-flash 라벨) — 10-08 뒤 3.7 → 3.8 라우팅(토론 766308 · 766556) 위험 행이므로 쓸 때 뺍니다. gemini-3.8-flash 라벨은 130행뿐입니다.
- 우리 쪽 쓰기: 남이 만든 공개 데이터(CC BY 4.0)를 받기만 하므로 유료 API 금지와 충돌하지 않습니다(외부 자료 해제 12-09).

## 3. 꼴 다른 범용 말뭉치 (판정 밖, 행 수 셈 안 함 또는 메타만)

| 출처 | 라벨(이름 기준) | 꼴 | 메모 |
|---|---|---|---|
| `olegzholobov/name-that-llm-response-corpus` all 보기 (Kaggle, other, 10-15 판) | 18 | 공개 벤치 · HF 응답 모음(speechmap, EQ-Bench, VLADBench, APIFlow, SWEeper 등 31출처), 코드 · 에이전트 섞임 | 새 행 243,705(꼴 다름) — gpt-5.6-luna 105,759 · claude-opus-4-8 37,469 · glm-5.3-flash 24,699 편중. short 보기 4,412행만 대회 꼴로 셈(라이선스 other라 엄격 셈 밖). quarantine_luna 74,790행은 저자가 약한 라벨로 격리 |
| HF `Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-…-Distillation-Dataset`(MIT, 2,752 파일)와 사본 6개 | gpt-5.5 · gemini-3.1-pro · claude-fable-5 · (qwen-3.7-max, 라벨 아님) | 증류 SFT(코딩 · 사이버 · 응용 과학) | 받지 않음 |
| HF `r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation`(other) | qwen3.8-max · kimi-k3 | 증류 SFT · reasoning | 받지 않음 |
| HF `*/Fable-5-traces`(수십 개), `*/claude-fable-5-claude-code`(수십 개), `AletheiaResearch/GPT-5.5-Codex`, `armand0e/gpt-5.5-agent`, `greghavens/kimi-k3-coding-and-debugging-traces` 등 | 1개씩 | 에이전트 · 코드 궤적 | 받지 않음 |
| Kaggle `botcanlearn/fable5-*`(10개), `akseley/manusagents-fable-5`, `saeedabc/dtap-bench-claude-opus-4-6`, `kishor1123/gpf-matched-news-7056-responses-from-12-models` | 1 ~ 몇 개 | SFT · 벤치 | 받지 않음 |

## 4. (b) 토론: 위쪽 팀 · 데이터 출처 글 (주제 182개, 글 740개; 12-07 뒤 새 주제 16개)

- **0.76 위 팀원이 쓴 글은 찾지 못했습니다.** 12-07 뒤 새 주제 16개 중 가장 높은 점수는 0.737입니다(아래). "how we got 0.8" 류 글은 없습니다.
- 데이터 양 · 출처 주장(그대로 따옴):
  - 토론 764822(12-06, 27B 리더 실험 글의 답): "the dense 27B kept improving with more data which is 0.596 on fold 0 with 29k generated passages before the train data and 0.711 with about 250k first." — https://www.kaggle.com/competitions/name-that-llm/discussion/764822
  - 토론 766982(tbn12321, 12-11, "Progress notes at 0.737"): "Readers: our own Qwen3.8-27B and Qwen3-8B LoRA classifiers (open pool first, then the host train) … What did not help us … Adding a cleaned public sibling dataset to a 4B reader (no LB change)" · "Caution: our OOF reads 0.791 BA, but our public LB is 0.737. Much of that gap comes from public pool texts written for the same host prompts." — https://www.kaggle.com/competitions/name-that-llm/discussion/766982
  - 같은 글 답(0.729 팀): "Sources that were easy to separate from the host train (train-vs-source AUC above ~0.9) helped CV but did nothing on LB. Checking that per source might help." — 위 링크
  - 토론 766265(wmymhm, 12-09) "Data Bottleneck?": 질문뿐, 답 없음. 토론 765933(crtproduction, 12-08): 판 22("v20") 공개 알림.
  - 토론 766308 · 766556: gemini-3.7-flash 요청이 10-08부터 3.8로 라우팅됨 — 새로 생성된 3.7 라벨 글의 라벨 위험.
- 앞 조사(v18-H7 survey #7, 토론 763835 · 765712 · 765135): 같은 꼴 새 생성 데이터를 0.73 스택에 더해 이득 없음 / LB 내려감.

## 5. (c) 공개 v5 어댑터 학습 레시피

- `dhruvtibarewal/nlm-l24-adapters-v5`(MIT): 제목 "NTL Two-Stage LoRA24 Adapters (120k pool)". 설명은 출처 인용 요청 한 줄뿐입니다.
- 저자 노트북 `dhruvtibarewal/name-that-llm-fully-reproducible`(코드만 읽음) "Reproducing the members": "**Pool.** `nlm_pool_v5.parquet` (119,899 passages) = the 122k clean public pool (`nuridudak/ntl-130k-clean-passages`) plus our own free-proxy generations, minus any text in train, minus passages carrying a typographic mark their model never [uses] … [TF-IDF cos with] a train passage is 0.3 or more." · "**LoRA members.** `train_l24.py` …: stage 1 `--stage 1 --epochs 2` on the pool with class weights, stage 2 `--stage 2 --epochs 2 --lr 5e-5 --head_lr 5e-4` on the official rows, 5 prompt-grouped folds plus a full fit. bf16 on one A100; 10 h for the 14B stage 1."
- 같은 글 "The data lesson": "On a 38k pool four different backbones all finished near 0.57. The same recipe on 120k passages gave 0.634 for the 14B and 0.614 for the 8B. Two stage-1 epochs beat one by +1.1 on the 8B; three were worse."
- 표: 8B(q8v5) 5-fold OOF 0.614, 14B(q14v5) 0.634, Llama-8B(ll8v5) 0.597 — 우리 B0 정직 OOF(0.6142 · 0.6346 · 0.5968)와 같습니다.
