# v20-H17 결과: Open Pool 판 22 밖 공개 데이터 조사 — **PASS 제안** (새 데이터 대회 꼴 305,320행, 엄격 셈 145,235행 ≥ 50,000)

작성: T1 "실험 v20-H17", 12-12 06:1x KST. 설계 b2d70fa(결과 전) · 덧붙임 b9767cb(셈 전). 표 · 인용은 `survey.md`. CPU만(서버, `nice -n 10`), Kaggle · HF 조회와 공개 데이터 받기만 했습니다. GPU · TPU · 유료 API 0, 제출 0.

## 1. 판정 입력

- 판정 셈(design 2장 + 6장, 대회 꼴만): Open Pool 판 22 정리판 밖에서 라벨 맞는 새 데이터 **305,320행**(30 ~ 300단어 289,391). 판 22 원본 348,023 · train · test 글 키 겹침, 라벨 충돌 키, 앞 25단어 키 겹침, TF-IDF train 최대 cos ≥ 0.3을 뺀 뒤입니다(`logs/count_new2.log`).
- 엄격 셈(정보, 판정보다 보수적): 모음판에만 있는 키 · 라이선스 other/unknown/표기 없음 · train 프롬프트 재생성 · proxy 생성 · train 글 든 데이터셋을 더 빼고 30 ~ 300단어만 남겨 **145,235행**(`logs/strict_count.log`). 그중 한 데이터셋 `adisak/name-that-llm-generated-passages-18-models`(CC BY 4.0, 12-03 판)만 **110,836행**입니다.
- 판 22와 거의 같은 글 점검: 출처별 표본의 판 22 최대 TF-IDF cos ≥ 0.8 비율 0.9 %, adisak 0 %(`logs/poolsim.log`).
- 문턱 50,000행 대비: 판정 셈 6.1배, 엄격 셈 2.9배, adisak 하나 2.2배 → **PASS 제안**(판정은 S1).
- 판 22 정리판(321,365행) + 엄격 셈 = 466,600행 = tpul24 학습 행 77,820의 6.0배, 공개 v5 pool 119,899의 3.9배입니다(보조 기록).

## 2. 주의 (PASS여도 LB 이득을 보장하지 않음)

- **토론 근거는 섞여 있습니다.** 데이터 양 쪽: 27B 리더 fold 0 BA가 생성 글 29k → 약 250k에서 0.596 → 0.711(764822), v5 저자 38k → 120k pool에서 8B 0.57 → 0.614. 반대 쪽: "train-vs-source AUC above ~0.9 [sources] helped CV but did nothing on LB"(766982 답), 0.737 팀 "Adding a cleaned public sibling dataset to a 4B reader (no LB change)", v18-H7 #7(같은 꼴 새 생성 데이터 이득 없음). 즉 행 수만으로는 모자라고, **출처별 train 닮음 점검이 먼저**입니다.
- 라벨 위험: gemini-3.7-flash 요청이 10-08부터 3.8로 라우팅됨(766308 · 766556). adisak는 위험 행 1,776개를 스스로 표시해 두었습니다(쓸 때 뺌). adisak의 gemini-3.8-flash는 130행뿐이라 라벨 분포가 고르지 않습니다.
- 0.76 위 팀원의 글 · 데이터 출처 공개는 못 찾았습니다(주제 182개 전부, 12-07 뒤 새 주제 16개). 위쪽 무리가 쓴 데이터는 여전히 모릅니다.

## 3. (c) tpul24 −0.075는 데이터 양인가 레시피인가 (한 줄)

- 공개 v5 = pool **119,899행 × 2 epoch**(stage 1, class weights) → 대회 행 × 2 epoch(lr 5e-5 · head 5e-4) / tpul24 = 판 20 closest-first **77,820행 × 1 epoch** → 대회 행 × 2 epoch. **행 수 비 0.65, stage 1 epoch 비 0.5, pool 학습량(행 × epoch) 비 0.32.**
- 저자 곡선으로 가르기(추정): 저자의 38k pool × 2 epoch(학습량 76k, tpul24와 같은 수준)는 8B 약 0.57이었습니다. 그러니 tpul24 0.5397과의 차 약 −0.03은 레시피 · 실행 환경 몫, 0.57 → 0.614 약 −0.045는 데이터 · epoch 몫으로 읽힙니다(대략 6 : 4로 데이터 쪽이 큼, 근거: 저자 한 줄 숫자 + 다른 fold 분할, 추정).

## 4. "새 데이터 warm-start 판" 한 줄 설계안 (PASS일 때, design T1은 S1이 띄움)

- **v20-H16 코드 그대로, 추가 행 파일만 5,004행 → adisak 110,836행 − reroute 표시 행(최대 1,776) ≈ 109,060행**으로 바꿈(q8v5 칸만, f0..f4 + full 6일, 추가 행 × 1 epoch → B0 fold ≠ k 대회 행 × 1). 라벨 분포(엄격 셈 adisak): glm-5.3-flash 9,201 · gpt-5.6-luna 8,966 · gpt-5.6-terra 8,874 · gpt-6-astra 8,122 · gpt-5.6-sol 8,112 · gpt-5.5 7,883 · kimi-k3 6,930 · qwen3.8-max 6,157 · gemini-3.6-flash 6,133 · gemini-3.1-pro-preview 5,935 · claude-fable-5 5,377 · claude-opus-5 5,352 · claude-sonnet-5 5,306 · claude-opus-4-8 5,244 · claude-opus-4-6 4,742 · gemini-3.7-flash 4,420 · glm-5.3 3,952 · gemini-3.8-flash 130. **예상 TPU 시간**: H16 셈(5,004행 = 7,605칸, H11 실측 7.3 rows/s/칩)을 비례로 늘리면 일마다 약 165.7k칸 → **약 6.3h + 적재 · 점검 0.3h ≈ 6.6h / 8.3h**(6일을 칩 6개에 하나씩 동시에, 추정; 14B · Llama 칸은 한 세션에 안 들어감).
- 붙일 관문(제안, CPU 몇 분): 띄우기 전에 출처별 train-vs-source 분류 AUC(TF-IDF + LR, prompt 묶음 CV)를 재서 0.9 넘는 출처는 빼거나 줄임(766982 경고). 엄격 셈의 나머지 34,399행(alisheryusufov · markbarney · nischaydnk 등)은 두 번째 판 재료입니다.
- 데이터 파일: `out/v20/H17/strict_new_rows.parquet`(145,235행, key · model · origin · n_words · max_cos_train · text, 78 MB, git 밖). 업로드 · 커널 빌드는 하지 않았습니다.

## 5. 쓴 것 · 안 한 것

- CPU: 서버 약 1.7h(받기 대기 포함, `nice -n 10`). Kaggle API 조회 · 받기(약 4 GB 받고 지움), HF 받기 0.43 GB(지움). Kaggle 429(요청 한도)가 한 번 나서 순차로 다시 받았습니다.
- S1 지시(디스크 91 %) 뒤 새 받기를 멈추고, 원본을 지운 다음 adisak parquet(40 MB) 하나만 받아 보고 지웠습니다.
- 안 한 것: 범용 HF 증류 말뭉치 행 수 셈(꼴 다름, 판정 밖), 판 22 출처 85개 다시 받기(판 22에 이미 들어감, 12-08 뒤 새 판 0개), 출처별 train-vs-source AUC(설계안 관문으로 넘김).
- 외부 자료: 표에 slug · 올린 이 · 라이선스 · 판(갱신 시각 또는 HF sha)을 적었습니다. 남의 가중치는 받지 않았습니다(받은 데이터셋 안 가중치 파일은 받은 즉시 지움). train 글은 밖으로 보내지 않았습니다.

## 삭제함
- `out/v20/H17/dl/`(Kaggle 받은 원본 7.7 GB), `out/v20/H17/hfdl/`(HF 원본 428 MB), `out/v20/H17/rows.parquet`(2.8 GB), `rows_extra.parquet`, `new_rows.parquet`(모든 꼴 글), `one/`(adisak parquet 40 MB), `meta_tmp/`, `pull/`(노트북 코드).
- 남김(git 밖, 합 125 MB): `out/v20/H17/strict_new_rows.parquet`(78 MB, 설계안 재료), `new_keys.parquet`(41 MB, 글 없음), 검색 · 파일 목록 · 메타 csv, `readmes/`(67개, 0.9 MB), `disc/`(토론 json).
