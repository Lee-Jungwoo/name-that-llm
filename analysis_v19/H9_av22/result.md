# v19-H9 result: Av22c 커밋 실행 (LB는 S1 제출 뒤 덧붙임)

- design 커밋: `fbbdaaf` (결과 전).
- expq 작업 `v19_h9_av22c_commit`: 접수 2026-12-10 02:55:20 KST, push 02:56(QUEUED 없이 바로 RUNNING), Kaggle COMPLETE 02:57, expq done 03:00:37(5분 16초).
- 커널: **`blkbeansoymilk/ntl-v19-h9-av22c` 버전 1**, DONE.
- 로그(`logs/kernel_Av22c_v1.log`, 원본 `out/v19/H9/kernel_out_Av22c/ntl-v19-h9-av22c.log`) 그대로:
  - `H9 Open Pool files: ['/kaggle/input/datasets/crtproduction/name-that-llm-open-pool/ntl_open_pool.parquet'] rows: [348023] (v22 = 348,023)`
  - `== H6 KERNEL DONE ==`
- 산출물: `out/v19/H9/kernel_out_Av22c/submission.parquet`(FAST_COMMIT 짧은 경로 산출물, 제출 채점 런이 다시 계산).
- `-r2` 슬러그: 만들지 않음(QUEUED 0분).
- 판정: LB 대기. 띠(design): Δ(Av22c − Av20c 0.729) ≥ +0.005 판 22 기본 / ≤ −0.004 판 20 고정 확정 / 사이 기록만. 제출은 S1.
- 삭제함: 없음(체크포인트·캐시 안 만듦).

## LB 판정 (S1, 2026-12-10 08:3x KST)

- 제출 `59613880`: **LB 0.629**. Av20c `59590262` 0.729보다 **−0.100**. 잡음 크기를 훨씬 넘습니다.
- 띠(design): Δ ≤ −0.004 → **판 20 고정 확정**. A 계열은 `blkbeansoymilk/ntl-open-pool-v20`(245,586행)에 묶습니다.
- 원인 (추정). 채점 런 로그는 볼 수 없습니다. 커밋 로그는 FAST_COMMIT 짧은 경로라 pool assert까지만 보입니다.
  - 판 22를 직접 내려받아 판 20(`data/open-pool-v13`, 245,586행)과 대조했습니다. 노트북이 읽는 4개 열은 둘 다 있습니다. 라벨 18개, flag_train_prompt_regen 모두 False, match_weight 평균 1.0·중앙값 0.77~0.78, 글 길이 분포도 같습니다. 스키마가 깨진 것은 아닙니다.
  - 바뀐 것: `v20_append_log.csv`에 ystsuji openai_codex_gen 50,103행, claude_code_gen 4,317행이 붙었습니다. claude-*·gpt-5.6-*·gpt-6-astra 행이 약 1.5~2배 늘었습니다.
  - 가장 그럴듯한 설명: 이 pool로 노트북 안에서 다시 맞춘 LinearSVC 특징과 extra draw 글이, A의 미리 학습된 뒤쪽 층(가중치·보정)이 본 분포와 어긋납니다. A′(pack)에서 본 특징 어긋남과 같은 꼴입니다.
  - 남은 가능성: 행이 42% 늘어 LinearSVC 맞춤 시간이 늘고, V1 마감(8.8h)에서 잘린 행이 늘었을 수 있습니다. 확인하려면 채점 런 시간 정보가 필요해 지금은 못 합니다.
- 교훈: A 사본의 입력 판은 공개 원본이 쓴 판(판 20)에 묶습니다. 외부 pool 판을 바꾸는 카드는 오프라인 대리 점수 없이 내지 않습니다.
- 삭제함: 대조용으로 받은 `out/v19/H9/pool_v22/`(약 180MB)는 판정 뒤 지웠습니다.
