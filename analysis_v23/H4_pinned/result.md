# v23-H4 결과 (LB 대기): R100 고정 사본 2개 push · COMPLETE · 자동 제출 끝 — 12-16 15:21 KST

design 커밋 `342586f`(결과 전). 판정 숫자는 design.md 4장.

## 커널
| 카드 | 우리 커널 | 원본 | ipynb sha256 | 커널 상태 | 실행 이미지(`kaggle kernels pull -m`) | 출력 |
|---|---|---|---|---|---|---|
| K | `blkbeansoymilk/ntl-v23-h4-kalv5pin` **v1** | kalidenaiarys/dual-family-prompt-matching-kimi-atlas v5 (실측 0.743, run 383039501) | 453d7a2823c3… (= 원본 pull 바이트) | push 15:1x → RUNNING 15:17 → **COMPLETE** (15:21 이전) | `gcr.io/kaggle-private-byod/python@sha256:2757e0c7…` (**고정 들어감**; 옛 사본 ntl-r98-kalidenaia-dualfamilypr-v5는 fc720c15…) | submission.parquet 3행(FAST_COMMIT 미리보기) |
| D | `blkbeansoymilk/ntl-v23-h4-den42pin` **v1** | dennis6886/name-that-llm-glm-review-and-sibling-odds v42 (실측 0.744, run 383139218) | 10eb5a531637… (= 원본) | RUNNING 15:17 → **COMPLETE** 15:21 | 같은 2757e0c7… (**고정 들어감**) | submission.parquet 3행 |
- push 응답(expq 로그 `out/orchestration/queue/jobs/v23_h4_*.log`): "Kernel version 1 successfully pushed", invalid dataset/kernel/model source 경고 **없음**. QUEUED 없이 바로 RUNNING → R45 · 스크립트 꼴 필요 없었음.
- kernel-metadata: 원본에서 id · title · code_file · is_private · id_no만 바꿈, `docker_image` 원본 값 + `docker_image_pinning_type: original`, 입력 판 고정(`…/ntl-olmo2-native24-final-inference-assets/34`, 나머지 dataset 12개 `/1`, `estopadilla/ntl-glm-prefix-ab/2`, model 20개는 원래 판 번호 포함). R80 로그 `logs/make_h4.log`: K 코드 셀 56 = 옛 0.730 사본 코드 셀(바이트 같음) → **K와 옛 사본의 차이는 이미지 하나**(입력 판은 v5 런 = olmo2 v34로 이미 같았음, design 1장 관찰).
- `pull -m`의 dataset_sources는 판 번호를 빼고 돌려줌(표시 꼴). 판 고정이 실제로 mount에 들어갔는지는 비공개 커널이라 웹 viewmodel로 볼 수 없음(미확인). 입력 판은 최신과 같으므로 판정에는 영향 없음.

## 감시 · 제출
- 감시 `watch_h4.sh` nohup **pid 683156**(15:17:15 시작, POLL 180 s, 상한 21:17) → 두 커널 COMPLETE · parquet · 이미지 2757e0c7 확인 뒤 expq 자동 제출, **15:21:04 끝**(`out/v23/H4/watch_end.txt`, 로그 `out/v23/H4/watch.log`). pid는 이제 없음(정상 끝).
- 제출(requester S1 ctx_e33261833b1a, s1_decision): **K 59953616**(06:21:00Z) · **D 59953643**(06:21:38Z), 둘 다 PENDING. 메시지에 원본 · 판 · "R100 pinned copy" 표기. 오늘(UTC) 우리 제출 2, 남은 3.
- LB 나올 시각(추정): 채점 런 ≈ 7.3h(공개 V51 계열 중앙 438.5분, v23-H2 R97 표) → **12-16 약 22:40 KST**.
- autopilot은 다시 켜지 않음.

## 판정 (LB 뒤 S1)
- K: 0.742 ~ 0.744 → R100 확정(원인 = 이미지) · ≤ 0.733 → 시간 · 노드(R100 기각) · 0.734 ~ 0.741 → 미결(R64‴).
- D: ≥ 0.743 → v24 기준 후보 · ≤ 0.741 → 참고 · 0.742 → 참고.

## 삭제함
- 없음(체크포인트 · 캐시 없음). `out/v23/H4/`(5.1 MB: 커널 출력 · pull -m · olmo2 파일 목록 · viewmodel)은 LB 판정까지 남김.

## LB (S1 12-16 22:5x) — 판정
| 카드 | 제출 | 원본 실측 | 우리 LB | 차 |
|---|---|---|---|---|
| K kalidenaiarys v5 고정 | 59953616 | 0.743 | **0.743** | 0 |
| D dennis6886 v42 고정 | 59953643 | 0.744 | **0.744** | 0 |
- **K → R100 확정**: 고정 뗀 옛 사본 0.730 vs 고정 사본 0.743, 바뀐 것은 이미지 하나(fc720c15 → 2757e0c7). 사본 −0.013 원인 = 최신 Kaggle 이미지.
- **D → v24 기준**(R64‴: 원본 실측 0.744 = 첫 읽기, 우리 LB 0.744 = 두 번째 읽기). 기준 0.741 → 0.744(+0.003). spec_v24.md.
