# v19-H6 A′+D″(ApackD) 결과

- design 커밋: feabb1e(결과 전).
- 빌드 점검: `logs/make_apackd.log` == MAKE APACKD PASS (27/27) ==. Dv20pr와 다른 곳: ApackD는 셀 31 한 줄(`V1_PACK` False → True; Av20c의 셀 28) + 메타 id·title·code_file, ApackDc는 거기에 같은 셀 `V1_COST` 줄(행 비용 ×0.83). 입력 48, docker_image 없음.
- 카드와 다른 점(design 2.1): V1은 시작 때 한 번 V1_COST로 글 수를 정하므로 ApackD의 V1 덮개는 D″와 같은 약 817글(20.4%, 추정). A 수준(약 984글) 덮개는 ApackDc. 결정 요청 S1에 보냄(msg_61997ad97b70, 기본값: ApackD 주 커널, ApackDc는 커밋 실행만, 제출 커널 선택은 S1).

## 커밋 실행
### ApackD (expq `v19_h6_apackd_commit`) — DONE
- 18:46:5x submit → push `blkbeansoymilk/ntl-v19-h6-apackd` **v1** → QUEUED 없이 돎 → 18:52 **done**(5분 24초).
- 로그(`out/v19/H6/kernel_out_ApackD/ntl-v19-h6-apackd.log`) 그대로: `inputs checked: 36 absent: [] | models missing: []`, `H3 Open Pool files: [.../blkbeansoymilk/ntl-open-pool-v20/ntl_open_pool.parquet] rows: [245586] (v20 = 245,586)`, `== D27B CHECK OK ==`, `== D CHECK OK ==`, `H6 submission submission.parquet shape (3, 2) columns ['id', 'model']`, `== H6 KERNEL DONE ==`. Traceback 0.
- FAST_COMMIT 짧은 길이라 27B·V1(`--pack`)은 커밋에서 돌지 않음. 두 길은 채점 실행에서만 쓰임(코드 경로 점검은 make_apackd.py 3·4번).

### ApackDc (대안, expq `v19_h6_apackdc_commit` / `v19_h6_apackdc2_commit`)
- 18:47 push `ntl-v19-h6-apackdc` v1 → Kaggle QUEUED. 21분 QUEUED라 19:09 같은 바이트(ipynb sha 3ba1c4dd1ca6) 새 슬러그 `ntl-v19-h6-apackdc2` v1 나란히(`logs/make_apackdc2.log` PASS). 
- **ApackDc 끝**: 19:50까지 두 슬러그 모두 QUEUED(v1 63분, apackdc2 41분). 미리 알린 기본값(msg_4e1a8a4754a2, S1 답 없음)대로 expq 두 작업 cancel, Kaggle `kernels delete`로 두 커널 지움(GPU 자리 비움). 커널 바이트는 `kernel_ApackDc/`·`kernel_ApackDc2/`에 남음 — S1이 원하면 새 슬러그로 다시 push 가능(커밋 실행 미검증).

## LB (S1 제출 뒤 채움)
- 기준(S1이 A′ 59595056·D″ 59594702·Av20c LB 뒤 고름, 기본 max(A′, Av20c)): (대기) / ApackD 또는 ApackDc LB: (대기) / Δ: (대기). 띠: Δ ≥ +0.005 채택 후보, ≤ −0.004 닫음.

## 삭제함
- Kaggle QUEUED 커널 2개 `blkbeansoymilk/ntl-v19-h6-apackdc`·`ntl-v19-h6-apackdc2`(19:50, 돌지 않음). 체크포인트·캐시는 만들지 않음. 커밋 산출물 out/v19/H6/kernel_out_ApackD 약 0.3MB는 남김.
