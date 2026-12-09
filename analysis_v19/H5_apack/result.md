# v19-H5 A′(Apack) 결과

- design 커밋: a32ceeb(결과 전).
- 빌드 점검: `logs/make_apack.log` == MAKE APACK PASS (13/13) ==. Av20c와 다른 곳은 셀 28 한 줄(`V1_PACK` False → True)과 메타 id·title·code_file뿐. 입력 47, docker_image 없음.

## 커밋 실행 (expq `v19_h5_apack_commit`)
- 18:36:57 submit → push `blkbeansoymilk/ntl-v19-h5-apack` v1 → 18:37:28 RUNNING(QUEUED 없음) → 18:42:20 **done**.
- 로그(`out/v19/H5/kernel_out_Apack/ntl-v19-h5-apack.log`) 그대로: `inputs checked: 36 absent: [] | models missing: []`, `H3 Open Pool files: [.../blkbeansoymilk/ntl-open-pool-v20/ntl_open_pool.parquet] rows: [245586]`, `H6 submission submission.parquet shape (3, 2) columns ['id', 'model']`, `== H6 KERNEL DONE ==`.
- FAST_COMMIT 짧은 길이라 V1(셀 28 ~ 31)은 커밋에서 돌지 않음. `--pack` 길은 채점 실행에서만 쓰임(코드 경로 점검은 make_apack.py 3번).

## LB (S1 제출 뒤 채움)
- S1 제출 59595056(12-09 UTC 하루 셋째, 18:4x). A′ LB: (대기) / Av20c LB: (대기) / Δ: (대기) → 띠 판정은 S1이 LB 뒤 여기에 덧붙임.

## 삭제함
- 없음(체크포인트·캐시를 만들지 않음. 커밋 산출물 out/v19/H5/kernel_out_Apack 약 0.2MB는 남김).
