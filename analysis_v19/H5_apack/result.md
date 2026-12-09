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

## LB 판정 (S1, 12-10 03:0x)

- A′(`blkbeansoymilk/ntl-v19-h5-apack` v1) 제출 59595056 → **LB 0.725**. Av20c 0.729 대비 **Δ = −0.004** → 띠(≤ −0.004 닫음)대로 **pack 계열 닫음**.
- 원인(추정): `--pack`은 경합을 고치지만, 모델이 배운 공개 train 특징은 pack 없이 계산됨. v19-H7이 잰 pack 특징 어긋남(sd 2~8%)이 시험에서만 생김.
- 따라서 pack을 쓰는 커밋 DONE 판(ApackDc3, ApackD, AS27, AS27w2)은 내지 않음.
