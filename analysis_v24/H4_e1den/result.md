# v24-H4 결과 — R101 E1 GLM V1 덮개 33 → 50 % on den42pin

- design 커밋 **3c13707**(결과 전) · 덧붙임 1(공개 cover50 확인) **4499cc2**(결과 전).
- 커널 `blkbeansoymilk/ntl-v24-h4-e1cover50` v1, ipynb sha **610d76ec2be9…**(den42pin 10eb5a53… 대비 바이트 5개 다름), docker `2757e0c7…` pinning original(pull -m 확인), 입력 판 = den42pin.
- 제출 **60016601**(2026-12-17 15:08Z, 메시지 'R101 E1 GLM cover 50% on den42pin'). 제출 직전 UTC 12-17 우리 제출 1개(v24-H3 60016539) → 1 < 5라 바로 냄.

## 옮긴 줄 (make_h4e.py → logs/make_h4e.log, MAKE H4E PASS)
```
-def score(store, cfg, inputs, devices, dtype, group_limit=100_000, log=print):
+def score(store, cfg, inputs, devices, dtype, group_limit=145_000, log=print):
-TOKEN_LIMIT = 184_000
+TOKEN_LIMIT = 280_000
-            "0.40",
+            "0.50",
```
- markdown · notebook metadata · kernel-metadata(바뀐 키는 id · title · code_file뿐) 같음. 파이썬 셀 50 파싱. 2기기 나눔 280k/2 + 512 = 140,512 ≤ 145,000.
- 커밋 런(FAST_COMMIT): expq v24_h4_e1cover50 **COMPLETE 5분 23초**(GPU 약 0.09h ≤ 0.3h). 출력 `paired_reader.py` TOKEN_LIMIT = 280_000 · `stream_author.py` group_limit = 145_000 확인. submission.parquet 3행(보이는 표본).
- **읽은 행 수(S1 12-18 요청)**: FAST_COMMIT 커밋 런은 V1을 돌리지 않습니다(보이는 3행). 그래서 **커밋 런 로그에는 V1 행 수가 없습니다.** 숨은 test 채점 런 로그는 우리가 볼 수 없습니다. 행 수는 장부 추정 1,350 → 약 2,026(50 %)이고, 실측은 없습니다(design 0.3). CPU 리허설(가짜 길이)에서는 0.50 후보 2,026 중 280k에 1,897행(46.8 %)이 들어갔습니다. 0.40 · 184k에서는 1,350행에서 묶였습니다(v23-H2 실측).
- Kimi 바꿈 상한(`kimi_plan`: changes > 0.25 × selected 또는 > 0.08 × n이면 멈춤)은 손대지 않았습니다(S1 12-18 확인 요청).

## R97 여유 (design 0.2)
- den42pin 채점 런 428분 + 덮개 순증 +26분(INT4 +240 s, Flash +1,296 s) = 454분. 9h까지 **여유 86분**(난독화 띠 위 끝 56분). S1 상한(순증 ≤ 45분) 안.

## 공개 zehaozhao/ntl-v37-cover50 (덧붙임 1)
- `--max-cover`만 0.50으로 바꾸고 TOKEN_LIMIT 184k는 그대로 둔 NO-OP입니다(V1 행 같음). 그 밖에 ATLAS WEIGHT 0.44 → 0.48을 바꿨고 환경 고정은 없습니다. 그래서 이 카드의 대신 읽기가 아닙니다(S1 12-18 동의).

## LB
- (채점 중) 
