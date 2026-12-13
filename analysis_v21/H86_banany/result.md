# v21-H86 결과: banany338 "0.737 explained" = kirilltym V27 계열(39 모듈 바이트 같음 + 읽기 전용 요약 셀 1개 + 설명) — **사본 안 함, Avkir 결과 대기** (12-14 03:0x)

점검만(설계 · 학습 없음, design.md 생략 — H82 꼴의 조회 · diff). 서버 CPU 약 3분, 받기 0.5 MB(노트북 + 메타), GPU 0, 제출 0, push 0.

## 판정 제안 (판정은 S1)
- **사본 안 함.** banany V2는 kirilltym V27과 같은 계열이고, 우리 Avkir(V27 바이트 사본, 제출 59807275 채점 중)가 이미 그 판입니다. Avkir LB를 기다립니다.
- 덤: banany V2(제출 59820927) 채점이 끝나면 V27 같은 바이트 재실행 잡음 눈금이 하나 더 생깁니다(ops_check가 볼 것).

## 1. 판별 실측 LB (`logs/web_viewmodel.log`, `logs/web_scores.log`; 익명 공개 웹 API, 조회만)
| 판 | 날짜(UTC) | 코드 | 실측 |
|---|---|---|---|
| V1 | 12-12 17:31 | romanrozen IceFire v4 Ember(0.735 원본) 바이트 그대로 + 요약 셀 | **0.734**(= 커널 bestPublicScore) |
| V2(현재, run 382357826) | 12-13 17:15 | kirilltym V27(evgendvorkin V44 경유) 바이트 그대로 + 요약 셀 | **채점 중**(제출 59820927, 점수 없음) |

제목 "0.737"은 상류 kirilltym V27 점수(H82 R64 교훈과 같은 꼴). 저자 본문 표도 V2 = "scoring".

## 2. diff (`diff_h86.py`, `logs/diff_h86.log`, `logs/diff_banany_vs_V27.diff`)
| 대조 | 결과 |
|---|---|
| banany vs V27: %%writefile 모듈 39 | **39 같음, 바뀜 0, 새 0, 빠짐 0** |
| 그 밖 코드 셀 | +17 −0: 끝에 `# [ours] Read-only summary …` 셀 1개(OUT parquet · train.csv 비율 출력, try/except, 제출 파일 안 바꿈) |
| 마크다운 | 39 → 18셀로 다시 씀(설명 · 출처) |
| 입력(`logs/inputs_h86.log`) | dataset 13 · model 20 · kernel `estopadilla/ntl-glm-prefix-ab` = Avkir와 같은 셋, notebook dataSources 35 고정 판 = V27과 같음 |
| ipynb sha | `4f8aa05a4d2ce197…`(V27 `3394f032…`, Avkir `af2b6d0a…`) |

## 3. 라이선스
API licenseName 없음(None). 본문은 kirilltym · evgendvorkin · romanrozen 등 출처 표기만. 사본하지 않으므로 해당 없음.

## 판정 입력
```
판정 입력: v21-H86 | banany338 V2 = kirilltym V27 계열(모듈 39/39 바이트 같음, +읽기 전용 요약 셀 1, 입력 35 고정 판 같음) | 판별 실측: V1(IceFire 0.735 원본) 0.734, V2 채점 중(제출 59820927) — 제목 0.737 = 상류 V27 점수 | 사본 안 함, Avkir(59807275) 결과 대기
```

## 삭제함
- `out/v21/H86/cj`(익명 쿠키 파일, 수 KB) 지움. 받은 노트북 · viewmodel json(`out/v21/H86/`, 약 0.6 MB)은 출처 기록으로 남김.
