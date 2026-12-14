# v22-H3 결과: ye070301 "ntl-w17-tiebreak737" V1 = aikhmelnytskyy V31 코드 바이트 그대로(kirilltym **V31** 0.728 + LoRA24 · cl5 동점 깨기) — 같은 코드 aikh V31 실측 **0.729**, ye V1은 채점 중 → **사본 안 함** (12-14 15:3x KST)

점검만(설계 · 학습 없음, design.md 생략 — H82 · H86 꼴의 조회 · diff). 서버 CPU 약 3분, 받기 약 1.1 MB(노트북 2개 + 메타), GPU 0, 제출 0, push(Kaggle) 0.

## 판정 제안 (판정은 S1)
- **사본 안 함(R64 미충족).** ye V1의 판 단위 실측이 아직 없고(제출 59849611 채점 중), 코드가 바이트까지 같은 aikh V31의 실측이 **0.729**(제출 59822962)라서 문턱 0.739에 닿을 길이 보이지 않습니다.
- **"0.740"은 점수 주장이 아님**: 첫 셀(중국어 fork 설명) 줄은 "预期分数：作者公开 0.737 … (0.735≈147 名，0.740≈109 名)" — 순위 환산표 속 0.740입니다. 기대 점수로는 원작자 제목 0.737을 적었고, 이것도 상류 kirilltym V27 점수(H82 교훈 그대로)입니다.
- 계열: **V27(Avkir) 계열 아님**. kirilltym V31(Kimi · ATLAS 결투 모듈 11개 빠진 판, 실측 0.728) + aikh 동점 깨기 → V27 대비 "무게 · 동점 깨기만" 표는 해당 없음(아래 2장).
- 실측 다시 볼 시각: **12-15 00:30 KST(15:30 UTC)** — ye V1 런 06:00 UTC, 채점 ≤ 9h. 같은 때 aikh 새 런 382599177(V32, 판 목록에 아직 없음)도 봅니다. 둘 중 하나라도 ≥ 0.739면 그때 받기 · diff부터 다시 합니다(ops_check가 볼 것).

## 1. 판 단위 실측 LB (`logs/web_viewmodel.log`, `logs/web_scores.log`; 익명 공개 웹 API, 조회만, 06:2x UTC)
| 커널 · 판 | 날짜(UTC) | 런 · 상태 | 실측 |
|---|---|---|---|
| ye070301 `ntl-w17-tiebreak737` **V1**(유일 판) | 12-14 06:00 | run 382589334, COMPLETE(커밋 665 s, T4) | **채점 중**(제출 59849611, 점수 없음; 커널 bestPublicScore 없음) |
| aikhmelnytskyy `0-737-glm-kimi-atlas-tiebreak-lora24-cl5` V31(현재) | 12-13 18:07 | run 382377825, COMPLETE(678 s) | **0.729**(제출 59822962) |
| aikh 커널 최고 | — | V23(run 381760445, IceFire v4 바탕 옛 판) | 0.735 |
| aikh V28(H82가 본 판) | 12-12 21:12 | run 381950670 | 0.734(H82) |
| aikh 새 런 | — | mostRecentRunId 382599177(판 목록에 아직 없음) | 미상 |
| (상류) kirilltym V27 / V31 | 12-12 | run 381952214 / 381967601 | 0.737 / 0.728 |

## 2. diff (`diff_h3.py`, `logs/diff_h3.log`, `logs/diff_ye_vs_*.diff`)
| 대조 | %%writefile 모듈 | 그 밖 코드 셀 | 코드 셀 목록 바이트 같음 |
|---|---|---|---|
| ye vs **aikh V31**(현재, 오늘 받음) | 31 같음 · 바뀜 0 · 새 0 · 빠짐 0 | +0 −0 | **True** |
| ye vs aikh V28(H82 받음) | 31 같음 | +49 −33 | False |
| ye vs kirilltym V31 | 28 같음 · 새 3(`cl1_load.py` · `cl5_infer_worker.py` · `cl6_worker.py`) | +297 −0 | False |
| ye vs kirilltym V27 = Avkir | 25 같음 · 바뀜 3(`check_glm.py` · `paired_reader.py` · `v1_stage.py`) · 새 3 · **빠짐 11**(`atlas_duel` · `atlas_rules` · `duel_apply` · `duel_worker` · `kimi_apply` · `kimi_plan` · `kimi_reader` · `kimi_worker` · `check_duels` · `check_kimi_plan` · `compare_weights.html`) | +299 −40 | False |

- 다른 것은 맨 앞 마크다운 1셀(fork 설명)뿐. `metadata.kaggle` dataSources 27개 = aikh V31과 같음.
- 입력(kernel-metadata): dataset 13 · model 12 · kernel `estopadilla/ntl-glm-prefix-ab` = 오늘 받은 aikh와 같은 셋(Avkir의 model 20과 다름 — Kimi · ATLAS 입력 없음).
- ipynb sha: ye `5745b308c5291b96…`, aikh V31 `1242d796ff25656f…`, aikh V28 `600f3f03…`, V27 `3394f032…`, Avkir `af2b6d0a…`.

## 3. 라이선스
API licenseName 없음(ye · aikh 모두 None). 본문은 Apache-2.0 상류(IceFire · kirilltym) 표기 그대로. 사본하지 않으므로 더 볼 것 없음.

## 4. 사본 · R80 · 장부 · 요청서
해당 없음(문턱 미충족 → 2단계 하지 않음).

## 판정 입력
```
판정 입력: v22-H3 | ye070301 W17 V1 = aikh V31 코드 바이트 그대로(+fork 설명 md 1셀), kirilltym V31(0.728) + LoRA24 · cl5 동점 깨기 — V27/Avkir 계열 아님(모듈 11개 빠짐) | 판별 실측: ye V1 채점 중(제출 59849611), 같은 코드 aikh V31 0.729(제출 59822962) | "0.740" = 첫 셀 순위 환산표, 점수 주장 아님 | 사본 안 함; 다시 볼 시각 12-15 00:30 KST(ye V1 · aikh 새 런 382599177)
```

## 삭제함
- `out/v22/H3/cj`(익명 쿠키 파일, 수 KB) 지움. 받은 노트북 2개 · viewmodel json(`out/v22/H3/`, 약 1.1 MB)은 출처 기록으로 남김.

- (S1 12-15 00:5x, S7 42회) samuelmainamacharia/ntl-w17-tiebreak737 v2는 같은 slug의 fork(aikh V31 계열) — 실측 안 함, 사본 안 함 판정 그대로.
