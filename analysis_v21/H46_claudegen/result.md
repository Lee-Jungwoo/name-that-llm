# v21-H46 result: Anthropic Batches로 Claude 5종 9,985글 생성($44.63) → H19 셀 Claude head 다시 맞춤 R74 **이득 없음**

판정 제안: **닫음(이득 없음)** — K1_b(adisak + H46) vs K1_a(adisak, H19 배포) 짝 **Δ −0.0011 [−0.0033, +0.0011]**, 2 SD 0.0025, 고침 4 / 망침 7(모두 Claude). Av734rcc 셀 Claude head는 adisak 그대로 둡니다. 생성 글 9,985행은 다른 카드(Claude 판독기 학습 · 짝 head) 재료로 남깁니다.
- design `d7f3917`(결과 전: 생성량 · 문턱 · 자기 대조). 로그 `logs/models.log` · `prompts.log` · `sanity.log` · `smoke.log` · `main.log` · `measure.log`, 숫자 `out/v21/H46/measure/res_h46.json`.

## 1. 생성 (Message Batches API, 50 % 할인)
- 모델 id: `/v1/models`에 다섯 라벨 모두 같은 id → **근사 라벨 없음**. api_model 응답도 같은 id.
- 설정(kaanef README 파일럿 값, R52): system 없음, `<prompt>\n\nWrite a single paragraph of about N words, with no title or headings.`, N ~ log-uniform[40, 250], temperature 안 보냄, max_tokens 8000. fable-5 effort low · opus-4-8 adaptive + effort low · opus-4-6 / sonnet-5 / opus-5 `{}`.
- 프롬프트: Open Pool v13 프롬프트 표 → 거른 8,949개 중 pidx 0–2019 사용(CC BY 4.0 · CC-BY-SA-4.0 · CC0, 행마다 `prompt_srcs` · `prompt_lics`). train.csv · test 글은 넣지 않음. 프롬프트 캐시는 공통 system이 없고 약 80토큰이라 안 씀.

| 배치 | id | 요청 | 성공 | 남김 | 비용(배치) |
|---|---|---|---|---|---|
| sanity(실시간 5) | — | 5 | 5 | — | $0.038 |
| smoke | msgbatch_01Vr7YAnK22YjbQje7MeauKw | 100 | 100 | 100 | $0.38 |
| main1 (pidx 20–1019) | msgbatch_01Tw177fggMaWGb4amoParsn | 5,000 | 5,000 | 4,993 | $22.36 |
| main2 (pidx 1020–2019) | msgbatch_014cMfWnCQbZgHL3SG6iyFXm | 5,000 | 5,000 | 4,992 | $21.85 |
| **합** | | 10,105 | 10,105 | 9,985(본) | **$44.63**(상한 $60) |

- 본 생성 토큰(main1 + main2): 입력 766,476 · 출력 3,163,500. 라벨별 글당 출력 토큰 / 비용: fable-5 265 / $0.0070 · opus-5 629 / $0.0081 · opus-4-8 248 / $0.0033 · sonnet-5 269 / $0.0014 · opus-4-6 171 / $0.0023.
- 단어/N 중앙 1.01–1.08, 단어 중앙 101–117. 뺀 15행: refusal 11 · 기타 4. 크레딧 · 한도 오류 0.
- 산출: `out/v21/H46/gen_main1.parquet` · `gen_main2.parquet`(prompt · 출처 · 라이선스 · model · api_model · api_settings · N · 토큰 · stop · keep · raw_text), `gen_smoke.parquet`, `batches.jsonl`, `prompts.parquet`.

## 2. 대리 (B0 A 근사 OOF 2,699행, K1 꼴 W 0.25, Gemini n-gram 끔)
- 자기 대조: adisak Claude head 다시 맞춤 vs head_D0 **max|Δ| 0.00e+00**, K1_a vs A = **+0.0133 [+0.0059, +0.0208], 74 / 38**(H39 K1_adisak와 같음) → PASS.
- 자료: H46 9,985(키 뺀 뒤, 라벨당 1,995–1,999), kaanef new_prompt 20,296.
- Claude head 단독 무리 안 BA(정답 Claude 행): a 0.6273 · **b 0.6380** · c 0.6674 · d 0.6608.

| 묶음 rel | 판 | vs A Δ [95 %] | 2 SD | 고침 / 망침 | Claude 고침 / 망침 |
|---|---|---|---|---|---|
| 전체 prompt(판정) | a adisak | +0.0133 [+0.0059, +0.0208] | 0.0078 | 74 / 38 | 18 / 6 |
| | b + H46 | +0.0122 [+0.0052, +0.0196] | 0.0077 | 71 / 38 | 15 / 6 |
| | c + kaanef | +0.0111 [+0.0041, +0.0185] | 0.0076 | 68 / 38 | 12 / 6 |
| | d + kaanef + H46 | +0.0107 [+0.0037, +0.0181] | 0.0076 | 67 / 38 | 11 / 6 |
| m 3(참고) | a | +0.0115 [+0.0048, +0.0185] | 0.0074 | 66 / 35 | 13 / 7 |
| | b | +0.0119 [+0.0052, +0.0189] | 0.0073 | 65 / 33 | 12 / 5 |
| | c | +0.0122 [+0.0052, +0.0196] | 0.0074 | 67 / 34 | 14 / 6 |
| | d | +0.0119 [+0.0052, +0.0193] | 0.0074 | 66 / 34 | 13 / 6 |

판정 입력(원문):
- `판정 입력 [full] R74 K1_b vs K1_a: 이득 없음 — Δ -0.0011 [-0.0033, +0.0011] (2 SD 0.0025), 고침 4 / 망침 7; Claude {'fix': 4, 'brk': 7}`
- 참고: `[full] ref_kaanef K1_c vs K1_a: 이득 없음 — Δ -0.0022 [-0.0048, +0.0000]`(3 / 9), `[full] ref_H46_over_kaanef K1_d vs K1_c: 이득 없음 — Δ -0.0004 [-0.0019, +0.0007]`(1 / 2); m 3: b vs a +0.0004 [−0.0019, +0.0026](5 / 4, 묶음), c vs a +0.0007(6 / 4).

읽기(추정): 공식 API 글을 더하면 Claude head **단독** 무리 안 BA는 오르지만(+0.011 H46, +0.040 kaanef) K1 셀(rt head와 합친 결정)에서는 Claude 고침이 18 → 15 / 12로 줄고 망침은 6 그대로입니다. H39 C2(−0.0007)와 같은 꼴이라, **Claude n-gram head 자료를 늘리는 길은 K1 셀 안에서 막혔다**고 봅니다. Claude 무리 안 오답(121행)은 자료 양이 아니라 head 꼴(rt와 겹침)에서 막히는 것으로 보입니다.

## 3. 자원 · 삭제
- Anthropic 크레딧 **$44.63**(배치 $44.59 + 실시간 sanity $0.04). 서버 CPU 약 10분(expq `v21_h46_measure` 8분 47초, 2스레드 nice 10, RSS 2.6 GB) + 프롬프트 거르기 수 초. GPU 0, Kaggle 0, 제출 0.
- 키: `api.py`가 런타임에 .env의 ANTHROPIC_API_KEY 한 줄만 읽음. 출력 · 로그 · 커밋 없음(저장소 grep `sk-ant` 0).
- 삭제함: `out/v21/H46/raw_main1.jsonl` · `raw_main2.jsonl` · `raw_smoke.jsonl` · `meta_*.parquet` 합 19 MB(gen parquet에 같은 내용 · raw_text 있음). 남김: gen_*.parquet 11.5 MB · prompts.parquet 1.2 MB · measure/(head npz · pred · res, 0.4 MB) · batches.jsonl.
