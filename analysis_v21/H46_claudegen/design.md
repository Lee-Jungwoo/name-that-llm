# v21-H46 design: Anthropic 크레딧(Message Batches)으로 Claude 5종 예시 글 → H19 셀 Claude n-gram head 다시 맞춤 (결과 전 커밋)

- T1 v21-H46(S1 12-13 07:1x, task_c3ed30829696 / ctx_98437579cf4f). 근거: 사용자 12-13 07:2x "anthropic 크레딧으로 부족한 예시 데이터 채워. 자유롭게." + 07:3x "저렴하게 batch". 유료 API 금지의 예외는 이 Anthropic 크레딧뿐.
- 기준 v21 = **Av734p20**(LB 0.734). 쓸 곳 = H19 Av734rcc 셀(K1: rt head + n-gram head, W 0.25, Gemini n-gram 끔)의 **Claude n-gram head**(지금 adisak으로만 맞춤).
- 외부 가중치: 없음. 외부 자료: adisak(CC BY 4.0, out/v20/H18 사본) · 우리가 생성한 글(Anthropic API) · 참고판에 `kaanefekeles/ntl-claude-api-generations`(CC0, 12-06 판, out/v21/H26/ext_kaanef).

## 1. 가설 한 줄 · 바꾸는 요소 하나
대회 꼴(한 문단 40–250단어, 공식 API, 파일럿으로 고른 설정)로 새 공개 프롬프트에 Claude 5종이 **같은 프롬프트에 함께** 쓴 글을 adisak에 더해 Claude n-gram head를 맞추면, H19 셀의 Claude 무리 안 결정이 낫다. 바꾸는 것: **Claude head 학습 자료**(adisak → adisak + H46 생성). 나머지(rt head, GPT · GLM head, W, MAXCH, 결정 규칙)는 바이트 그대로.

## 2. 생성 (smoke 뒤 고정)
- 모델 id(`/v1/models` 12-13 07:1x, logs/models.log): claude-fable-5 · claude-opus-5 · claude-sonnet-5 · claude-opus-4-8 · claude-opus-4-6 **모두 같은 id 있음 → 근사 라벨 없음**.
- 요청 꼴(kaanef README 그대로, R52): system 없음, user 한 개 = `<prompt>\n\nWrite a single paragraph of about N words, with no title or headings.`, N ~ log-uniform[40, 250] 요청마다. temperature 안 보냄(기본). max_tokens 8000(생각 포함).
- 설정(kaanef 파일럿 fidelity 최고 값): fable-5 `effort low`(생각 항상 켜짐) · opus-4-8 `adaptive + effort low` · opus-4-6 `{}` · sonnet-5 `{}` · opus-5 `{}`(adaptive, 기본 effort).
- 프롬프트: Open Pool v13 프롬프트 표(`data/open-pool-v13/prompts.parquet`, 17,671) ∩ 판 22 출처 · 라이선스 → near-train · regen 깃발, 길이 · 형식 지시 있는 것(words · paragraph · heading · list · markdown), 1 · 2인칭(kaanef처럼 뺌), 6–60단어 밖, ystsuji · kaanef 출처, 중복을 뺀 **8,949**; 공개 train 재구성 프롬프트(pjmathematician, out/v21/H30)와 TF-IDF cos ≥ 0.5 = 0개. 라이선스 CC BY 4.0 · CC-BY-SA-4.0 · CC0(행마다 `prompt_lics` · `prompt_srcs`). **train.csv · test 글은 프롬프트에 넣지 않음**(train.csv엔 프롬프트 열이 없음).
- 캐시: 공통 system이 없고 프롬프트가 약 80토큰이라 캐시 최소 길이 미만 → cache_control 안 씀(S1 지시 "공통 system을 쓰면" 조건 밖).
- smoke(실시간 5 + 배치 100, logs/sanity.log · smoke.log): 배치 100/100 성공, **$0.38**, 글당 fable-5 $0.0055 · opus-5 $0.0066 · sonnet-5 $0.0013 · opus-4-8 $0.0035 · opus-4-6 $0.0022, 단어/N 중앙 1.00–1.08, 거절 · 줄바꿈 0.
- **본 생성: 프롬프트 2,000개 × 5 라벨 = 10,000글**(라벨당 2,000), 1,000 프롬프트씩 배치 둘(main1 = pidx 20–1019, main2 = 1020–2019) 차례로. 추정 $38, **비용 상한 $60**(넘을 것 같으면 다음 배치 안 냄). 크레딧 · 한도 오류가 나면 바로 멈추고 쓴 토큰 · 비용을 로그에.
- 거르기(kaanef 꼴): stop_reason ≠ end_turn, 20단어 미만, 빈 줄 · 제목, 거절 문구, 지시 되풀이 → 뺌. `**` 지우고 공백 하나로. train · test · adisak · kaanef 글과 키 일치 뺌.
- 산출: `out/v21/H46/gen_<tag>.parquet`(prompt · 출처 · 라이선스 · 모델 id · api_model · 설정 · N · 토큰 · stop · keep), `batches.jsonl`(배치 id · 상태), `raw_<tag>.jsonl`.

## 3. 판정 (결과 전 고정)
- 대리: B0 A 근사 OOF(2,699행, BA 0.6402), H39 `run` 꼴(K1, W 0.25, rel = 전체 prompt 묶음), 짝 = judge_h20 `paired`(prompt 묶음 bootstrap 2,000).
- 판 a = adisak Claude head(H19 배포 판 = head_D0), **판 b = adisak + H46 생성**, 참고 c = adisak + kaanef new_prompt(H26 D5), 참고 d = adisak + kaanef + H46.
- **판정 입력(R74): K1_b vs K1_a 짝 Δ ≥ 2 SD ∧ 95 % 아래 끝 > 0 → PASS**(Av734rcc 셀 Claude head를 b로 바꾼 판 = 카드, 빌드 · 제출은 S1). 0 < Δ < 2 SD → 묶음. Δ ≤ 0 → 이득 없음(닫음).
- 참고(판정 아님): 각 판 vs A, 무리별 고침 · 망침, Claude head 단독 무리 안 BA, test 꼴 작은 묶음 m 3, c vs a(kaanef), d vs c(kaanef 위에 H46이 더 보태는지).
- 자기 대조: 같은 코드로 adisak만 다시 맞춘 Claude head가 head_D0와 max|Δ| < 1e-4(아니면 중단). K1_a vs A가 H39 K1_adisak(+0.0133, 74 / 38)와 같아야 함.
- 사전 기대(추정): H26 D5(kaanef 20k 더함) vs D0 +0.0022 묶음, H39 C2 −0.0007 → b도 묶음일 확률이 큼(p(PASS) ≈ 0.15). PASS가 아니어도 생성 글은 다른 카드(Claude 판독기 · 짝 head) 재료로 남김.

## 4. 자원
Anthropic 크레딧 ≤ $60(배치), 서버 CPU ≤ 1.5h(`nice -n 10`, 2스레드; 대리 약 15분 + 거르기), GPU 0, Kaggle 0, 제출 0. 키는 `api.py`가 런타임에 .env의 ANTHROPIC_API_KEY 한 줄만 읽고 출력 · 저장하지 않음.
