# v21-H13 결과: gpt-5.5 ↔ kimi-k3 짝 태그 LM P0(PC 3060) — **FAIL, 닫음**

- 빌드 3a8968a(design 문턱 결과 전). PC 23:31 시작 → Qwen3-4B-Base 받기 → smoke PASS → sanpier 어댑터에서 이어 학습 1,250 step → train 2,699행 읽기(373 s), 01:34:53 끝(123분).
- dev 2-way BA 곡선: 0.613 → 0.893 → 0.913 → 0.917 → 0.920.
- 판정(`judge_h13.py`, 출력 `judge/`): `18-way Δ +0.0000 [+0.0000, +0.0000] (2 SD 0.0000, f 0.0000), 고침 0 / 망침 0 | head 2-way 0.8000 vs A_w 짝 안 0.8467 | FAIL`.
- 읽기: dev(adisak 글)에서는 0.92까지 오르지만, train 행에서 짝 head는 A의 짝 안 판단(0.847)보다 약해 결정 규칙이 한 행도 바꾸지 않습니다. 공식 글과 공개 생성 글 사이 어긋남(H20과 같은 꼴)으로 봅니다(추정).
- 삭제: PC `out/v21/H13/sib/adapter.safetensors` · `ckpt.pt`(판정 뒤). 남김: 특징 npz · 곡선 · 로그. PC 베이스(Qwen3-4B-Base · Qwen3-8B-Base)는 다음 PC 카드가 정해질 때까지 남김(디스크 59 %).
