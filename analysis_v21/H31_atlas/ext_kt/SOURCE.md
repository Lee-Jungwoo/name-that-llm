# ext_kt: kirilltym 노트북에서 꺼낸 파일 (바이트 그대로, %%writefile 줄만 뺌)

- 출처: Kaggle `kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets` 최신 판(12-12 21:18 UTC 실행, 12-13 06:5x KST `kaggle kernels pull`), 셀 77 `atlas_rules.py` · 셀 79 `check_duels.py` · 셀 48 `kimi_plan.py`.
- 라이선스: 노트북 본문 "modified Apache 2.0"(Roman Rozen IceFire v4 Ember 기반). ATLAS 4B OOF는 `harshitakumari256/ntl-atlas-bundle` v1(CC BY-SA 4.0, `oof_all.parquet` sha256 59088858785c577abc4d8f4f0a007cc3576521ccb9bfd41c22797e6373236798).
- 쓰는 곳: `analysis_v21/H31_atlas/duel_h31.py`가 `fit_pairs` · `compare` · `can_write`와 규칙 상수(WEIGHT 0.40, MAX_GAP 1.75, CLIP 8)를 그대로 import합니다.
