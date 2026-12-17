# v24-H8 결과 — R101 Kimi 덮개 104k → 140k + V54 VRAM 패치 on den42pin

- design 커밋 **431d3a1**(결과 전) · 빌드 커밋 65fb13a.
- 커널 `blkbeansoymilk/ntl-v24-h8-kimicov` v1, ipynb sha **0422d63d29ff…**, docker `2757e0c7…` pinning original(pull -m 확인), 입력 판 = den42pin.
- 지시서 250k를 **140k로 낮춤**(design 0.1: 카드당 125k 위치는 층 반복 VRAM 정점 약 21 GB 추정 → OOM이면 Kimi · PAIR_HINT가 통째로 빠짐. 카드당 70k는 v22-H5 실측 69k · siddhant 기본 70k 근처). V54 패치는 lm-head 마지막 단계만 줄임.

## 옮긴 줄 (make_h8.py → logs/make_h8.log, MAKE H8 PASS)
```
kimi_plan.py
-KIMI_POSITIONS = 104_000
+KIMI_POSITIONS = 140_000
kimi_reader.py GState.final()  (= kirilltym V54 그대로)
+        # Local Kimi-only change. The caller reads logp and the pooled probe.
-        out = {
-            k: torch.empty(g.n, dtype=torch.float32, device=self.dev)
-            for k in ("logp", "ent", "m2", "top1")
-        }
+        out = {"logp": torch.empty(g.n, dtype=torch.float32, device=self.dev)}
-            p = lp.exp()
-            pl = p * lp
-            out["ent"][a:b] = -pl.sum(-1)
-            out["m2"][a:b] = (pl * lp).sum(-1)
-            del pl, p
-            out["top1"][a:b] = (lp.argmax(-1) == t).float()
```
- 바뀐 code 셀 2개(27 kimi_plan · 35 kimi_reader)뿐. 빌드 kimi_reader = V54 kimi_reader(끝 빈 줄 빼고 같음). markdown · notebook metadata · kernel-metadata(id · title · code_file만) 같음. 파이썬 셀 50 파싱.

## NO-OP 점검 (design 0.3 문)
- ① 빌드: Kimi 행 수를 정하는 상수는 `plan.KIMI_POSITIONS` 하나(kimi_worker 그대로), GLM_POSITIONS_FOR_KIMI 20_000 그대로 — PASS.
- ② 커밋 런(expq v24_h8_kimicov **COMPLETE 5분 25초**, GPU 약 0.09h ≤ 0.3h): Kaggle이 쓴 `kimi_plan.py`(`KIMI_POSITIONS = 140_000`) · `kimi_reader.py`가 빌드 모듈과 같음 — PASS. submission.parquet 3행(보이는 표본; FAST_COMMIT이라 Kimi 셀은 안 돎).
- ③ CPU 리허설(빌드 모듈 · 진짜 Kimi 토크나이저, train 2,699글을 큐 대신): **덮개 695글(17.2 %, 103,292 위치) → 937글(23.1 %, 139,478 위치)**, 카드 몫 69,764 / 69,714 ≤ 70,000 — PASS.
- 숨은 test의 실제 Kimi 행 수는 채점 런 로그라 볼 수 없음(큐가 695글보다 짧으면 NO-OP, design 0.3).

## R97 여유
- Kimi 한 패스 2,388 s → 2,877 s(+489 s ≈ +8.2분, v22-H5 두 점 맞춤). 428 + 8 = 436분, 9h까지 **여유 약 104분**(띠 위 끝 74분). ≤ 45분 문 안.

## 제출 · LB
- (UTC 12-18 00:00 뒤 제출 예정)
