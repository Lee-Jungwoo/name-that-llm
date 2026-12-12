# v21-H15 design: Av734tp = Av734p20 + v21-H11 카드 3(gauss train 패스 미리 계산) FAST_COMMIT — 결과 전 커밋

- T1 v21-H15 (task task_bc8cd6f9070a, dispatch ctx_d251868e9d61). S1 지시: 12-13 01:3x. v21-H11 K2가 PASS했고 H8은 FAIL이므로 prefetch 없는 판을 씁니다. 제출은 S1이 정합니다(12-12 UTC 기준 남은 2칸).
- 기준: v21 = Av734p20(`blkbeansoymilk/ntl-v20-h19-av734p20` v1, LB 0.734, sha `ce234b4f…`).
- 근거: v21-H11 K2 PASS(`5b89953`). max|ΔZtr| 0.0, gauss argmax 1.0, pre와 live의 LP · submission 바이트 같음, 아낀 시간 0.167h/런.

## 1. 바꾸는 것
- 노트북: `analysis_v21/H11_s10pre/kernel_Av734tp`(sha `ef0ac411…`, Av734p20에서 셀 3 · 24 · 27만 바뀜)를 그대로 씁니다. 다만 **셀 3의 FAST_COMMIT 블록 끝에 print 전용 줄 묶음 하나를 더합니다.**
  - 무엇을 찍나: 마운트된 `trpre_manifest.json`의 torch · transformers · GPU와 이 이미지의 값을 비교해 `TRPRE env check: {...} | match: {q14v5, q8v5}`를 찍습니다.
  - 왜 더하나: S1이 요청한 확인 줄 `precomputed train pass + prm used`는 **커밋 로그에 나올 수 없습니다.** 셀 27 전체가 `if not FAST_COMMIT:` 안에 있고, 채점 rerun 로그는 보이지 않기 때문입니다. 채점 런이 키를 놓치는 길 가운데 커밋 때 볼 수 있는 것은 docker 이미지 판과 GPU뿐이라, 그것을 대신 찍습니다(채점 rerun은 커밋한 버전의 환경으로 돈다고 가정, 추정).
  - 예외는 모두 잡아 'skipped'만 찍습니다. 채점 경로(셀 27 이후)는 바이트 그대로입니다.
  - 새 노트북 sha `1a7a4139…`(`make_h15.py`, `logs/make_h15.log` PASS 12/12).
- 슬러그: `blkbeansoymilk/ntl-v21-h11-av734tp` 그대로(H11 빌드 메타 그대로). 입력은 Av734p20 + `blkbeansoymilk/ntl-v21-h11-trpre-ds`(비공개, CC0)입니다. 외부 가중치는 새로 쓰지 않습니다.
- 채점 런 동작: 키가 맞으면 q14v5 · q8v5의 train 패스와 gauss fit을 건너뜁니다(K2 실측 0.167h/런). 출력은 K2에서 바이트 같음을 확인했습니다. 키가 다르거나 데이터셋이 없으면 `GAUSS PRE MISMATCH/MISSING` 줄을 찍고 live 길로 가므로 **점수는 Av734p20과 같은 꼴입니다.** 아낀 시간은 그 뒤 단계(V1 창)로 넘어갑니다.

## 2. LB 판정 (결과 전 고정, S1 지시, 고치지 않음)
- **LB ≥ 0.735 → 기준 교체(v22).**
- **0.733 ~ 0.734 → 묶음**(같은 꼴, 런 시간만 아낌). 기준은 그대로이고, Av734tp는 런 시간을 아끼는 판으로 둡니다.
- **≤ 0.732 → 닫음.**
- 참고: 출력이 Av734p20과 같은 꼴이라 LB 차는 주로 V1 창이 길어져서 나옵니다(장부 nominal ΔBA 대리 +0.001 ~ +0.002, 추정). 한 번 제출의 잡음 SD는 약 0.002 ~ 0.004입니다(v21-H14 design의 참고값).

## 3. 커밋 실행 · 확인 (COMPLETE 뒤, push 전에 고정)
- expq `kaggle_kernel`(`req/av734tp.json`), T4×2, timeout_h 1.0, FAST_COMMIT 짧은 경로(Av734p20 실측 5분 18초). 10분 넘게 QUEUED이면 S1에게 status를 보냅니다(지우기 · 새 슬러그는 S1).
- 로그에서 확인할 것:
  - (1) pool assert 줄 `rows: [245586] (v20 = 245,586)`(done_marker)
  - (2) `inputs checked: 37 absent: [] | models missing: []`
  - (3) `TRPRE env check:` 줄에서 match가 q14v5 · q8v5 모두 True. False면 제출해도 점수는 같지만 시간을 못 아낀다고 S1에게 알립니다.
  - (4) `variant-proof.json`, `submission.parquet`
- 제출 요청서: `req/submit_av734tp.json`(expq.validate 0, s1_decision true, kernel_version 1). 제출은 S1이 냅니다.
