# v20-H4 결과: AN8 확신도 분포 가드 + calibration 온도 규칙 (R54, CPU만, GPU 0, push·업로드·제출 없음)

작성: T1 "실험 v20-H4" (task_27f82431725c, dispatch ctx_0759f74d88b5), 2026-12-10 16:2x ~ 17:0x KST. design **763cbc3** → 이 파일.
비교 기준 줄: v20 = Av20c(`ntl-v19-h3-av20c` v1, LB 0.729).

## 판정 제안: **PASS**
- (a) 공개 OOF를 "우리 것"으로 넣으면 fold 0 ~ 4 모두 **PASS**.
- (b) × 0.7 사본: 맞춤 전 **FAIL**(plain·centered 모두 m·g 넘음) → 온도 맞춤 뒤 **TEMP**(t = 1.4286 = 1/0.7).
- (c) × 1.4 사본: 맞춤 전 **FAIL** → **TEMP**(t = 0.7143 = 1/1.4).
- (d) FAIL 길(참고): 클래스 0 logit +1.0 → 온도로 못 고침 → 최종 **FAIL**.
- build_an8_ds 연결: 한 줄 넣고 끝까지 시험 PASS(TEMP 경우 BUILD OK, FAIL 경우 exit 1, 공개 json 바이트 그대로).

## 문턱 (design.md 3장 원문, 결과 뒤 고치지 않음; 12-10 17시 결과 전 S1 고침 반영)
plain(`softmax(plain × plain_scale_k)`)과 centered(`softmax((centered − prompt 묶음 평균 + bias_k) × centered_scale_k)`, A의 `native_q8.calibrate` 식) 각각:
1. 최대 확률 평균 차 `|m_ours − m_pub| ≤ 0.03`
2. 차 분위 비 `g_q,ours / g_q,pub`: **g25 ∈ [0.80, 1.25]**, g50·g75 ∈ [0.85, 1.18]
3. 클래스 평균 확률 최대 차 `max_j |c_ours[j] − c_pub[j]| ≤ 0.025`
- 결과 전 S1 고침(12-10 17시, noise_ref 근거): 처음 문턱(763cbc3)은 g25도 [0.85, 1.18], 클래스 ≤ 0.02. P0 출력 전에 고쳤고, 아래 자기 대조·끝까지 시험·noise_ref는 고친 문턱으로 다시 돌린 숫자입니다(자기 대조 숫자는 처음 문턱 때와 같고, 판정도 같음).
- 다 통과 → **PASS**(공개 calibration 그대로).
- 넘은 분포마다 scale에 곱할 온도 t 하나만 [0.5, 2.0]에서 이분 탐색(`m_ours(t) = m_pub`), 다시 잼 → 다 통과면 **TEMP**(json 사본: `models.qwen8.plain_scale`·`centered_scale`만 × t, 이름·꼴·indent 2 공개와 같음).
- 맞출 수 없거나 맞춘 뒤에도 넘으면 → **FAIL**("AN8 내지 않음, S1에 올림"). fold 0 ~ 4 중 하나라도 FAIL이면 AN8 올리지 않음.

## 자기 대조 숫자 (`logs/selftest.log`, 그대로)
```
--- (a) public fold0 as ours
plain     raw    1.0000 |  0.6845  0.6845 +0.0000 |  1.000  1.000  1.000 |   0.0000 ( 0) |  0.6259  0.6259 | ooo
centered  raw    1.0000 |  0.7137  0.7137 +0.0000 |  1.000  1.000  1.000 |   0.0000 ( 0) |  0.6926  0.6926 | ooo
== DIST_GUARD fold0 PASS (public calibration as is) ==
(fold1~4도 PASS: plain m 0.6949 / 0.6863 / 0.6777 / 0.6739, centered m 0.7285 / 0.7182 / 0.7194 / 0.7251)

--- (b) public fold0 × 0.7
plain     raw    1.0000 |  0.5661  0.6845 -0.1184 |  0.593  0.627  0.770 |   0.0040 (16) |  0.6259  0.6259 | xxo
centered  raw    1.0000 |  0.6041  0.7137 -0.1096 |  0.592  0.636  0.810 |   0.0023 (11) |  0.6926  0.6926 | xxo
plain     temp   1.4286 |  0.6845  0.6845 +0.0000 |  1.000  1.000  1.000 |   0.0000 (10) |  0.6259  0.6259 | ooo
centered  temp   1.4286 |  0.7137  0.7137 -0.0000 |  1.000  1.000  1.000 |   0.0000 (16) |  0.6926  0.6926 | ooo
== DIST_GUARD fold0 TEMP t_plain 1.4286 t_centered 1.4286 → plain_scale 1.5772, centered_scale 1.7393 ==

--- (c) public fold0 × 1.4
plain     raw    1.0000 |  0.7647  0.6845 +0.0802 |  1.531  1.364  1.100 |   0.0032 (16) |  0.6259  0.6259 | xxo
centered  raw    1.0000 |  0.7870  0.7137 +0.0733 |  1.512  1.338  1.070 |   0.0016 ( 4) |  0.6926  0.6926 | xxo
plain     temp   0.7143 |  0.6845  0.6845 +0.0000 |  1.000  1.000  1.000 |   0.0000 (10) |  0.6259  0.6259 | ooo
centered  temp   0.7143 |  0.7137  0.7137 -0.0000 |  1.000  1.000  1.000 |   0.0000 (16) |  0.6926  0.6926 | ooo
== DIST_GUARD fold0 TEMP t_plain 0.7143 t_centered 0.7143 → plain_scale 0.7886, centered_scale 0.8697 ==

--- (d) public fold0 class0 +1.0
plain     raw    1.0000 |  0.6903  0.6845 +0.0059 |  1.161  1.004  0.991 |   0.0469 ( 0) |  0.6222  0.6259 | oox
centered  raw    1.0000 |  0.7137  0.7137 +0.0000 |  1.000  1.000  1.000 |   0.0000 (14) |  0.6926  0.6926 | ooo
plain     temp   0.9799 |  0.6845  0.6845 -0.0000 |  1.131  0.980  0.980 |   0.0465 ( 0) |  0.6222  0.6259 | oox
== DIST_GUARD fold0 FAIL (AN8 내지 않음, S1에 올림) t_plain 0.9799073243727991 t_centered 1.0 ==

(a) public fold0..4 PASS: OK
(b) ×0.7 raw FAIL → TEMP: OK
(c) ×1.4 raw FAIL → TEMP: OK
(d) class shift → FAIL (reference): OK
TEMP json: changed keys ['plain_scale', 'centered_scale'], rest identical True
== SELFTEST PASS ((a)(b)(c) ok, (d) FAIL as expected) ==
```
- 표 열: 분포 · 단계 · t | m 우리 · m 공개 · Δm | g25/50/75 비 | 클래스 평균 최대 차(클래스) | 단독 BA 우리 · 공개(참고) | 문턱 m·g·c 통과(o/x).
- (d)에서 centered가 그대로인 것은 맞는 동작입니다. 한 클래스에 같은 값을 더하면 prompt 묶음 평균을 빼는 단계에서 지워집니다(A의 centered 식 그대로).
- (e) 꼴 점검(판정 아님): H2 K0 nq8probe는 logit을 저장하지 않았습니다(`probe.json`에 parity 통계만). 대신 같은 24행의 공개 `fold0/numeric_probes.npz` plain(K0 parity 기준값)을 넣었습니다. `probe rows in fold0 validation: 24/24; plain maxabs vs oof_reference 0.0000` → 24행 입력도 돕니다(공개 OOF와 값이 같아 m·g·c 모두 같음).

## 공개 centered bias (`extract_pub_bias.py`, `logs/extract_pub_bias.log`)
- 공개 OOF에는 centered head bias가 없습니다. A의 centered 식은 bias를 다시 더하므로, 공개 fold 가중치 5개(0.90 GB)를 받아 sha256을 공개 manifest와 맞춘 뒤(5/5) `centered.bias`(F32, 18)만 `pub_centered_bias.npz`로 남겼습니다.
- 값은 작습니다(fold마다 −0.0097 ~ +0.0115). 우리 쪽 bias는 nq8train.py가 `oof_fold{k}.npz['centered_bias']`로 이미 저장합니다.

## build_an8_ds 연결 (할 일 3)
- **diff**(H3 `build_an8_ds.py`, 한 줄):
  ```diff
  @@ -70,6 +70,7 @@ def main():
       print(f'swapped folds (bytes differ from public): {swapped}')
       if verdict != 'PASS':
           sys.exit(1)
  +    if not __import__('runpy').run_path(str(ROOT / 'analysis_v20/H4_distguard/dist_guard.py'))['an8_hook'](PUB, tgt, src, a.simulate): sys.exit(1)  # v20-H4 R54 분포 가드(fold 0~4, TEMP면 calibration 사본)
       if not a.upload:
           print('== BUILD OK (not uploaded) ==')
           return
  ```
- **순서**: 조립(공개 작은 파일 하드 링크 + 우리 fold 가중치) → check_swap → **dist_guard fold 0 ~ 4** → TEMP fold는 조립 폴더 `calibration/fold{k}.json`의 하드 링크를 먼저 끊고(공개 파일 보호) TEMP 사본을 씀 → **check_swap 다시**(A assert, PASS여야 함) → `--upload`.
- 우리 OOF 위치: `src[k]`(= `…/nq8/fold{k}/trainables.safetensors`) 두 단계 위 `…/nq8/oof_fold{k}.npz`(nq8train.py fold 모드 출력 그대로). 없으면 그 fold FAIL → 올리지 않음.
  → **P0·fold 1~4 커널 출력을 받을 때 `oof_fold{k}.npz`를 함께 받아야 합니다.**
- `--simulate`는 공개 OOF를 우리 것으로 넣어 경로만 시험합니다(PASS). 지금은 공개 fold 가중치를 지워서 `--simulate`를 돌리려면 `out/v20/H3/dl_native.sh`가 먼저 필요합니다.
- 끝까지 시험(`test_hook.py`, `logs/test_hook.log`): 가짜 fold 가중치(공개 config로 셈한 524키 꼴, 값 0) + 변형 OOF로 `build_an8_ds.py`를 실제로 돌렸습니다(올리지 않음).
  - TEMP 경우(fold1 × 0.7): `dist_guard verdicts: {0: 'PASS', 1: 'TEMP', 2: 'PASS', 3: 'PASS', 4: 'PASS'}` → `calibration fold1: plain_scale 1.5808375329161672, centered_scale 1.7607468553163872, w 0.35, A asserts ok, bytes differ` → `== CHECK_SWAP PASS (0 fails, 6 warns) ==` → `== BUILD OK (not uploaded) ==`. fold1.json nlink 1(링크 끊김), 다른 fold json = 공개 바이트.
  - FAIL 경우(fold3 클래스 0 +1.0): `== DIST_GUARD fold3 FAIL …` → `== DIST_GUARD FAIL: AN8 내지 않음, S1에 올림 ==`, exit 1.
  - 두 경우 뒤 공개 calibration 바이트 그대로(`True`). `== HOOK TEST PASS ==`.
- 한 fold만 따로 볼 때(P0 결과가 오면): `.venv/bin/python analysis_v20/H4_distguard/dist_guard.py --fold 0 --ours out/v20/H2/nq8f0_out/nq8/oof_fold0.npz [--write-calib DIR]`. exit 0 = PASS/TEMP, 1 = FAIL.

## 참고: 문턱이 잡음에 비해 얼마나 빡빡한가 (`noise_ref.py`, `logs/noise_ref.log`, 판정 아님·문턱 안 고침)
- 공개 fold OOF를 prompt 묶음 단위로 bootstrap(200회)해 원본과 견줬습니다.
  - 처음 문턱에서 넘는 비율: plain 14 ~ 30/200, centered 8 ~ 29/200. 대부분 **g25 비**(2.5 ~ 97.5% 0.83 ~ 1.24)와 fold 2 plain 클래스 평균(p95 0.0209)에서 넘었습니다.
  - → S1이 결과 전에 g25 [0.80, 1.25], 클래스 ≤ 0.025로 고침. **고친 문턱에서 넘는 비율: plain 3 / 6 / 14 / 6 / 3, centered 4 / 5 / 5 / 1 / 4 (fold 0 ~ 4, /200).** 남은 것은 주로 fold 2 plain입니다.
  - |Δm| p95는 0.014 ~ 0.021로 0.03 안입니다.
- 가드는 같은 행을 짝지어 비교하므로, 이 bootstrap(행을 다시 뽑음)보다 실제 잡음은 작습니다(추정).
- 그래도 다시 학습한 판은 행마다 gap이 흔들립니다. 공개 g25가 0.17 ~ 0.26으로 작으므로, **AN8이 성능은 좋은데 g25 비나 클래스 평균 때문에 FAIL할 위험**이 있었습니다(추정). 고친 문턱으로 줄었지만 0은 아닙니다(온도는 m만 맞추므로 g·c는 못 고칠 수 있음).
- 그런 FAIL은 규칙대로 "AN8 내지 않음, S1에 올림"입니다. 문턱을 바꿀지는 S1 판단입니다(R55: 성능 문턱이 아니라 분포 문턱이지만, 결과 전 고정으로 다룸).

## 판정 입력
판정 입력: (고친 문턱 g25 0.80~1.25·클래스 ≤ 0.025로 다시 돌림) 자기 대조 PASS — (a) 공개 fold 0~4 PASS(Δm 0, 비 1.000, Δc 0), (b) ×0.7 맞춤 전 FAIL(plain Δm −0.1184, g 비 0.593/0.627/0.770) → TEMP t 1.4286, (c) ×1.4 맞춤 전 FAIL(plain Δm +0.0802, g 비 1.531/1.364/1.100) → TEMP t 0.7143, (d) 클래스 shift FAIL 유지(max|Δc| 0.0469 → 0.0465), TEMP json은 두 값만 바뀜; build_an8_ds 한 줄 연결 끝까지 시험 PASS(TEMP → check_swap 다시 PASS·BUILD OK, FAIL → exit 1, 공개 json 그대로).

삭제함: `out/v20/H4/pubw/` 공개 native fold 가중치 5개 898,238,280바이트(0.90 GB, centered.bias만 뽑은 뒤 지움; 다시 받으려면 `analysis_v20/H4_distguard/dl_pub_bias.sh`). `out/v20/H4/hooktest/`(가짜 가중치 희소 파일·조립 폴더, test_hook.py 끝에서 지움). 남김: `analysis_v20/H4_distguard/pub_centered_bias.npz`(1 KB 아래).
