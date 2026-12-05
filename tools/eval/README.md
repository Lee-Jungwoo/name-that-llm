# tools/eval: 공용 평가 도구

가설마다 블렌드·게이트·Sinkhorn·bootstrap을 새로 쓰지 않으려고 만든 도구입니다.
v14에서는 가설 폴더마다 평가 스크립트를 따로 썼습니다(평가 스크립트 53개, 가설당 코드 중앙값 1,849줄, CPU 작업의 31%가 실패·취소).
규칙은 `out/orchestration/PROTOCOL.md` 저장소 규칙과 `out/orchestration/spec_v15.md` "세션 등급"에 있습니다.

## ntl_eval.py

후보 분기의 OOF 로짓(npz) 하나를 기준 구성에 넣었을 때의 표준 표를 냅니다. CPU 1코어, 메모리 약 0.2GB, 10초쯤 걸립니다.
그래서 expq 없이 직접 돌려도 됩니다(1GB 아래·5분 안 규칙).

```bash
# 기준 재현 점검만 (블렌드 0.6342, 게이트 뒤 0.6420, SK 0.6446)
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py
# 후보를 넷째 분기로 더하기 (몫은 lora에서 떼어 옴)
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand 이름=out/v15/H3/oof.npz:oof --mode add --w 0.2 --take lora
# 몫을 여럿 보기 (판정 값은 fold 밖에서 몫을 고른 nested 값)
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand 이름=경로.npz:키 --w 0.1,0.2,0.3
# 한 자리 교체
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand 이름=경로.npz:키 --mode replace --slot deb
# 도구 점검: v13-H1 값이 그대로 나오는지 (SK 0.6479, 고침 30 / 망침 21, 구간 −0.0022 ~ +0.0089)
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --selftest
# 게이트 뒤 X 슬롯 재분배만 (v14-H22·H51 방식. 기대: SK Δ +0.0059, 고침 37 / 망침 21)
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --xslot H22avg=out/v14/H22/s_avg/xenc_scores_avg.parquet
# 한 자리 교체 + 게이트 뒤 X 슬롯 (묶음 후보를 합쳐 잴 때)
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand 이름=경로.npz:키 --mode replace --slot lora --xslot H22avg=out/v14/H22/s_avg/xenc_scores_avg.parquet
```

| 인자 | 뜻 |
|---|---|
| `--cand 이름=경로[:키]` | 후보 npz. 키를 안 주면 `oof`, `logits` 순서로 찾음 |
| `--mode add` / `replace` | 넷째 분기로 더하기 / 한 자리 바꾸기 |
| `--w`, `--take` | add: 후보 몫(쉼표로 여럿)과 그 몫을 떼어 올 자리 |
| `--slot` | replace: 바꿀 자리 (lora, deb, ng) |
| `--gate-feat base` / `cand` | add: 회사 게이트의 입력에 후보를 넣을지. 기본 base(v13-H1과 같음) |
| `--xslot 이름=점수표.parquet[:열]` | 후보 구성의 게이트 뒤에 X 슬롯 재분배(v14-H22 방식, β 0.5, nested T)를 더함. `--cand` 없이 주면 기준 + X 슬롯만. 식은 `analysis_v14/H22_pair_xenc/h22lib.py`를 불러 씀 |
| `--xslot-missing avail` / `strict` / `error` | 짝 점수 표에 없는 짝 상대: 있는 것만 평균(기본) / 모두 있는 슬롯만 / 멈춤 |
| `--readers 이름=npz[:키],...` | **판독기 앙상블(v15-E1)**: LoRA 자리를 판독기 여럿의 log 확률(각자 OOF NLL 최소 온도, 기존 lora 자리와 같은 공간)의 가중 평균(다시 정규화)으로 교체. 0.1 격자(합 1, 0 포함) 전부 + 같은 가중(1/k)을 보고, 판정 입력은 fold 밖에서 고른 nested 값. 첫 판독기를 4B v9(`analysis_v10/oof_v10.npz:lora_logits`)로 두면 격자의 (1, 0, …)이 기준. `--cand`·`--cand2`와는 같이 안 씀, `--xslot`과는 같이 씀 |
| `--readers-gate mix` / `first` | 회사 게이트 특화 LR 입력의 lora 자리: 섞은 값(기본) / 첫 판독기(`--mode add --gate-feat base`와 같은 식. 4B + 8B 둘이면 w_add = 0.6 · w′_8B에서 더하기와 같은 SK 예측) |
| `--readers-w 0.5/0.5`, `--readers-step` | 가중 하나만 고정 / 격자 단위(기본 0.1) |
| `--cand2 이름=npz[:키]`, `--w2`, `--take2` | 둘째 후보를 넷째 분기로 더함. 첫째 후보가 교체(`--mode replace`)일 때만. `--w2`가 여럿이면 몫 0(첫째 후보만)을 포함해 nested로 고름 |
| `--save 경로.npz` | 판정에 쓰는 구성(nested면 nested)의 SK 예측을 저장(sk, sk_base, y, ids, label). 구성끼리 paired 비교할 때 씀 |
| `--no-path`, `--R` | 작은 묶음 경로를 빼기, 시나리오별 반복 수(기본 20) |
| `--allow-mismatch` | 재현 점검이 어긋나도 계속. 사용자 PC처럼 다른 기계에서 그 기계의 기준 값으로 paired 비교할 때 |

### 후보 npz 형식
- 로짓 배열 (2699, 18). 라벨 순서는 `analysis_v4/oof_v4.npz`의 `labels`.
- `ids`가 있으면 기준 순서(`analysis_v10/oof_v10.npz`의 `ids`)로 맞춥니다. `y`가 있으면 기준과 같은지 확인합니다.
- 일부 fold만 학습한 P0는 그 fold 행만 넣거나(`ids` 부분집합) 없는 행을 NaN으로 둡니다. 그때 Δ는 그 행에서만 잽니다.
  회사 게이트 학습과 Sinkhorn에는 fold 밖 행의 기준 로짓을 씁니다(근사). 출력의 규칙 적용 줄에 "참고"가 붙습니다.

### 출력
1. 기준 재현 점검. 어긋나면 종료 코드 3으로 멈춥니다.
2. 후보 단독 BA(전체, fold별), 기존 세 분기와의 1순위 다름·둘 다 틀림, 기준 SK 오답 중 후보가 맞힌 수.
3. 블렌드·게이트 뒤·SK의 값과 Δ, 프롬프트 150개 paired bootstrap 1,000회 95% 구간, P(Δ > 0), 고침·망침, f,
   OOF에서 가릴 수 있는 최소 이득, LB 차이의 예상 SD와 채택 띠(+2 SD).
4. 작은 묶음 경로: 프롬프트당 3·2·1개 표본(`analysis_v11/H6_gamma_nc/sim_h6.py`의 m3·m2·m1과 같은 난수 규칙)에
   test 후처리(묶음 G2 중심화 → 200행 이상이면 Sinkhorn)를 적용한 Δ의 평균.
5. **판정 입력** 줄. 판정은 S1이 합니다. 끝 줄은 `### NTL_EVAL 끝`, 실패하면 `### NTL_EVAL 실패`.

### 알아 둘 것
- **몫을 여럿 본 nested 구성의 작은 묶음 경로**는 fold마다 그 fold가 고른 몫의 게이트 뒤 G를 이어 붙인 한 장의 G로 계산합니다(한 묶음 안에 몫이 다른 행이 섞일 수 있음).
  `--xslot`과 몫 여럿을 함께 쓰면 몫 0은 "기준(또는 첫째 후보) + X 슬롯"입니다.
- **`--xslot`의 짝 점수 표는 V11의 게이트 뒤 G에서 필요한 순서쌍만 담고 있습니다.** 교체·추가와 함께 쓰면 X 슬롯이 달라져 표에 없는 짝이 생깁니다
  (H12 LoRA 교체에서 544개 중 92개). 그때 값은 근사이고 출력에 "※ 표에 없는 짝" 줄이 붙습니다. 정확한 값은 교차 인코더 순전파가 필요합니다.
  X 슬롯과 온도 T는 그 구성의 게이트 뒤 G로 다시 정합니다. 작은 묶음 경로에서는 표본마다 그 표본의 묶음에서 짝 상대를 다시 정합니다(m1은 X 슬롯 없음).
- 기준은 v11 OOF입니다(v15는 test 추론만 달라 OOF가 같음). 기준 구성이 바뀌면 `Base`의 입력 경로와 `REF` 값을 고치고 `--selftest` 기대값도 새로 잡습니다.
- **작은 묶음 경로는 아직 LB로 교정되지 않았습니다.** v13-H1은 이 경로가 +0.0043 [+0.0010, +0.0080]인데 LB는 −0.005(예상 SD 0.0034의 −1.5배, 띠 안)였습니다.
  경로 Δ > 0은 LB 제출의 필요 조건으로만 쓰고, LB 이득의 예측값으로 읽지 않습니다. 구간은 프롬프트 표본 잡음만 담습니다.
  LB에 낸 다른 구성들의 경로 값을 `analysis_v15/lb_calibration.md`에 채우는 일이 남아 있습니다.
- Public 지문 수 1,600은 공개 노트북에서 읽은 추정입니다(`out/orchestration/workflow_review_v14.md` 3.1).
- 도구에 없는 표(라벨별 recall, 쌍별 혼동, test 대리 경로 등)가 필요하면 이 폴더에 더합니다. 고친 뒤에는 `--selftest`가 그대로 통과해야 합니다.
- 대리 test 행의 두 경로 비교(프롬프트 단위 paired bootstrap)는 `proxy_boot.py`의 `paired_group_boot`를 씁니다(v14-H41 `p0b.py`의 계산을 옮긴 것, `--selftest`로 원문과 같은 값인지 확인). v15-B3k가 더했습니다.
