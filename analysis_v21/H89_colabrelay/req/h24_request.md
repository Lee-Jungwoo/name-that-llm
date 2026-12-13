# v21-H89 → H24 worker(ctx_c5e13e0d45ac) Colab 요청: 이어 하기 판독기 (세션 받으면 곧바로, 놓지 않음)

- 요청자: 실험 v21-H89 (dispatch:ctx_283f77ba366f, task_15fd88673938). design `analysis_v21/H89_colabrelay/design.md`(7092fbe).
- 종류: Colab 무료 T4(`ntl-` 세션), **H24 줄에서 다음에 받는 세션부터 이 카드**(오케스트레이터 04:44: 받은 세션을 카드 없다고 놓지 않음).
- 일: Llama-3.2-3B NF4 LoRA 18-way 판독기. Stage 1(Open Pool 표본) → B0 5 fold. 서버 장부 `out/v21/H89/state/ledger.json`에서 이어 갑니다.
- 외부 가중치: `unsloth/Llama-3.2-3B` rev `d4446454`(조각 sha256 = 공식 meta-llama, Llama 3.2 Community License). VM이 HF에서 6.4 GB를 직접 받습니다. 남이 학습한 가중치는 없습니다.

## 세션을 받으면 (명령 하나)
```sh
cd /home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm
nohup .venv/bin/python -u analysis_v21/H89_colabrelay/relay_h89.py <세션 이름> >> out/v21/H89/relay/relay.log 2>&1 &
```
- relay가 올리기(코드 · 자료 26 MB + 서버 상태 ≤ 115 MB, VM sha256 대조), VM 스크립트 띄우기(청크 ≤ 52분 + 하드 5분), 3분마다 장부 읽기와 체크포인트 받기, 같은 VM에서 다음 청크 잇기를 모두 합니다.
- 세션은 relay가 놓지 않습니다(`colab stop` 안 함). 끝 줄을 보고 H24가 정합니다.

  | relay.log 끝 줄 | 종료 코드 | 뜻 | H24가 할 일 |
  |---|---|---|---|
  | `== H89 RELAY ALL DONE` | 0 | 5 fold 끝, `h89_oof.npz` 지음 | 세션은 다음 카드에. H89에 알림 |
  | `== H89 RELAY BUDGET` | 2 | 세션 합 8h에 닿음 | H89에 알림 |
  | `== H89 RELAY LOST` | 3 | 세션 사라짐 | 다음 세션에서 같은 명령(서버 체크포인트에서 이어 감) |
  | `== H89 RELAY FAIL` | 1 | 코드 · 환경 오류 | 다시 띄우지 말고 H89에 알림(로그 `out/v21/H89/relay/chunk*_run.log` · `_train.log`) |

- 진행은 `out/v21/H89/relay/relay.log`, 세션 시간 장부는 `out/v21/H89/relay/sessions.tsv`에 있습니다.
- 승인: Colab T4 무료 세션 합 ≤ 8h(relay가 셈), 받기 ≤ 15 GB/세션(6.4 GB), 제출 0. 팀원 [?] · `pgv4-*` 세션은 건드리지 않습니다.
- 다른 Colab 카드와 나란히 돌리지 않습니다(세션 하나 = relay 하나).
