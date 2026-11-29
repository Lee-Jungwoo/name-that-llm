# S3 "v11 실험 H12" 스펙: Dual-DeBERTa (v10 + H4 DeBERTa OOF 평균)

너는 S3 "v11 실험 H12"다. 상위는 S2 "실험 설계 H12"(dispatch ctx_f3c09eecf1d0)다.
저장소: `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃). ORCA = `/home/ubuntu/.orca/cli/bin/orca`.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 'expq 요청 (CPU·Kaggle)', 'S3의 큐 반영 확인', '저장소 규칙', '보고 규칙' 절.
2. `ORCA skills get orchestration`.
3. 설계: `analysis_v11/H12_dual_deb/design.md` (커밋 cce9a6c). 이 설계대로만 한다. 판정 기준(4장)은 S2가 쓴다. 너는 판정하지 않고 숫자를 낸다.
4. 참고: `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`, 그 결과 `analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log`.

## 할 일 (1단계: OOF 평가, CPU만)
1. `analysis_v11/H12_dual_deb/h12_eval.py`를 쓴다.
   - `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`는 **import만 하고 고치지 않는다.** `sys.path`에 그 폴더를 넣고, `sys.argv = ["h4_eval.py"]`(기본 경로로 H4·C0 모두 읽음)로 둔 뒤 `import h4_eval as H`. 이때 BASE·H4·C0 평가가 돌고 로그 앞쪽에 찍힌다(재현 점검).
   - 섞는 방법(설계 3.1절): 모델마다 `T_m = H.best_t(logits_m)`, `L_m = H.lsm(logits_m, T_m)`, 구성원 평균. 그 값을 `H.evaluate(mix, verbose=False)`에 DeBERTa 로짓으로 넣는다(evaluate가 온도를 다시 맞춤).
   - 조합(설계 2장): D1 = v10 + H4(판정군), D2 = v10 + C0, D3 = H4 + C0, D4 = v10 + H4 + C0, S0 = v10 + v10(점검). 모델 로짓은 `H.DEB["BASE"]`, `H.DEB["H4"]`, `H.DEB["C0"]`.
   - 부트스트랩은 `H.paired_num`(=`H.BOOT`, 프롬프트 150개 단위 1,000회, seed 0)을 그대로 쓴다.
   - 출력(설계 3.3·4·5장):
     - 재현 점검 표: BASE M0/M1/M2/SK가 0.5765/0.6320/0.6383/0.6390(±0.0005), H4 M0/M2가 0.5972/0.6420(±0.0005), S0 M2 == BASE M2(차이 0), D1 M0 대략 0.5913(±0.002). 각 줄 '맞음/틀림'.
     - 요약 표(OOF BA): BASE, H4, C0, D1~D4 × M0, M1, M2, +Sinkhorn, M3, nested 게이트.
     - 차이 표: [X − BASE] (X = H4, C0, D1~D4) 와 [D1 − H4] 각각 M0, M1, M2, SK, M3, gate_nested의 점 추정 [95% 구간] P(Δ>0).
     - fold별 M2 BA (BASE, H4, C0, D1~D4)와 fold별 Δ(D1 − BASE), 양수 fold 수.
     - "== 판정 입력 (설계 4장, 판정은 S2)" 줄: Δ_M2(D1−BASE), P, 양수 fold 수, Δ_M2(D1−H4), P.
     - 진단(설계 5장): DeBERTa 자리 온도(섞기 전 T_m, 섞은 뒤 다시 맞춘 T), DeBERTa끼리 1순위 불일치율(v10–H4, v10–C0, H4–C0), LoRA(v9)와 1순위 다른 비율·둘 중 하나라도 맞힘(D1~D4), 게이트 뒤 예측이 바뀐 지문 수와 고침·망침(D1 vs BASE, D1 vs H4).
     - 마지막 줄 `== H12 평가 끝 == [분]`.
   - 스크립트는 `.venv/bin/python -I`로 돌 수 있어야 한다(`-I`는 스크립트 폴더를 sys.path에 넣지 않으니 경로는 코드에서 넣는다).
2. 실행 래퍼 `analysis_v11/H12_dual_deb/run_h12.sh` (`set -e`, 로그 끝에 끝 표시가 나오게).
3. expq `cpu`로 낸다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>`. 필드: `title` "v11 H12 Dual-DeBERTa 평가", `requester_name` "v11 실험 H12", **`requester_dispatch`는 네 dispatch id**, `kind` cpu, `cmd` "bash analysis_v11/H12_dual_deb/run_h12.sh", `log` "analysis_v11/H12_dual_deb/logs/h12_eval.log", `est_mem_gb` 3, `est_cores` 1, `outputs` [로그], `done_marker` "== H12 평가 끝 ==", `fail_marker` "Traceback", `timeout_h` 1. 요청 JSON은 `analysis_v11/H12_dual_deb/` 또는 scratchpad에 둔다. 작업 id를 기록한다.
4. PROTOCOL 'S3의 큐 반영 확인' 절대로 직접 확인한다(작업 id 줄, ps, 로그 크기, 끝 표시, Traceback 없음). 기다릴 때는 백그라운드 명령을 쓴다. orca 메일 폴링 금지.
5. 자기 파일만 커밋·푸시한다: h12_eval.py, run_h12.sh, logs/h12_eval.log, 요청 JSON(저장소 안에 뒀다면). `git add <경로>` 뒤 `git commit -F <파일> -- <경로들>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`. `git add -A`·`stash`·`reset` 금지. 다른 가설 폴더의 파일은 건드리지 않는다. `out/`은 커밋하지 않는다.

## 보고 (1단계 끝)
`worker_done`이 아니라 `ORCA orchestration send --type status`(--to 생략)로 S2에 보낸다. 본문(한국어): 재현 점검 결과, 판정 입력 줄 그대로, 요약 표·차이 표 핵심(M2), 커밋 해시, 로그 경로. 숫자는 로그에서 그대로. 그다음 턴을 끝내고 S2의 지시를 기다린다. 2단계가 필요한지는 S2가 판정 뒤 알린다.

## 2단계 (S2가 "채택"을 알릴 때만)
설계 7장: H4 커널이 끝난 뒤 그 커널을 바탕으로 `name_that_llm_v11_H12.ipynb`과 `analysis_v11/H12_dual_deb/kernel/`(비공개, `"is_private": true`)을 만든다. DeBERTa v10 + H4 두 개 추론, test 쪽 섞기는 3.1절과 같고 온도는 OOF 값 상수. 커널 로그에 D1 게이트 뒤 OOF BA를 찍게 해 로컬과 ±0.0005로 맞는지 볼 수 있게 한다. **커널 준비까지만, 실행·제출은 하지 않는다**(S1이 정함). S2가 기각·보류를 알리면 2단계 없이 `worker_done`으로 끝낸다.

## 규칙
- 하위 에이전트(Agent 도구)·helper worker를 쓰지 않는다. Colab·GPU는 쓰지 않는다(필요 없음).
- 막히면 `ORCA orchestration send --type escalation`, 질문은 `ORCA orchestration ask`.
- 사용자 승인 필요: 이 구조가 만들지 않은 기존 파일 삭제·통째 덮어쓰기뿐. 그럴 일이 생기면 S2에 ask.
