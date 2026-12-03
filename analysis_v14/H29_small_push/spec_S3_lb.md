# S3 "v14 실험 H29" 추가 일: 커널 준비 + LB 확인 제출 (S1 결정, 2026-12-03)

S1 결정: H29를 LB로 확인한다. 판정 문구는 '보류(C5 거짓) + S1 LB 확인'(S2가 적는다). 이 제출은 **S1이 정한 제출**이다(`"s1_decision": true`). 하루 한도 안에서 **1회만** 낸다.
보정 값은 **고정: k = 9, a = 3.0** (설계 3.3의 (k, a)_full). nested 값·다른 값은 쓰지 않는다.

## 할 일 (design.md 9장 + 아래)
1. **노트북 생성 도구** `analysis_v14/H29_small_push/make_v14_H29.py` (본보기: `analysis_v13/H1_lora4_blend/make_v13_H1.py`, `analysis_v11/H6_gamma_nc/make_v11_H6.py`; import·복사만).
   - 바탕 `name_that_llm_v11.ipynb`(고치지 않음) → `name_that_llm_v14_H29.ipynb`, `analysis_v14/H29_small_push/kernel/name-that-llm-v14-h29.ipynb`.
   - 바꾸는 것: 셀 0 머리말 한 줄, CFG에 `push_k=9, push_a=3.0`(설명 주석), 셀 30에서 `clusters` 계산 뒤·`center_by_cluster_gamma` 앞에 설계 3.1 보정 한 단계(p = softmax(test_lp), S_i = 같은 묶음 다른 지문 p 합, n_i ≤ k인 지문만 test_lp − a·S_i, 바뀐 지문 수 출력). `use_centering`이 False면 보정도 하지 않는다. 그 밖은 v11과 글자 그대로.
   - 끝에 v11 노트북과 코드 셀 줄 단위 비교를 출력(바뀐 줄만).
   - `kernel/kernel-metadata.json`: `analysis_v11/v11_final/kernel/kernel-metadata.json`을 바탕으로 id `blkbeansoymilk/name-that-llm-v14-h29`, title·code_file만 바꿈, **`"is_private": true`**, 입력 데이터셋은 v11과 같게.
2. **OOF 점검** `check_cell.py` (본보기 `analysis_v11/H6_gamma_nc/check_cell.py`): 새 노트북의 셀 30(보정 포함)·셀 32를 그대로 exec해 test_lp = 게이트 뒤 OOF G(h24lib.load_all의 G), test.text = train text로
   - m18(2,699행)과 m6·m3 seed 0(새 난수 `crc32("h29_" + 이름)`)에서 `h29lib`로 같은 (k 9, a 3)을 모든 지문에 적용한 예측과 **같음**을 확인(바뀐 지문 0).
   - 노트북 `topic_clusters`와 `fast_clusters`의 분할이 같은지.
   - 작은 test(0·1·2·3·5행)에서 셀이 죽지 않음.
   - m18·m6·m3에서 v11 경로 대비 **바뀐 지문 비율**(= test 예측 차이의 대리값)과 BA Δ를 적는다.
3. **로컬 3행 smoke**: 대회 `data/name-that-llm/test.csv`(3행)로 셀 30·32·34(제출 파일)를 exec. test_lp는 `out/v11/final_kernel_out/`에 test 로짓이 있으면 그것, 없으면 OOF G 3행을 대신 쓴다(어느 쪽인지 적는다). 기대: 묶음 크기 1이라 바뀐 지문 0, submission 3행 저장.
4. 위가 모두 맞으면 커밋(자기 파일만) 후 **expq `kaggle_kernel`**로 push·실행(`kernel_dir` `analysis_v14/H29_small_push/kernel`, `download_dir` `out/v14/H29/kernel_out`(비어 있거나 없음), timeout_h 8). 큐 반영을 PROTOCOL대로 직접 확인한다.
   - 끝나면 커널 로그에서: OOF 블렌드·게이트 값이 v11 커널과 같은지(v11 커널 로그 `out/v11/final_kernel_out/name-that-llm-v11.log`와 비교), 셀 30 출력(보정 바뀐 지문 수), submission.parquet 3행.
   - **v11 대비 test 예측 차이**: 공개 test 3행의 예측을 v11 커널 submission.parquet과 비교한 바뀐 행 수. (숨은 test는 제출 때만 돌므로 비율은 2번의 OOF 대리값으로 보고한다.)
5. **expq `kaggle_submit`** 1회: `"s1_decision": true`, competition `name-that-llm`, 커널 `blkbeansoymilk/name-that-llm-v14-h29`, 방금 버전, 파일 `submission.parquet`, 메시지 "v14-H29 v11 + small-cluster push k9 a3". 작업 id와 제출 ref를 기록한다.
6. Public LB가 나오면(`kaggle competitions submissions`로 확인, 채점 약 70~80분; 기다릴 때는 백그라운드 명령) 숫자를 그대로 `result.md` 끝 "LB 확인" 절에 적고 커밋·푸시한다.
7. `worker_done`(succeeded; 커널·제출이 실패하면 failed): 커널 버전, 커널 OOF 점검, 바뀐 지문 비율(m18·m6·m3 대리값, 3행 smoke), 제출 ref, **Public LB**(v11 0.610 대비).

## 규칙
- 원래 스펙(`spec_S3.md`)의 규칙 그대로: 자기 파일만 커밋, `out/` 커밋 안 함, 하위 에이전트 안 씀, design.md·spec 파일은 고치지 않음, 숫자는 로그 그대로.
- 제출은 1회만. 커널이 실패하거나 점검이 어긋나면 제출하지 말고 S2에 escalation.
- 너 자신의 dispatch id를 expq `requester_dispatch`에 넣는다.
