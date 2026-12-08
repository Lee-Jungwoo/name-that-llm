# R31 자리표: 12-09 23:00 ~ 12-10 01:00 KST, S1이 칠 명령 (v18-H6c)

근거: spec_v19 R31·R32, S8 반성 12회 4.1, H6 design 10.3·10.5, 메모 public-open-1210-steps.
모든 명령은 저장소 루트에서 칩니다. `S=analysis_v18/H6_public/r31_queue.sh`, `Q=".venv/bin/python tools/exp_queue/expq.py"`.

**알아 둘 것**
- expq는 GPU 커널을 **한 번에 하나만** push합니다. Kaggle에서 지운 커널의 expq 작업이 running으로 남으면 A가 막힙니다. 그래서 `clean --yes`는 그 expq 작업도 함께 cancel합니다.
- 해제 패치 뒤 데몬 재시작은 됐습니다(데몬 시작 12-08 06:33:51, 패치 커밋 94fa54c 06:33:07). 00:00 전에는 출처 가드가 A·A2·A3를 거절합니다(`logs/r31_make_a23.log`).
- R32: **00:00 KST의 A는 12-09 UTC 하루 몫**입니다(그 하루는 12-10 09:00 KST에 끝남). 같은 하루에는 기대 < +0.005인 카드를 내지 않습니다. 하루 3회 중 1~2회는 팀원 몫으로 남깁니다.

## 12-09 23:00 정리
1. `bash $S clean` → 목록만 봅니다(QUEUED·RUNNING, 'ntl-' 밖은 "건드리지 않음").
2. `bash $S clean --yes` → 'ntl-'만 지우고, 그 커널을 보던 expq 작업을 cancel합니다. 지우기 전 목록은 `logs/r31_clean_*.log`에 남습니다.
   - R32: v19-H1(`ntl-v19-h1-s`)이 아직 안 끝났으면 여기서 지워집니다.
3. `$Q status | grep -E 'running|queued'`로 expq에 Kaggle 작업이 남지 않았는지 봅니다.

## 23:30 탐침
4. `bash $S probe` → `ntl-r31-probe-<MMDD-HHMM>`(입력 0, T4)을 expq에 냅니다. timeout_h는 0.4라 늦어도 23:54에 expq GPU 자리가 빕니다.
5. 몇 분 뒤 `.venv/bin/kaggle kernels status blkbeansoymilk/ntl-r31-probe-<시각>`을 봅니다. COMPLETE면 대기열이 정상입니다.
   - **23:55에도 QUEUED면** `bash $S clean --only ntl-r31-probe --yes`로 지웁니다(Kaggle 세션과 expq 자리를 비움). 이때는 A가 막힐 수 있다고 보고 6번부터 A2 갈래를 빨리 씁니다.

## 12-10 00:00 A
6. `.venv/bin/python analysis_v18/H6_public/at_open_check.py` → `== AT OPEN: A GO … ==`를 확인합니다(NO-GO면 design 5장: A′, 그다음 C).
7. `$Q submit --file analysis_v18/H6_public/req/commit_A.json`
8. `bash $S watch A` (20분, 60초마다 봄. **스스로 내지 않습니다**)
   - **RUNNING** → 9번으로 갑니다.
   - **20분 QUEUED** → 화면에 "A2를 내라" 한 줄과 명령 셋이 나옵니다:
     `$Q cancel v18_h6_a_commit` → `$Q submit --file analysis_v18/H6_public/req/commit_A2.json` → `bash $S watch A A2`
     - Kaggle의 A는 QUEUED 그대로 두고 A2와 나란히 둡니다. **먼저 RUNNING이 되는 쪽을 씁니다.** 진 쪽은 화면에 나오는 `clean --only <슬러그> --yes`로 지웁니다(GPU 세션 2개 한도).
     - A가 이기면 expq는 A를 보고 있지 않습니다. 끝나면 `.venv/bin/kaggle kernels output blkbeansoymilk/ntl-v18-h6-a -p out/v18/H6/kernel_out_A`로 받고, 로그에서 `== H6 KERNEL DONE ==`을 확인합니다.
     - A2도 20분 QUEUED면 같은 방식으로 A3(`commit_A3.json`, `ntl-v18-h6-a3-s`)를 냅니다. A3까지 막히면 S1이 정합니다.
   - A2·A3는 A와 노트북 바이트까지 같습니다(sha256 `3f2917ce…e433`). kernel-metadata의 id·title만 다르고 docker_image는 없습니다.

## A RUNNING 뒤 (00:20 ~ 01:00)
9. `$Q submit --file analysis_v18/H6b_v17reader/req/b0_two.json` (CPU, B0 두 판) → `analysis_v18/H6b_v17reader/result.md` 4장으로 판정합니다.
10. **B′(`analysis_v18/H6b_v17reader/req/commit_Bp.json`)는 A가 RUNNING이 된 뒤에만 냅니다**(B0에서 Δ_V17 > Δ_H11, Δ_V17 > 0일 때. 아니면 B 또는 둘 다 안 냄. design 10.4).
    - B′는 GPU라 expq에서 A(또는 A2) 다음 차례를 기다렸다 push됩니다.
11. A 커밋 실행이 끝나면(`== H6 KERNEL DONE ==`, submission 3행) 그날 남은 제출 횟수를 보고 제출합니다(T2, design 7장 띠).
12. C″(`analysis_v18/H6b_v17reader/req/commit_Cpp.json`, 대체 `commit_Cppw.json`)는 A LB ≥ 0.700 뒤에 냅니다. B0 규칙 1·3을 따르고, 순서는 B′ 뒤입니다.

## 파일
- `kernel_A2/`·`kernel_A3/`, `req/commit_A2.json`·`commit_A3.json`: `make_a23.py`가 만들었습니다(로그 `logs/r31_make_a23.log`, 모두 PASS).
- `r31_queue.sh`(→ `r31_queue.py`): 12-08 dry-run 로그는 `logs/r31_{clean,probe,watch}_1208-*_dry.log`에 있습니다.
- 실제 탐침 틀과 요청서는 `probe`가 `r31_probe/kernel_<시각>/`, `req/r31_probe_<시각>.json`에 만듭니다(dry-run 판은 `out/v18/H6/r31_dry/`).
