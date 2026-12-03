"""name_that_llm_v12_H4.ipynb -> name_that_llm_v14_H14.ipynb (v14-H14: LoRA Stage 2에 같은 프롬프트 짝 대조 보조 손실)
그리고 Kaggle 실행 사본 kernel_p0/ (본 단계 kernel_a/, kernel_b/는 인자로).

설계: analysis_v14/H14_pair_supcon/design.md 3.2·3.4절. 바꾸는 것(모두 더하기, 기본값이면 v12-H4와 같은 동작):
1. CFG 새 키: lora_pair_con(False), lora_pair_lambda 0.5, lora_pair_tau 0.1, lora_pair_warmup 0.1, lora_pair_per_update 2,
   lora_pair_file, lora_pair_seed_base 14000, lora_run_folds(None), lora_skip_full(False), lora_dump_feats(False),
   그리고 군 실행에 쓰는 lora_h14_groups(None = v12-H4 실행 경로), lora_h14_stage, lora_eext_file, lora_eext_squares.
2. StyleClassifier.forward(..., return_feats=False): True면 (로짓, 머리 입력 특징 = 깊이별 LayerNorm 이어 붙임, dropout 전).
3. train_stage에 사각 묶음 흐름(3.2절): lora_pair_con이면 가중치 갱신마다 CE 마이크로 배치 2개(그대로) + 사각 묶음 2개
   (λ_t · L_con / 2로 backward, λ_t = 0.5 · min(1, step / (0.1 · n_steps)), clip은 합친 gradient). 사각 묶음 순서 rng 14000 + seed.
그리고 3.2절 끝 학습 기록·3.5절 점검·운영에 필요한 것(학습 경로는 그대로):
- Stage 2에서 군 실행(lora_h14_groups) 중이거나 lora_pair_con이면 학습 기록(H14_INFO): 시작 줄(행·스텝·warmup), 50스텝마다
  CE·L_con 이동 평균·최근 50스텝 사각 정확도·λ·fp16 overflow 수·시간, 처음·끝 50스텝 사각 정확도, 첫 epoch 배치 순서 해시(T4).
- NTL_STOP_AT(유닉스 시각, 커널 안 시간 예산): 넘으면 가중치 갱신 경계에서 멈추고 그 학습은 저장하지 않음(다시 실행하면 이어 함).
- run_h14_groups: Stage 1 가중치 md5·fold 0 BA(T2), Stage 1 E-ext 특징, 군마다 fold 학습 → 가중치·로짓·특징·E-ext·곡선·시간 저장,
  결과 파일이 있으면 건너뜀(이어 하기), 점검 T3·T4·T6·T8 출력, 끝 표시 "== H14 TRAIN DONE <단계> ==".
- 실행 셀: lora_h14_groups가 있으면 run_h14_groups, 없으면 v12-H4 경로 그대로.
머리말(셀 0)과 4장 설명(셀 17)에 v14-H14 문단을 넣습니다. 끝에 v12-H4 노트북과의 코드 셀 줄 단위 diff를 출력합니다.

Kaggle 실행 사본(analysis_v12/H4·analysis_v14/H12 make_lora_run.py의 kaggle 모드를 본뜸): n-gram 학습과 LoRA 셀 뒤의 셀은 뺍니다.
fold는 analysis_v4/oof_v4.npz의 fold(= Kaggle 커널 분할) 2,699자리를 사본에 넣습니다(T1 줄). 맨 앞 셀에서 NTL_CFG,
NTL_STOP_AT(커널 시작 + 5.5시간), 이어 하기 파일 복사(입력의 h14_*.npz, ntl_lora_v14h14_*.pt, curve_*.csv, h14_info.json).
실행 셀은 try로 감싸 실패면 "== H14 FAIL ==", 이어 할 수 있는 멈춤(NTL_STOP_AT)이면 "== H14 STOP =="를 찍습니다.

사용: .venv/bin/python analysis_v14/H14_pair_supcon/make_v14_H14.py            (노트북 + kernel_p0)
      .venv/bin/python analysis_v14/H14_pair_supcon/make_v14_H14.py kernel a    (본 단계 kernel_a, S2 "진행" 뒤)
"""
import ast, difflib, hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "name_that_llm_v12_H4.ipynb"
DST = ROOT / "name_that_llm_v14_H14.ipynb"
SRC_MD5_EXPECT = "b4db05ac08cdf62568cfab54968bb8d0"

# 군 (design 3.3·3.6절). 군 = name, Stage 2 seed, 사각 묶음 대조, fold, full, E-ext 기록
STAGES = {
    "p0": [dict(name="C0_42", seed=42, pair_con=False, folds=[0], full=False, eext=True),
           dict(name="H14_42", seed=42, pair_con=True, folds=[0], full=False, eext=True),
           dict(name="C0_43", seed=43, pair_con=False, folds=[0], full=False, eext=True),
           dict(name="H14_43", seed=43, pair_con=True, folds=[0], full=False, eext=True)],
    "a": [dict(name="C0_42", seed=42, pair_con=False, folds=[1, 2, 3, 4], full=False, eext=False),
          dict(name="H14_42", seed=42, pair_con=True, folds=[1, 2, 3, 4], full=True, eext=False)],
    "b": [dict(name="H14_43", seed=43, pair_con=True, folds=[1, 2, 3, 4], full=False, eext=False)],
}
KERNEL_BASE = {"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": False, "lora_test": "folds",
               "lora_dump_feats": True, "lora_skip_full": True, "lora_run_folds": [0]}
META_REF = ROOT / "analysis_v12/H4_lora_seed_avg/kernel_train/kernel-metadata.json"
DATASETS = ["blkbeansoymilk/ntl-lora-weights-v9-fullpool", "blkbeansoymilk/ntl-v14h14-pairs"]
BUDGET_H = 5.5


def get(cells, i):
    return "".join(cells[i]["source"])


def put(cells, i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(cells, i, old, new, count=1):
    s = get(cells, i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(cells, i, s.replace(old, new))


# ---------------------------------------------------------------- 노트북
HEADER = """> **v14-H14 학습 노트북 · v12-H4 + LoRA Stage 2에 같은 프롬프트 짝 대조 보조 손실** · 학습 전
>
> v12-H4 노트북에서 LoRA Stage 2에 **사각 묶음 지도 대조 손실**을 더할 수 있게 한 학습용 노트북입니다(`analysis_v14/H14_pair_supcon/design.md`). 사각 묶음은 같은 종류(fable·glm-5.3, fable·flash, glm-5.3·flash, gemini-3.7·3.8)의 두 프롬프트 × 두 라벨 지문 4개입니다. 같은 라벨·다른 프롬프트 특징을 당기고, 같은 프롬프트·다른 라벨 특징을 밀어냅니다.
>
> - `lora_pair_con`이 False(기본)면 v12-H4와 같게 돕니다.
> - v9 Stage 1 가중치(`ntl_lora_v9_stage1.pt`)에서 Stage 2만 다시 합니다. 군은 C0_s(CE만)와 H14_s(CE + λ·L_con), s = 42, 43입니다.
> - `lora_h14_groups`를 주면 군 목록을 차례로 학습하고, 군·fold마다 가중치·로짓·특징을 저장합니다.
> - 노트북을 만든 스크립트는 `analysis_v14/H14_pair_supcon/make_v14_H14.py`입니다.

아래는 v12-H4 노트북의 머리말입니다.

"""

SEC4 = """### v14-H14: 같은 프롬프트 짝 대조 보조 손실

Stage 2의 가중치 갱신마다 CE 마이크로 배치 2개(그대로)에 사각 묶음 2개를 더할 수 있게 했습니다.

| 설정 | 뜻 | 기본값 |
|---|---|---|
| `lora_pair_con` | 사각 묶음 대조 손실을 켭니다 | False |
| `lora_pair_lambda`, `lora_pair_tau`, `lora_pair_warmup` | λ, 온도 τ, λ를 0에서 올리는 스텝 비율 | 0.5, 0.1, 0.1 |
| `lora_pair_per_update` | 갱신당 사각 묶음 수 | 2 |
| `lora_pair_file`, `lora_pair_seed_base` | 짝 학습 행 parquet, 사각 묶음 순서 rng = `default_rng(seed_base + lora_stage2_seed)` | `pairs_train.parquet`, 14000 |
| `lora_run_folds`, `lora_skip_full` | 돌릴 fold, full 학습을 건너뜀 | None(전부), False |
| `lora_dump_feats` | fold 검증 행(과 E-ext)의 특징을 float16으로 저장 | False |
| `lora_h14_groups` | 군 목록 `[{"name", "seed", "pair_con", "folds", "full", "eext"}]` | None (v12-H4 경로) |

- 특징 f(x)는 머리에 들어가는 값 그대로입니다(깊이별 평균 풀링 → LayerNorm → 이어 붙임, dropout 전). 투영 머리는 없습니다.
- 손실: u = f / ‖f‖, 앵커마다 양성 = 같은 라벨·다른 프롬프트, 후보 = 나머지 3개. L_con = 4개 앵커 평균 −log(exp(c_pos/τ) / Σ exp(c_o/τ)).
- 사각 묶음은 λ_t · L_con / 2로 backward하고, clip 1.0은 CE와 합친 gradient에 겁니다. 짝 행에는 CE를 걸지 않습니다.
- 환경 변수 `NTL_STOP_AT`(유닉스 시각)을 넘으면 가중치 갱신 경계에서 멈추고 그 학습은 저장하지 않습니다. 다시 실행하면 이어 합니다.

"""

CFG_KEYS = """    lora_pair_con=False,         # v14-H14: Stage 2에 같은 프롬프트 짝 대조 보조 손실(사각 묶음 지도 대조). False면 v12-H4와 같음
    lora_pair_lambda=0.5, lora_pair_tau=0.1, lora_pair_warmup=0.1,  # v14-H14: λ, 온도 τ, λ를 0에서 올리는 스텝 비율(처음 10%)
    lora_pair_per_update=2,      # v14-H14: 가중치 갱신당 사각 묶음 수 (CE 마이크로 배치 grad_accum개와 함께)
    lora_pair_file="pairs_train.parquet",  # v14-H14: 짝 학습 행(열 kind, prompt_canon, model, text). 이름만 주면 입력 폴더에서 찾음
    lora_pair_seed_base=14000,   # v14-H14: 사각 묶음 순서 rng = default_rng(lora_pair_seed_base + lora_stage2_seed)
    lora_run_folds=None,         # v14-H14: 군 실행에서 돌릴 fold 목록(예 [0]). None이면 5개 모두
    lora_skip_full=False,        # v14-H14: True면 군 실행에서 full 학습·test 로짓을 하지 않음 (P0)
    lora_dump_feats=False,       # v14-H14: True면 fold 검증 행과 E-ext의 특징(머리 입력)을 float16으로 저장
    lora_h14_groups=None,        # v14-H14: 군 목록 [{"name", "seed", "pair_con", "folds", "full", "eext"}]. None이면 v12-H4 실행 경로
    lora_h14_stage="p0",         # v14-H14: 끝 표시 "== H14 TRAIN DONE <단계> ==" 의 단계 이름 (p0, a, b)
    lora_eext_file="pairs_heldout.parquet", lora_eext_squares="eext_squares.json",  # v14-H14: E-ext(보류 프롬프트 짝 행)와 고정 사각 묶음
"""

FORWARD_OLD = """    def forward(self, input_ids, attention_mask, pool_mask):
"""
FORWARD_NEW = """    def forward(self, input_ids, attention_mask, pool_mask, return_feats=False):
"""
RETURN_OLD = """        return self.head(self.drop(torch.cat(feats, dim=-1)))
"""
RETURN_NEW = """        if return_feats:  # v14-H14: (로짓, 머리 입력 특징 = 깊이별 LayerNorm 이어 붙임, dropout 전)
            feat = torch.cat(feats, dim=-1)
            return self.head(self.drop(feat)), feat
        return self.head(self.drop(torch.cat(feats, dim=-1)))
"""

SETUP_OLD = """              f"{batch_order_hash(make_batches(lengths, CFG['batch_size'], True, seed=batch_seed))}", flush=True)
    model.train()
    optim.zero_grad(set_to_none=True)
"""
SETUP_NEW = r"""              f"{batch_order_hash(make_batches(lengths, CFG['batch_size'], True, seed=batch_seed))}", flush=True)
    h14 = H14_INFO.setdefault(name, {}) if name.startswith("stage2") and (CFG["lora_h14_groups"] or CFG["lora_pair_con"]) else None  # v14-H14: 학습 기록
    use_pairs = bool(CFG["lora_pair_con"]) and name.startswith("stage2")  # v14-H14: 사각 묶음 대조 보조 손실 (False면 v12-H4와 같은 경로)
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf")) if h14 is not None else float("inf")
    con_running, win = 0.0, [0, 0]
    if use_pairs:
        sq_sched, sq_ids, sq_starts, sq_meta = pair_square_schedule(tok, n_steps, batch_seed)
    if h14 is not None:
        h14.clear()
        h14.update(rows=len(texts), n_steps=n_steps, warmup=warmup, pair_con=use_pairs, seed=batch_seed, status="run", steps_done=0,
                   batch_hash=batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=batch_seed)), skipped=0, squares=0,
                   sq_correct=0, sq_anchors=0, con_skipped=0, overflow=0, curve=[], sq_per_step=[], sq_meta=sq_meta if use_pairs else None)
        print(f"[{name}] 행 {len(texts):,}개 | 스텝 {n_steps} | warmup {warmup} | 배치 {CFG['batch_size']} x 누적 {accum} | 사각 묶음 대조 {use_pairs}"
              + (f" (λ {CFG['lora_pair_lambda']}, τ {CFG['lora_pair_tau']}, 램프 {CFG['lora_pair_warmup']:.0%}, 갱신당 {CFG['lora_pair_per_update']}개)"
                 if use_pairs else ""), flush=True)
    model.train()
    optim.zero_grad(set_to_none=True)
"""

BUDGET_OLD = """            if time.time() - start > budget_h * 3600:
                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                model.eval()
                return
"""
BUDGET_NEW = """            if time.time() - start > budget_h * 3600:
                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                if h14 is not None:  # v14-H14
                    h14.update(status="budget", steps_done=step, skipped=skipped, minutes=round((time.time() - start) / 60, 2))
                model.eval()
                return
            if time.time() > stop_at and bi % accum == 0:  # v14-H14: 커널 시간 예산(NTL_STOP_AT). 가중치 갱신 경계에서 멈추고 이 학습은 저장하지 않음
                print(f"[{name}] NTL_STOP_AT 도달, {step}/{n_steps} 스텝에서 멈춤", flush=True)
                h14.update(status="stop", steps_done=step, skipped=skipped)
                model.eval()
                return
"""

UPDATE_OLD = """            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
"""
UPDATE_NEW = r"""            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            if use_pairs:  # v14-H14: 같은 갱신에 사각 묶음 lora_pair_per_update개. λ_t · L_con / 개수로 backward (CE gradient와 합침)
                lam = CFG["lora_pair_lambda"] * min(1.0, step / (CFG["lora_pair_warmup"] * n_steps))
                step_cor, step_anc = 0, 0
                for sq in sq_sched[step]:
                    ids_q, mask_q, pool_q = collate(sq_ids, sq_starts, sq, tok.pad_token_id, device)
                    l_con, n_cor = pair_con_loss(model(ids_q, mask_q, pool_q, return_feats=True)[1], CFG["lora_pair_tau"])
                    if torch.isfinite(l_con):
                        scaler.scale(lam * l_con / len(sq_sched[step])).backward()
                        con_running = 0.98 * con_running + 0.02 * l_con.item() if con_running else l_con.item()
                        h14["squares"] += 1
                        step_cor, step_anc = step_cor + n_cor, step_anc + 4
                    else:
                        h14["con_skipped"] += 1
                h14["sq_correct"] += step_cor
                h14["sq_anchors"] += step_anc
                h14["sq_per_step"].append([step_cor, step_anc])
                win = [win[0] + step_cor, win[1] + step_anc]
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scale0 = scaler.get_scale() if h14 is not None else None
            scaler.step(optim)
            scaler.update()
            if h14 is not None and scaler.get_scale() < scale0:  # v14-H14: fp16 overflow (이 갱신은 건너뜀)
                h14["overflow"] += 1
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
            if h14 is not None and (step % 50 == 0 or step == n_steps):  # v14-H14: 50스텝마다 학습 기록
                row = dict(step=step, ce_ema=round(float(running), 5), con_ema=round(float(con_running), 5) if use_pairs else None,
                           sq_acc_recent=round(win[0] / win[1], 4) if win[1] else None, lam=round(lam, 4) if use_pairs else None,
                           overflow=h14["overflow"], minutes=round((time.time() - start) / 60, 2))
                h14["curve"].append(row)
                win = [0, 0]
                print(f"[{name}] H14 기록 {step}/{n_steps}: CE {row['ce_ema']:.4f}"
                      + (f" | L_con {row['con_ema']:.4f} | 사각 정확도(최근 기록 구간) {row['sq_acc_recent']} | λ {row['lam']:.3f}" if use_pairs else "")
                      + f" | overflow {row['overflow']} | {row['minutes']:.1f}분", flush=True)
"""

DONE_OLD = """    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, {(time.time() - start) / 60:.1f}분")
    model.eval()
"""
DONE_NEW = """    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, {(time.time() - start) / 60:.1f}분")
    if h14 is not None:  # v14-H14
        h14.update(status="done", steps_done=step, skipped=skipped, minutes=round((time.time() - start) / 60, 2))
        if use_pairs:
            ps = np.array(h14["sq_per_step"]).reshape(-1, 2)
            h14["sq_acc_first50"] = float(ps[:50, 0].sum() / max(1, ps[:50, 1].sum()))
            h14["sq_acc_last50"] = float(ps[-50:, 0].sum() / max(1, ps[-50:, 1].sum()))
            print(f"[{name}] 사각 묶음 {h14['squares']}개 (L_con 건너뜀 {h14['con_skipped']}회) | 학습 사각 정확도 처음 50스텝 "
                  f"{h14['sq_acc_first50']:.4f} / 끝 50스텝 {h14['sq_acc_last50']:.4f} / 전체 {h14['sq_correct'] / max(1, h14['sq_anchors']):.4f} | "
                  f"fp16 overflow {h14['overflow']}회", flush=True)
    model.eval()
"""

POOL_END_OLD = """    print(f"Stage 1 데이터 ({CFG['lora_pool_mode']}): {len(lp):,}행 | 라벨별 최소 {counts.min():,} / 최대 {counts.max():,} | "
          + ", ".join(f"{LABELS[k]} {c:,}" for k, c in enumerate(counts)))
    return lp, w
"""
H14_FUNCS = r'''

# ===== v14-H14: 같은 프롬프트 짝 대조 보조 손실 (analysis_v14/H14_pair_supcon/design.md 3.2·3.4절) =====
H14_KINDS = ["FG", "FF", "GF", "GM"]  # 사각 묶음 종류: fable·glm-5.3, fable·glm-5.3-flash, glm-5.3·glm-5.3-flash, gemini-3.7·3.8
H14_INFO = {}  # train_stage가 Stage 2 학습 기록을 남기는 곳 (단계 이름 -> dict)
PAIR_DATA = {}


def find_input_file(name):
    """v14-H14: 절대 경로면 그대로, 이름만 주면 입력 폴더에서 찾습니다."""
    return Path(name) if os.path.isabs(name) else find_optional(name)


def load_pair_data():
    """v14-H14: 짝 학습 행(lora_pair_file). 종류마다 라벨 A 행·라벨 B 행 위치. 파일은 종류 -> prompt_canon -> A, B 순서입니다."""
    if PAIR_DATA:
        return PAIR_DATA
    import hashlib
    path = find_input_file(CFG["lora_pair_file"])
    assert path is not None and Path(path).exists(), f"짝 학습 파일 {CFG['lora_pair_file']}를 찾지 못했습니다."
    d = pd.read_parquet(path, columns=["kind", "prompt_canon", "model", "text"])
    A, B = {}, {}
    for k in H14_KINDS:
        idx = np.where(d.kind.values == k)[0]
        assert len(idx) > 0 and len(idx) % 2 == 0, (k, len(idx))
        a, b = idx[0::2], idx[1::2]
        assert (d.prompt_canon.values[a] == d.prompt_canon.values[b]).all(), k
        assert len(set(d.model.values[a])) == 1 and len(set(d.model.values[b])) == 1 and d.model.values[a[0]] != d.model.values[b[0]], k
        A[k], B[k] = a, b
    PAIR_DATA.update(texts=d.text.values, A=A, B=B, md5=hashlib.md5(Path(path).read_bytes()).hexdigest(), path=str(path))
    print(f"짝 학습 행 {path} md5 {PAIR_DATA['md5']} | {len(d):,}행 | 종류별 프롬프트 "
          + ", ".join(f"{k} {len(A[k]):,} ({d.model.values[A[k][0]]} · {d.model.values[B[k][0]]})" for k in H14_KINDS), flush=True)
    return PAIR_DATA


def pair_square_schedule(tok, n_steps, seed):
    """v14-H14: 갱신마다 사각 묶음 lora_pair_per_update개의 행. rng = default_rng(lora_pair_seed_base + seed).
    갱신마다 종류를 4개 중 균등하게 고르고, 종류마다 학습 프롬프트를 섞은 목록에서 앞에서부터 두 개씩 꺼냅니다(다 쓰면 다시 섞음).
    사각 묶음 = [(p1, A), (p1, B), (p2, A), (p2, B)]. 쓰는 행만 토크나이즈하고, 위치는 그 목록 기준입니다."""
    import hashlib
    P = load_pair_data()
    rng = np.random.default_rng(CFG["lora_pair_seed_base"] + seed)
    perm = {k: rng.permutation(len(P["A"][k])) for k in H14_KINDS}
    ptr = dict.fromkeys(H14_KINDS, 0)
    sched, kinds = [], []
    for _ in range(n_steps):
        k = H14_KINDS[int(rng.integers(len(H14_KINDS)))]
        sqs = []
        for _ in range(CFG["lora_pair_per_update"]):
            if ptr[k] + 2 > len(perm[k]):
                perm[k], ptr[k] = rng.permutation(len(P["A"][k])), 0
            p1, p2 = perm[k][ptr[k]], perm[k][ptr[k] + 1]
            ptr[k] += 2
            sqs.append([int(P["A"][k][p1]), int(P["B"][k][p1]), int(P["A"][k][p2]), int(P["B"][k][p2])])
        sched.append(sqs)
        kinds.append(k)
    flat = np.asarray(sched, dtype=np.int64)
    need = np.unique(flat)
    ids_list, starts = tokenize_all(tok, P["texts"][need])
    loc = np.searchsorted(need, flat)
    sched = [[list(map(int, sq)) for sq in sqs] for sqs in loc]
    h = hashlib.md5(flat.tobytes()).hexdigest()[:12]
    meta = dict(square_hash=h, squares_by_kind={k: kinds.count(k) * CFG["lora_pair_per_update"] for k in H14_KINDS}, rows=int(len(need)))
    print(f"사각 묶음 순서: seed {CFG['lora_pair_seed_base'] + seed} | 해시 {h} | 갱신 {n_steps} x {CFG['lora_pair_per_update']}개 | "
          f"종류별 사각 묶음 {meta['squares_by_kind']} | 쓰는 짝 행 {len(need):,}개", flush=True)
    return sched, ids_list, starts, meta


def pair_con_loss(feat, tau):
    """v14-H14: 사각 묶음 하나(행 순서 (p1, A), (p1, B), (p2, A), (p2, B))의 지도 대조 손실과 맞힌 앵커 수.
    u = f / |f|, c_ab = u_a · u_b. 앵커 a마다 양성 = 같은 라벨·다른 프롬프트, 후보 = 나머지 3개.
    L = 4개 앵커 평균 -log(exp(c_a,pos / τ) / Σ_{o≠a} exp(c_a,o / τ)). 맞힘 = 최고 코사인 후보가 양성."""
    u = F.normalize(feat.float(), dim=-1)
    sim = (u @ u.t()) / tau
    sim = sim.masked_fill(torch.eye(len(u), dtype=torch.bool, device=u.device), float("-inf"))
    pos = torch.tensor([2, 3, 0, 1], device=u.device)
    return F.cross_entropy(sim, pos), int((sim.argmax(1) == pos).sum())


@torch.no_grad()
def predict_logits_feats(model, tok, device, texts):
    """v14-H14: predict_logits와 같은 순서·배치로 로짓(float32)과 머리 입력 특징(float16)을 함께 돌려줍니다."""
    model.eval()
    ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    out, feats = np.zeros((len(texts), K), dtype=np.float32), None
    for batch in make_batches(lengths, CFG["batch_size"] * 2, False):
        ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
        lg, ft = model(ids, mask, pool, return_feats=True)
        if feats is None:
            feats = np.zeros((len(texts), ft.shape[1]), dtype=np.float16)
        out[batch] = lg.float().cpu().numpy()
        feats[batch] = ft.float().cpu().numpy().astype(np.float16)
    bad = ~np.isfinite(out).all(1)
    if bad.any():
        print(f"경고: 비정상 로짓 {bad.sum()}개는 0으로 대체합니다.")
        out[bad] = 0
    return out, feats


def h14_cos_gap(feats, prompt, label):
    """v14-H14: L2 정규화 특징의 평균 cos(같은 프롬프트·다른 라벨), 평균 cos(같은 라벨·다른 프롬프트), 간격 = 앞 − 뒤."""
    prompt, label = np.asarray(prompt), np.asarray(label)  # pandas 3의 Arrow 배열도 numpy 배열로
    u = feats.astype(np.float32)
    u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
    c = u @ u.T
    sp, sl = prompt[:, None] == prompt[None, :], label[:, None] == label[None, :]
    a, b = float(c[sp & ~sl].mean()), float(c[sl & ~sp].mean())
    return a, b, a - b


def h14_square_acc(feats, squares):
    """v14-H14: 고정 사각 묶음(행 위치 4개씩)에서 앵커의 최고 코사인 후보가 양성인 비율."""
    u = feats.astype(np.float32)
    u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
    q = u[np.asarray(squares)]
    c = np.einsum("nid,njd->nij", q, q)
    c[:, np.arange(4), np.arange(4)] = -np.inf
    return float((c.argmax(2) == np.array([2, 3, 0, 1])).mean())


def load_eext():
    """v14-H14: E-ext(보류 프롬프트 짝 행) 고유 텍스트(eext_rows 순서)와 고정 사각 묶음."""
    hp, sp = find_input_file(CFG["lora_eext_file"]), find_input_file(CFG["lora_eext_squares"])
    assert hp is not None and sp is not None, f"E-ext 파일을 찾지 못했습니다: {CFG['lora_eext_file']}, {CFG['lora_eext_squares']}"
    ho = pd.read_parquet(hp, columns=["sha1", "text"]).drop_duplicates("sha1").set_index("sha1")
    sq = json.load(open(sp))
    texts = ho.loc[sq["eext_rows"], "text"].values
    print(f"E-ext {hp}: 고유 행 {len(texts):,}개, 고정 사각 묶음 {len(sq['squares'])}개", flush=True)
    return dict(texts=texts, squares=np.array([s[1:] for s in sq["squares"]], dtype=int), sha1=np.array(sq["eext_rows"]).astype("U"))


def h14_save_npz(path, **arrays):
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def h14_checks(info):
    """v14-H14: 학습 점검 T3·T4·T6·T8 (design 3.5절)."""
    print("== H14 학습 점검", flush=True)
    runs = {k: r for k, r in info.items() if isinstance(r, dict) and "n_steps" in r}
    for key, r in runs.items():
        exp_sq = r["n_steps"] * CFG["lora_pair_per_update"] if r["pair_con"] else 0
        ok = r["status"] == "done" and r["steps_done"] == r["n_steps"] and r["skipped"] == 0 and r["squares"] == exp_sq and r["con_skipped"] == 0
        print(f"T3 {key}: 스텝 {r['steps_done']}/{r['n_steps']}, 비정상 손실로 건너뜀 {r['skipped']}회, 사각 묶음 {r['squares']}개(기대 {exp_sq}), "
              f"L_con 건너뜀 {r['con_skipped']}회, fp16 overflow {r['overflow']}회, 상태 {r['status']} -> {'맞음' if ok else '틀림'}", flush=True)
    for key, r in runs.items():
        if r.get("group", "").startswith("H14_"):
            c = runs.get(key.replace("H14_", "C0_", 1))
            if c is not None:
                same = c["batch_hash"] == r["batch_hash"]
                ratio = r["train_sec"] / max(c["train_sec"], 1e-9)
                print(f"T4 {key}: 첫 epoch CE 배치 순서 해시 C0 {c['batch_hash']} / H14 {r['batch_hash']} -> {'같음' if same else '다름'}", flush=True)
                print(f"T8 {key}: 학습 시간 H14 {r['train_sec'] / 60:.1f}분 / C0 {c['train_sec'] / 60:.1f}분 = {ratio:.2f}배 (기준 ≤ 2.5) -> "
                      f"{'안' if ratio <= 2.5 else '넘음'}", flush=True)
    for key, ref, ref_name in (("C0_42_fold0", 0.5870, "V11"), ("C0_43_fold0", 0.5759, "S43")):
        r = info.get(key)
        if r and "ba" in r:
            print(f"T6 {key} LoRA BA {r['ba']:.4f} vs {ref_name} {ref:.4f} ± 0.02 -> {'안' if abs(r['ba'] - ref) <= 0.02 else '밖'}", flush=True)


def run_h14_groups(model, tok, device):
    """v14-H14: 군 목록(CFG["lora_h14_groups"])을 차례로 학습합니다. 군 = {"name", "seed", "pair_con", "folds", "full", "eext"}.
    모든 군의 Stage 2는 v9 Stage 1 가중치에서 시작합니다. 군·fold마다 가중치 ntl_lora_v14h14_<군>_fold<k>.pt, 결과 h14_<군>_fold<k>.npz
    (logits, feats, idx, ids, y, fold, E-ext 로짓·특징), 학습 곡선 curve_<군>_fold<k>.csv, 기록 h14_info.json을 남깁니다.
    결과 파일이 있으면 건너뛰고, 가중치만 있으면 불러와 예측만 합니다(이어 하기). NTL_STOP_AT을 넘으면 그 학습을 저장하지 않고 멈춥니다."""
    import hashlib
    t_all = time.time()
    groups, stage = CFG["lora_h14_groups"], CFG["lora_h14_stage"]
    info_path = WORK_DIR / "h14_info.json"
    info = json.load(open(info_path)) if info_path.exists() else {}

    def save_info():
        json.dump(info, open(str(info_path) + ".tmp", "w"), indent=1, ensure_ascii=False)
        os.replace(str(info_path) + ".tmp", info_path)

    s1 = find_optional(STAGE1_FILE)
    if s1 is None and (WORK_DIR / STAGE1_FILE).exists():
        s1 = WORK_DIR / STAGE1_FILE
    assert s1 is not None, f"v14-H14는 v9 Stage 1 가중치({STAGE1_FILE})에서 시작합니다. 입력에 없습니다."
    s1_md5 = hashlib.md5(Path(s1).read_bytes()).hexdigest()
    print(f"T2 Stage 1 가중치 {s1} md5 {s1_md5} (기대 8dc7e64718c355674cf5af37126e1fa7, 같음 {s1_md5 == '8dc7e64718c355674cf5af37126e1fa7'})", flush=True)
    load_lora(model, s1)
    stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
    eext = load_eext() if any(g.get("eext", False) for g in groups) else None
    hold, pid = cv_folds[0][1], np.asarray(train.prompt_id.astype(str).tolist())
    f1 = WORK_DIR / "h14_stage1_fold0.npz"
    if not f1.exists():
        t = time.time()
        lg, ft = predict_logits_feats(model, tok, device, train.text.values[hold])
        ex = {}
        if eext is not None:
            el, ef = predict_logits_feats(model, tok, device, eext["texts"])
            ex = dict(eext_logits=el, eext_feats=ef, eext_sha1=eext["sha1"])
        h14_save_npz(f1, logits=lg, feats=ft, idx=hold, ids=train.id.astype(str).values[hold].astype("U"), y=y[hold], fold=0, **ex)
        info["stage1"] = dict(path=str(s1), md5=s1_md5, pred_sec=round(time.time() - t, 1))
    z = np.load(f1)
    info.setdefault("stage1", {})["fold0_ba"] = float(balanced_accuracy_score(y[hold], z["logits"].argmax(1)))
    info["stage1"]["gap"] = h14_cos_gap(z["feats"], pid[hold], y[hold])
    if "eext_feats" in z.files and eext is not None:
        info["stage1"]["eext_square_acc"] = h14_square_acc(z["eext_feats"], eext["squares"])
    save_info()
    ba1 = info["stage1"]["fold0_ba"]
    print(f"T2 Stage 1만 fold 0 BA {ba1:.4f} (기대 0.5611 ± 0.003 -> {'안' if abs(ba1 - 0.5611) <= 0.003 else '밖'}) | 코사인 간격 fold 0 "
          f"{info['stage1']['gap'][2]:+.4f}" + (f" | E-ext 사각 정확도 {info['stage1']['eext_square_acc']:.4f}" if "eext_square_acc" in info["stage1"] else "")
          + f" | {elapsed()}", flush=True)
    for g in groups:
        name, seed, pc = g["name"], int(g["seed"]), bool(g["pair_con"])
        folds = g.get("folds")
        if folds is None:
            folds = CFG["lora_run_folds"] if CFG["lora_run_folds"] is not None else list(range(CFG["n_folds"]))
        full = g.get("full", not CFG["lora_skip_full"])
        CFG["lora_stage2_seed"], CFG["lora_pair_con"] = seed, pc
        tag = f"v14h14_{name}"
        print(f"== H14 군 {name}: Stage 2 seed {seed}, 사각 묶음 대조 {pc}, fold {folds}, full {full}, E-ext {g.get('eext', False)} | {elapsed()}", flush=True)
        for k in list(folds) + (["full"] if full else []):
            key = f"{name}_fold{k}" if k != "full" else f"{name}_full"
            out = WORK_DIR / f"h14_{key}.npz"
            if out.exists():
                print(f"{key}: 결과 파일 {out.name}이 있어 건너뜁니다.", flush=True)
                continue
            a, b = (cv_folds[k] if k != "full" else (np.arange(len(train)), None))
            wf = WORK_DIR / f"ntl_lora_{tag}_{'full' if k == 'full' else f'fold{k}'}.pt"
            if wf.exists():
                print(f"{key}: 저장된 가중치 {wf}를 사용합니다.", flush=True)
                load_lora(model, wf)
            else:
                stg = "stage2-full" if k == "full" else f"stage2-fold{k}"
                model.load_state_dict(stage1_state, strict=False)
                H14_INFO.pop(stg, None)
                t = time.time()
                train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                            CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], stg)
                rec = H14_INFO.pop(stg)
                if rec["status"] == "stop":
                    raise SystemExit(f"{key}가 NTL_STOP_AT에 걸려 끝나지 않았습니다(저장하지 않음). 다시 실행하면 이어 합니다.")
                torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, wf)
                pd.DataFrame(rec.pop("curve")).to_csv(WORK_DIR / f"curve_{key}.csv", index=False)
                rec.pop("sq_per_step", None)
                info[key] = dict(rec, group=name, fold=k, train_sec=round(time.time() - t, 1))
                save_info()
            t = time.time()
            r = info.setdefault(key, dict(group=name, fold=k))
            if k == "full":
                tl = predict_logits(model, tok, device, test.text.values)
                h14_save_npz(out, test=tl, test_ids=test.id.astype(str).values.astype("U"))
                r["pred_sec"] = round(time.time() - t, 1)
                save_info()
                print(f"{key}: test 로짓 {tl.shape} 저장 | {elapsed()}", flush=True)
                continue
            lg, ft = predict_logits_feats(model, tok, device, train.text.values[b])
            arr = dict(logits=lg, idx=b, ids=train.id.astype(str).values[b].astype("U"), y=y[b], fold=k)
            if CFG["lora_dump_feats"]:
                arr["feats"] = ft
            r.update(ba=float(balanced_accuracy_score(y[b], lg.argmax(1))), gap=h14_cos_gap(ft, pid[b], y[b]))
            if g.get("eext", False):
                el, ef = predict_logits_feats(model, tok, device, eext["texts"])
                arr.update(eext_logits=el, eext_sha1=eext["sha1"])
                if CFG["lora_dump_feats"]:
                    arr["eext_feats"] = ef
                r["eext_square_acc"] = h14_square_acc(ef, eext["squares"])
            h14_save_npz(out, **arr)
            r["pred_sec"] = round(time.time() - t, 1)
            save_info()
            print(f"{key}: LoRA BA {r['ba']:.4f} | 코사인 간격 {r['gap'][2]:+.4f} (같은 프롬프트 {r['gap'][0]:.4f}, 같은 라벨 {r['gap'][1]:.4f})"
                  + (f" | E-ext 사각 정확도 {r['eext_square_acc']:.4f}" if "eext_square_acc" in r else "") + f" | {elapsed()}", flush=True)
    h14_checks(info)
    info["last_run_min"] = round((time.time() - t_all) / 60, 1)
    save_info()
    print(f"== H14 TRAIN DONE {stage} ==", elapsed(), flush=True)
'''

RUN_OLD = """if run_lora:
    model, tok = build_classifier(base_dir, device)
"""
RUN_NEW = """if run_lora and CFG["lora_h14_groups"]:  # v14-H14: 군 목록 학습(P0·본 단계). 결과는 군·fold마다 h14_<군>_fold<k>.npz
    model, tok = build_classifier(base_dir, device)
    run_h14_groups(model, tok, device)
    del model
    gc.collect()
elif run_lora:
    model, tok = build_classifier(base_dir, device)
"""


def make_notebook():
    src_md5 = hashlib.md5(SRC.read_bytes()).hexdigest()
    print("원본:", SRC.name, "md5", src_md5, "(기대", SRC_MD5_EXPECT, ")", src_md5 == SRC_MD5_EXPECT)
    assert src_md5 == SRC_MD5_EXPECT, "시작 노트북 md5가 다릅니다."
    nb = json.load(open(SRC, encoding="utf-8"))
    cells = nb["cells"]
    assert get(cells, 0).startswith("> **v12-H4 학습 노트북")
    assert get(cells, 8).startswith("import gc, glob, json")
    assert get(cells, 17).startswith("## 4. LoRA 분류기")
    assert get(cells, 18).startswith("import torch")
    assert get(cells, 19).startswith("holdout_idx = cv_folds[0][1]")
    old_code = {i: get(cells, i) for i, c in enumerate(cells) if c["cell_type"] == "code"}

    put(cells, 0, HEADER + get(cells, 0))
    sub(cells, 17, "### v12-H4: Stage 2 시드\n", SEC4 + "### v12-H4: Stage 2 시드\n")
    sub(cells, 8, """    lora_file_tag="v9",          # v12-H4: fold·full·OOF 파일 이름 ntl_lora_{tag}_*. Stage 1 파일 이름은 v9 그대로
""", """    lora_file_tag="v9",          # v12-H4: fold·full·OOF 파일 이름 ntl_lora_{tag}_*. Stage 1 파일 이름은 v9 그대로
""" + CFG_KEYS)
    sub(cells, 18, FORWARD_OLD, FORWARD_NEW)
    sub(cells, 18, RETURN_OLD, RETURN_NEW)
    sub(cells, 18, SETUP_OLD, SETUP_NEW)
    sub(cells, 18, BUDGET_OLD, BUDGET_NEW)
    sub(cells, 18, UPDATE_OLD, UPDATE_NEW)
    sub(cells, 18, DONE_OLD, DONE_NEW)
    sub(cells, 18, POOL_END_OLD, POOL_END_OLD + H14_FUNCS)
    sub(cells, 19, RUN_OLD, RUN_NEW)

    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
            c["outputs"] = []
            c["execution_count"] = None
    with open(DST, "w", encoding="utf-8") as f:
        f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    assert hashlib.md5(SRC.read_bytes()).hexdigest() == src_md5, "원본 노트북이 바뀌었습니다."
    print("저장:", DST.name, "md5", hashlib.md5(DST.read_bytes()).hexdigest())

    print("\n== v12-H4 대비 코드 셀 diff (설계 3.4절 1~3과 학습 기록·점검·NTL_STOP_AT·군 실행만 있어야 함) ==")
    n_changed, n_add, n_del = 0, 0, 0
    for i, old in old_code.items():
        new = get(cells, i)
        if new == old:
            continue
        n_changed += 1
        print(f"--- 셀 {i}")
        for line in difflib.unified_diff(old.splitlines(), new.splitlines(), "v12_H4", "v14_H14", n=0, lineterm=""):
            print(line)
            if line.startswith("+") and not line.startswith("+++"):
                n_add += 1
            elif line.startswith("-") and not line.startswith("---"):
                n_del += 1
    print(f"바뀐 코드 셀: {n_changed}개 (셀 {[i for i in old_code if get(cells, i) != old_code[i]]}) | 더한 줄 {n_add}, 뺀 줄 {n_del}")


# ---------------------------------------------------------------- Kaggle 실행 사본
def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


def make_kernel(stage):
    groups = STAGES[stage]
    cfgx = dict(KERNEL_BASE, lora_h14_stage=stage, lora_h14_groups=groups)
    if stage != "p0":
        cfgx.update(lora_run_folds=None, lora_skip_full=False)
    nb = json.load(open(DST, encoding="utf-8"))
    cells, run_cell = [], None
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] != "code":
            continue
        if "drive.mount" in s or s.startswith("plt.rcParams.update") or s.startswith("# Colab 전용 준비"):
            continue
        if s.startswith("cv_folds = list("):
            z = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
            ref = "".join(map(str, z["fold"].astype(int)))
            assert len(ref) == 2699 and set(ref) == set("01234")
            s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', f'''# 실행 사본 전용(v14-H14, Kaggle): fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold, 아래 2,699자리)을 그대로 씁니다.
_ref = np.array(list("{ref}"), dtype=int)
assert len(_ref) == len(train)
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _ref).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_ref != k)[0], np.where(_ref == k)[0]) for k in range(CFG["n_folds"])]
print("T1 fold 0 행 수:", len(cv_folds[0][1]), "(기대 540)")
print(f"프롬프트 그룹 KFold BA: {{quick_cv(cv_folds):.4f}}")''')
        elif s.startswith("FUNCTION_WORDS = set("):
            s = s.split("class MultiViewVectorizer")[0]  # sample_pool까지만 (n-gram 학습은 뺌)
            assert "def sample_pool" in s
        elif s.startswith("holdout_idx = cv_folds[0][1]"):
            s = rep(s, "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")",
                    "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")\n"
                    "if device.type == \"cuda\":\n"
                    "    print(\"GPU:\", torch.cuda.get_device_name(0), \"| capability\", torch.cuda.get_device_capability(0), \"| torch\", torch.__version__,\n"
                    "          \"| transformers\", __import__(\"transformers\").__version__, \"| 정밀도\", \"bf16\" if torch.cuda.get_device_capability(0)[0] >= 8 else \"fp16 + GradScaler\")\n"
                    "print(\"== H14 START ==\", CFG[\"lora_h14_stage\"], \"| 군\", [g[\"name\"] for g in CFG[\"lora_h14_groups\"]], \"| CFG seed\", CFG[\"seed\"],\n"
                    "      \"| 실행 폴더\", WORK_DIR.resolve(), \"| NTL_STOP_AT\", os.environ.get(\"NTL_STOP_AT\"), \"|\", elapsed(), flush=True)\n"
                    "assert CFG[\"seed\"] == 42 and CFG[\"lora_h14_groups\"], CFG\n")
            s = rep(s, 'print("LoRA를 건너뜁니다. GPU와 Qwen3 입력을 확인하세요. n-gram만으로 제출 파일을 만듭니다.")',
                    'raise RuntimeError("LoRA를 돌리지 못했습니다(GPU 또는 Qwen3 입력 없음).")  # 실행 사본 전용(v14-H14)')
            body = "".join("    " + l if l.strip() else l for l in s.splitlines(keepends=True))
            run_cell = ("# 실행 사본 전용(v14-H14): 실패·멈춤 표시를 찍기 위해 실행 셀을 try로 감쌌습니다(내용은 학습 노트북 셀과 같음).\n"
                        f"try:\n{body}"
                        "except BaseException as _e:\n"
                        "    _m = f\"{type(_e).__name__}: {_e}\"\n"
                        "    print(\"== H14 STOP ==\" if \"이어 합니다\" in _m else \"== H14 FAIL ==\", CFG[\"lora_h14_stage\"], \"|\", _m, flush=True)\n"
                        "    raise\n")
            cells.append(code_cell(run_cell))
            break
        c["source"] = s.splitlines(keepends=True)
        cells.append(c)
    assert run_cell is not None
    cells.insert(0, code_cell(
        f"# Kaggle 실행 사본 전용(v14-H14 단계 {stage}): 설정 덮어쓰기, 커널 안 시간 예산, 이어 하기 파일 복사\n"
        "import glob, os, shutil, time\n"
        f"os.environ[\"NTL_CFG\"] = {json.dumps(cfgx)!r}\n"
        "os.environ[\"PYTORCH_CUDA_ALLOC_CONF\"] = \"expandable_segments:True\"\n"
        f"os.environ.setdefault(\"NTL_STOP_AT\", str(int(time.time() + {BUDGET_H} * 3600)))  # 커널 안 시간 예산 {BUDGET_H}시간 (S1 승인 한도 6시간)\n"
        "_inp, _work = os.environ.get(\"NTL_INPUT\", \"/kaggle/input\"), os.environ.get(\"NTL_WORK\", \"/kaggle/working\")\n"
        "# 이어 하기: 입력에 지난 실행의 산출이 있으면 실행 폴더로 복사 (결과 npz가 있는 군·fold는 건너뛰고, 가중치만 있으면 예측만 함)\n"
        "for _pat in (\"h14_*.npz\", \"ntl_lora_v14h14_*.pt\", \"curve_*.csv\", \"h14_info.json\"):\n"
        "    for _p in sorted(glob.glob(f\"{_inp}/**/{_pat}\", recursive=True)):\n"
        "        _d = os.path.join(_work, os.path.basename(_p))\n"
        "        if not os.path.exists(_d):\n"
        "            shutil.copyfile(_p, _d)\n"
        "            print(\"이어 하기: 입력에서 복사\", _p, flush=True)\n"
        f"print(\"v14-H14 Kaggle 단계 {stage} | NTL_STOP_AT\", os.environ[\"NTL_STOP_AT\"], \"| 입력:\",\n"
        "      sorted(os.path.basename(p) for p in glob.glob(f\"{_inp}/**/*.p*\", recursive=True)), flush=True)\n"))
    nb["cells"] = cells
    for c in cells:
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
    nb.setdefault("metadata", {})["ntl_h14"] = {"stage": stage, "ntl_cfg": cfgx}
    kdir = HERE / f"kernel_{stage}"
    kdir.mkdir(exist_ok=True)
    slug = f"ntl-v14h14-{stage}"
    meta = json.load(open(META_REF))
    meta.update(id=f"blkbeansoymilk/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True, enable_gpu=True, enable_internet=False,
                dataset_sources=DATASETS, competition_sources=["name-that-llm"], model_sources=["qwen-lm/qwen-3/Transformers/4b-base/1"])
    json.dump(meta, open(kdir / "kernel-metadata.json", "w"), indent=2)
    json.dump(nb, open(kdir / f"{slug}.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Kaggle 실행 사본: {kdir.relative_to(ROOT)}/{slug}.ipynb ({len(cells)} 셀) | id {meta['id']} | docker {meta['docker_image']} | "
          f"machine {meta['machine_shape']} | 데이터 {DATASETS} | NTL_CFG {json.dumps(cfgx)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "kernel":
        make_kernel(sys.argv[2])
    else:
        make_notebook()
        make_kernel("p0")
