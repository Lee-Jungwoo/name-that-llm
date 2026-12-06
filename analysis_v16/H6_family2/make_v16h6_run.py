"""실험 v16-H6 (design.md 3·5장): v16-H3 실행 사본(make_v16h3_run.py가 만드는 것) -> v16-H6 실행 사본 train_v16h6_run.py.
v16-H3 사본·원본은 고치지 않고 문자열 치환으로 만듭니다. 치환은 모두 정확히 1번(또는 적은 횟수) 맞아야 합니다. 바꾼 줄에는 "V16H6:" 주석.

v16-H3 대비 바꾸는 것 = 백본 계열 하나:
  1) 백본 Mistral-7B-v0.3 base 32층 중 앞 24층(MistralModel). LoRA·깊이·학습 파라미터 수는 같음, 남는 키 (32 - 24) x 9 + 1 = 73
  2) 접두 BOS 1(<s>), 패딩 2(</s>), "\n\n" = [29473, 781, 781]. T5 잘림 점검은 train 1% 이하면 통과(기록), T5b 토크나이저 id 점검
그 밖의 실행 규칙(설계 4·5장):
  - 발산 멈춤 세 규칙은 같은 구간 학습 손실 EMA(구간 평균, H11 2판 식)도 올랐을 때만. 아니면 기록만
  - R1′ 곡선 출구: 50% 점 BA < 12.5% 점 BA + 0.04면 "== V16H6 CURVE STOP ==" 종료 코드 6 (이어 하지 않음)
  - GPU 합 예산 10시간
  - 이름: V16H3 -> V16H6, v16h3 -> v16h6, out/v16/H3 -> out/v16/H6
사용: make_v16h6_run.py <train_h3.py> <실행 사본 .py>
"""
import ast
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src, dst = sys.argv[1], sys.argv[2]
tmp = Path(dst).with_suffix(".h3tmp.py")
Path(dst).parent.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, str(HERE.parent / "H3_8b_l24_pub/make_v16h3_run.py"), src, str(tmp)], check=True, stdout=subprocess.DEVNULL)
s = tmp.read_text(encoding="utf-8")
tmp.unlink()
H3_MD5 = hashlib.md5(s.encode()).hexdigest()
assert H3_MD5 == "79a484165b97fb94754a4b8bf5b40501", f"v16-H3 실행 사본이 커밋 dd38105 판과 다릅니다: {H3_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


def rep_block(start, end, new):
    """start로 시작해 end 바로 앞까지를 new로 바꿈(start·end 모두 정확히 1번)."""
    global s
    assert s.count(start) == 1 and s.count(end) == 1, (s.count(start), s.count(end), start[:60])
    i, j = s.index(start), s.index(end)
    assert i < j
    s = s[:i] + new + s[j:]


# 0. 이름 (V16H3 -> V16H6 전부, 경로)
assert s.count("V16H3") == 42 and s.count("v16h3") == 11 and s.count("out/v16/H3") == 2, (s.count("V16H3"), s.count("v16h3"), s.count("out/v16/H3"))
s = s.replace("V16H3", "V16H6").replace("v16h3", "v16h6").replace("out/v16/H3", "out/v16/H6")
s = ("# V16H6: 실험 v16-H6 Colab 실행 사본. analysis_v16/H6_family2/make_v16h6_run.py가 v16-H3 실행 사본(md5 " + H3_MD5
     + ")에서 만듦(V16H3 이름은 모두 V16H6으로 바꿈). Mistral-7B-v0.3 base 앞 24층 + lr 1e-4·warmup 10%·1 epoch. 직접 고치지 마세요.\n" + s)

# 1. 백본 Mistral 기대값 (T2)
rep('''                 h3_expect=dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36, keep=24, n_linear4bit=0, n_lora=96,
                                n_trainable=10878994, missing=0, unexpected=12 * 11 + 1)),''',
    '''                 # V16H6: Mistral-7B-v0.3 32층 중 앞 24층. 학습 파라미터는 같음(q·o 4,096->4,096, k·v 4,096->1,024), 남는 키 (32 - 24) x 9 + 1 = 73
                 h3_expect=dict(model_type="mistral", hidden_size=4096, num_hidden_layers=32, keep=24, n_linear4bit=0, n_lora=96,
                                n_trainable=10878994, missing=0, unexpected=8 * 9 + 1)),''')
rep('os.environ.setdefault("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-8B-Base")',
    'os.environ.setdefault("NTL_BASE_MODEL", "/content/models/Mistral-7B-v0.3")  # V16H6')

# 2. 토큰: BOS 1, 패딩 2
rep("    bos_id=151643,               # H3: 접두 토큰 <|endoftext|> (Qwen3 config bos_token_id). 풀링에서 뺌\n",
    "    bos_id=1,                    # V16H6: 접두 토큰 <s> (Mistral BOS). 지문은 add_special_tokens=False, 직접 붙임. 풀링에서 뺌\n")
rep("    pad_id=151643,               # H3: Qwen3 pad_token과 같음, 오른쪽 패딩, attention_mask로 가림\n",
    "    pad_id=2,                    # V16H6: </s> (Mistral base에 pad 없음), 오른쪽 패딩, attention_mask로 가림\n")
rep('''    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"], (
        tok.convert_ids_to_tokens(CFG["bos_id"]), tok.pad_token_id)  # H3: Qwen3 토크나이저는 BOS를 붙이지 않음 -> 접두 151643을 직접 붙임''',
    '''    # V16H6 T5b (design.md 3장): VM 토크나이저가 서버(transformers 5.24.1)와 같은 id를 내는지. 다르면 학습 전에 멈춤
    _t5b = dict(bos=tok.convert_ids_to_tokens(CFG["bos_id"]) == "<s>", pad=tok.convert_ids_to_tokens(CFG["pad_id"]) == "</s>",
                sep=tok("\\n\\n", add_special_tokens=False)["input_ids"] == [29473, 781, 781],
                hello=tok("Hello world", add_special_tokens=False)["input_ids"] == [23325, 2294], vocab=len(tok) == 32768)
    print(f"T5b Mistral 토크나이저 {type(tok).__name__}: {_t5b} -> {all(_t5b.values())}", flush=True)
    CHECKS["T5b"] = dict(_t5b, ok=all(_t5b.values()))
    if not all(_t5b.values()):
        print(f"== V16H6 FAIL == T5b 토크나이저 id가 서버 값과 다릅니다: {_t5b}", flush=True)
    assert all(_t5b.values()), f"T5b 실패: {_t5b}"''')

# 3. T5: train 잘림 1% 이하면 통과(기록)
rep('t5 = dict(train_trunc0=TOK_STATS["train"]["truncated"] == 0, prefix_first=TOK_STATS["train"]["bos_first"],',
    't5 = dict(train_trunc_le1pct=TOK_STATS["train"]["truncated"] <= 0.01 * len(train), prefix_first=TOK_STATS["train"]["bos_first"],  # V16H6: 서버 실측 9행(0.33%)')

# 4. 예산 10시간
rep('H9_R1_BA, H9_BUDGET_H = round(H9_H3M_MID_BA - 0.02, 5), 8.0  # V16H6: GPU 합 8시간',
    'H9_R1_BA, H9_BUDGET_H = round(H9_H3M_MID_BA - 0.02, 5), 10.0  # V16H6: GPU 합 10시간 (design.md 4장)')
rep('GPU 합 8h에 닿으면 체크포인트를 남기고 멈춤', 'GPU 합 10h에 닿으면 체크포인트를 남기고 멈춤')
rep('warm1=0.10, probe=["P3", "P5"], budget=8.0)  # V16H6', 'warm1=0.10, probe=["P3", "P5"], budget=10.0)  # V16H6')

# 5. 학습 손실 EMA 기록 (H11 2판 식)
rep("            if step % log_every == 0:\n",
    "            if step % log_every == 0:\n                if name == \"stage1\":  # V16H6 (H11 2판): Stage 1 (스텝, 학습 손실 EMA)\n"
    "                    V16H6_TRAIN_EMA.append((step, float(running)))\n")
rep("STAGE1_VAL_FILE = f\"ntl_lora_{TAG}_stage1_val.jsonl\"\n",
    "STAGE1_VAL_FILE = f\"ntl_lora_{TAG}_stage1_val.jsonl\"\nV16H6_TRAIN_EMA = []  # V16H6 (H11 2판): Stage 1 (스텝, 학습 손실 EMA), log_every 스텝마다(이 실행분)\n")
rep('''        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        print(f"[stage1-val]''', '''        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        _jv = round(step / n_steps * CFG["lora_stage1_eval_points"])  # V16H6 (H11 2판): 이 구간(앞 곡선 점 < 스텝 <= 이 점)의 학습 손실 EMA 평균
        _fb = CFG.get("v16h6_smoke_fake_val_ba")  # V16H6: CPU smoke 전용(R1′ 곡선 출구 경로 점검), 본 실행은 None
        if _fb and str(_jv) in _fb:
            ba = float(_fb[str(_jv)])
        _p0 = max([json.loads(l_)["step"] for l_ in open(WORK_DIR / STAGE1_VAL_FILE) if json.loads(l_).get("n_steps") == n_steps and json.loads(l_)["step"] < step]
                  if (WORK_DIR / STAGE1_VAL_FILE).exists() else [], default=0)
        _ev = [r_ for s_, r_ in V16H6_TRAIN_EMA if _p0 < s_ <= step]
        _tr = float(np.mean(_ev)) if _ev else None
        _fte = CFG.get("v16h6_smoke_fake_train_ema")  # V16H6: CPU smoke 전용
        if _fte and str(_jv) in _fte:
            _tr = float(_fte[str(_jv)])
        print(f"[stage1-val]''')
rep("val_ba=ba, n_rows=len(val_idx),", "val_ba=ba, n_rows=len(val_idx), train_ema_mean=_tr, train_ema_n=len(_ev), train_ema_from=_p0,  # V16H6\n                                   ")
rep("stage1_lr=1e-4, stage1_warmup_frac=0.10, v16h6_smoke_fake_val_loss=None,",
    "stage1_lr=1e-4, stage1_warmup_frac=0.10, v16h6_smoke_fake_val_loss=None, v16h6_smoke_fake_val_ba=None, v16h6_smoke_fake_train_ema=None,")

# 6. 멈춤: 발산은 학습 EMA도 오를 때만 + R1′ 곡선 출구
rep_block('def h9_rule(model, step, n_steps, loss, ba):', 'def h9_finish_ep1(', r'''def h9_rule(model, step, n_steps, loss, ba):
    """V16H6 (design.md 5장): 곡선 점마다 부름. 곡선은 기록(H3m 같은 지점은 참고). 멈춤 둘:
    (1) 발산 - 검증 손실 NaN·inf(비정상 로짓), 두 점 연속 오름, 50% 점 > 25% 점. 같은 구간 학습 손실 EMA(구간 평균)도 올랐을 때만(H11 2판).
        학습 EMA가 NaN·inf이거나 없으면 오른 것으로 봄. 아니면 기록만. 멈추면 "== V16H6 DIVERGE STOP ==" 종료 코드 6.
    (2) R1′ 곡선 출구 - 50% 점 BA < 12.5% 점 BA + 0.04면 "== V16H6 CURVE STOP ==" 종료 코드 6. 학습 EMA와 묶지 않음."""
    P = CFG["lora_stage1_eval_points"]
    j = round(step / n_steps * P)
    pts = [d for d in stage1_val_points() if d["n_steps"] == n_steps]  # 이어 하는 VM은 bootstrap이 곡선 파일을 되돌려 놓음
    hist = [d["val_loss"] for d in pts]
    byj = {round(d["step"] / n_steps * P): d["val_loss"] for d in pts}
    byba = {round(d["step"] / n_steps * P): d["val_ba"] for d in pts}
    trj = {round(d["step"] / n_steps * P): d.get("train_ema_mean") for d in pts}
    js = sorted(byj)

    def trup(a, b):  # 학습 EMA가 점 b -> a에서 올랐나
        ta, tb = trj.get(a), trj.get(b)
        if ta is None or tb is None or not math.isfinite(ta):
            return True
        return ta > tb
    why, rec = [], []
    if not math.isfinite(loss) or BAD_LOGITS.get("stage1_val", 0) > 0:
        w = f"검증 손실 {loss} 또는 비정상 로짓 {BAD_LOGITS.get('stage1_val', 0)}행 (NaN·inf)"
        (why if trup(j, j - 1) else rec).append(w + f" | 학습 EMA 점 {j - 1} {trj.get(j - 1)} -> 점 {j} {trj.get(j)}")
    if len(hist) >= 3 and hist[-1] > hist[-2] > hist[-3]:
        w = f"검증 손실 두 점 연속 오름 {hist[-3]:.4f} -> {hist[-2]:.4f} -> {hist[-1]:.4f}"
        (why if trup(js[-1], js[-3]) else rec).append(w + f" | 학습 EMA 점 {js[-3]} {trj.get(js[-3])} -> 점 {js[-1]} {trj.get(js[-1])}")
    if j == P // 2 and (P // 4) in byj and loss > byj[P // 4]:
        w = f"50% 점 검증 손실 {loss:.4f} > 25% 점 {byj[P // 4]:.4f}"
        (why if trup(P // 2, P // 4) else rec).append(w + f" | 학습 EMA 점 {P // 4} {trj.get(P // 4)} -> 점 {P // 2} {trj.get(P // 2)}")
    curve = []
    if j == P // 2 and 1 in byba and not (ba >= byba[1] + 0.04):
        curve.append(f"R1′ 50% 점 BA {ba:.4f} < 12.5% 점 BA {byba[1]:.4f} + 0.04 = {byba[1] + 0.04:.4f}")
    if rec:
        print(f"V16H6 발산 점검 점 {j}: 검증 손실 조건은 맞지만 학습 EMA가 내려가 기록만 하고 계속: {'; '.join(rec)}", flush=True)
    ref = V16H6_H3M_CURVE.get(j) if P == 8 else None
    CHECKS.setdefault("V16H6_div", {})[str(j)] = dict(step=step, loss=float(loss), ba=float(ba), hist=[float(x) for x in hist], why=why, curve=curve,
                                                       record_only=rec, train_ema={str(k): v for k, v in sorted(trj.items())}, ok=not (why or curve))
    print(f"V16H6 곡선 점 {j}/{P} ({step}/{n_steps}) | 검증 손실 {loss:.4f} BA {ba:.4f}"
          + (f" (참고 H3m 같은 지점 손실 {ref[0]:.4f} BA {ref[1]:.4f}, 기록만)" if ref else "")
          + f" | 손실 기록 {[round(x, 4) for x in hist]} | 학습 EMA 구간 평균 {[(k, None if v is None else round(v, 4)) for k, v in sorted(trj.items())]}"
          + f" -> {'계속' if not (why or curve) else '멈춤: ' + '; '.join(why + curve)} | {elapsed()}", flush=True)
    if why:
        save_gpu_json()
        print(f"== V16H6 DIVERGE STOP == 곡선 점 {j}: {'; '.join(why)}. 이어 하지 않습니다(design.md 5장). | {elapsed()}", flush=True)
        sys.exit(6)
    if curve:
        save_gpu_json()
        print(f"== V16H6 CURVE STOP == 곡선 점 {j}: {'; '.join(curve)}. 이어 하지 않습니다(design.md 5장 R1′). | {elapsed()}", flush=True)
        sys.exit(6)
    return None


''')

# 7. 설정 확인 줄에 백본·토큰 더함
rep('''               probe=[c[0] for c in PROBE_CANDIDATES], budget=H9_BUDGET_H)  # V16H6''',
    '''               probe=[c[0] for c in PROBE_CANDIDATES], budget=H9_BUDGET_H, model_type=CFG["h3_expect"]["model_type"],
               bos=CFG["bos_id"], pad=CFG["pad_id"])  # V16H6''')
rep('''                warm1=0.10, probe=["P3", "P5"], budget=10.0)  # V16H6''',
    '''                warm1=0.10, probe=["P3", "P5"], budget=10.0, model_type="mistral", bos=1, pad=2)  # V16H6''')

ast.parse(s)
Path(dst).write_text(s, encoding="utf-8")
print(f"{dst} | md5 {hashlib.md5(s.encode()).hexdigest()} | v16-H3 사본 md5 {H3_MD5} | 'V16H6' 줄 {s.count('V16H6')}개")
