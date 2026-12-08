# v18-H8 R30 읽기 탐침 GPU 커널판 (design 4.4, 12-09): T4 x 2 커널(GPU 켬, 쓰지 않음, 인터넷 끔). 우리 비공개 27B 32층 몸통 세 조각을 /dev/null로 읽어
# 첫 읽기 속도를 잽니다. p1·p2 = 비공개 데이터셋, p3 = 비공개 Kaggle Model. 가중치를 모델로 쓰지 않습니다(바이트만 읽음).
# 조각마다: 첫 파일 = safetensors safe_open + get_tensor 전부(from_pretrained mmap 길), 둘째 파일 = 64MB 블록 순차 한 줄기,
#           나머지 = 4줄기 병렬 순차. 파일 하나 20분, 전체 3h에서 끊고 그때까지 읽은 바이트로 속도를 셉니다.
import glob, json, os, subprocess, sys, threading, time

T0 = time.time()
CAP_FILE, CAP_ALL, BLK = 5 * 60, 45 * 60, 64 << 20  # GPU 커널판(12-09): 파일 5분, 전체 45분
res = dict(files=[], parts={})


def log(*a):
    print(f"[+{time.time() - T0:7.1f}s]", *a, flush=True)


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


try:
    boot = float(sh("cat /proc/uptime").split()[0])
    p1s = int(sh("cat /proc/1/stat").split()[21]) / os.sysconf("SC_CLK_TCK")
    log(f"uptime {boot:.0f}s, PID 1 시작 뒤 {boot - p1s:.0f}s (컨테이너 시작 → 스크립트 시작)")
    res["container_to_script_s"] = boot - p1s
except Exception as e:  # noqa: BLE001
    log("uptime 못 읽음", e)
log("nproc", os.cpu_count(), "| mem", sh("free -g | head -2 | tail -1"))
log("mount /kaggle/input:\n" + sh("mount | grep -i kaggle/input | head -20"))
log("df:\n" + sh("df -h /kaggle/input /kaggle/working /tmp 2>/dev/null"))
t = time.time()
found = sorted(glob.glob("/kaggle/input/**/index_p*.json", recursive=True))
log(f"index 찾기 {time.time() - t:.1f}s: {found}")
parts = {}
for ix in found:
    p = os.path.basename(ix)[len("index_"):-len(".json")]
    d = os.path.dirname(ix)
    fs = sorted(glob.glob(os.path.join(d, "*.safetensors")))
    parts[p] = (d, fs)
    log(f"{p}: {d} 파일 {len(fs)}개 {sum(os.path.getsize(f) for f in fs) / 1e9:.3f}GB")
if not parts:
    log("== H8 PROBE FAIL == 입력 없음")
    sys.exit(1)


def seq_read(f, out, deadline):
    t, n = time.time(), 0
    fb = None
    with open(f, "rb", buffering=0) as fh:
        while True:
            b = fh.read(BLK)
            if fb is None:
                fb = time.time() - t
            if not b:
                break
            n += len(b)
            if time.time() > deadline:
                out.update(cut=True)
                break
    out.update(bytes=n, sec=time.time() - t, first_byte_s=fb)


def st_read(f, out, deadline):
    from safetensors import safe_open
    import torch  # noqa: F401
    t, n, k = time.time(), 0, 0
    with safe_open(f, "pt") as g:
        fb = time.time() - t
        for key in g.keys():
            x = g.get_tensor(key)
            n += x.numel() * x.element_size()
            k += 1
            if time.time() > deadline:
                out.update(cut=True)
                break
    out.update(bytes=n, sec=time.time() - t, first_byte_s=fb, tensors=k)


def rate(o):
    return o["bytes"] / max(o["sec"], 1e-6) / 1e6


for p in sorted(parts):
    d, fs = parts[p]
    if time.time() - T0 > CAP_ALL:
        log(f"{p}: 전체 3h 넘음, 건너뜀")
        continue
    tp = time.time()
    plan = [(fs[0], "safetensors_mmap")] + ([(fs[1], "seq1")] if len(fs) > 1 else [])
    for f, how in plan:
        o = dict(part=p, file=os.path.basename(f), size=os.path.getsize(f), how=how)
        (st_read if how == "safetensors_mmap" else seq_read)(f, o, time.time() + CAP_FILE)
        res["files"].append(o)
        log(f"{p} {how:16s} {o['file']}: {o['bytes'] / 1e9:.3f}/{o['size'] / 1e9:.3f}GB {o['sec']:.1f}s = {rate(o):.1f}MB/s"
            f" (첫 바이트 {o.get('first_byte_s', 0):.2f}s){' 끊음' if o.get('cut') else ''}")
    rest = fs[2:]
    if rest:
        outs = [dict(part=p, file=os.path.basename(f), size=os.path.getsize(f), how="par4") for f in rest]
        tq, dl = time.time(), time.time() + CAP_FILE * 2
        idx = list(range(len(rest)))
        lock = threading.Lock()

        def worker():
            while True:
                with lock:
                    if not idx:
                        return
                    i = idx.pop(0)
                seq_read(rest[i], outs[i], dl)

        th = [threading.Thread(target=worker) for _ in range(min(4, len(rest)))]
        [x.start() for x in th]
        [x.join() for x in th]
        wall = time.time() - tq
        nb = sum(o["bytes"] for o in outs)
        res["files"] += outs
        for o in outs:
            log(f"{p} par4             {o['file']}: {o['bytes'] / 1e9:.3f}GB {o['sec']:.1f}s = {rate(o):.1f}MB/s{' 끊음' if o.get('cut') else ''}")
        log(f"{p} par4 합: {nb / 1e9:.3f}GB / 벽시계 {wall:.1f}s = {nb / wall / 1e6:.1f}MB/s")
        res["parts"].setdefault(p, {})["par4"] = dict(bytes=nb, wall=wall, mbps=nb / wall / 1e6)
    # 캐시 다시 읽기(참고): 첫 파일 순차
    o = dict(part=p, file=os.path.basename(fs[0]), size=os.path.getsize(fs[0]), how="reread_seq")
    seq_read(fs[0], o, time.time() + 300)
    res["files"].append(o)
    log(f"{p} reread_seq       {o['file']}: {o['sec']:.1f}s = {rate(o):.1f}MB/s (같은 커널 두 번째 읽기)")
    tot = sum(os.path.getsize(f) for f in fs)
    res["parts"].setdefault(p, {}).update(dir=d, n_files=len(fs), bytes=tot, wall_part=time.time() - tp)
    log(f"{p}: 조각 합 {tot / 1e9:.3f}GB 벽시계 {time.time() - tp:.1f}s")

# 백엔드별 추정 첫 읽기(26.90GB 전체를 그 백엔드에 두었을 때)
TOTAL = 26.896e9
for be, ps in (("dataset", [p for p in parts if p in ("p1", "p2", "p3")]), ("model", [p for p in parts if p == "p3"])):
    if not ps:
        continue
    best = {}
    for how in ("safetensors_mmap", "seq1"):
        os_ = [o for o in res["files"] if o["part"] in ps and o["how"] == how and o["sec"] > 0]
        if os_:
            best[how] = sum(o["bytes"] for o in os_) / sum(o["sec"] for o in os_) / 1e6
    pr = [res["parts"][p]["par4"] for p in ps if "par4" in res["parts"].get(p, {})]
    if pr:
        best["par4"] = sum(x["bytes"] for x in pr) / sum(x["wall"] for x in pr) / 1e6
    est = {h: TOTAL / (r * 1e6) / 60 for h, r in best.items() if r > 0}
    res.setdefault("estimate_min", {})[be] = est
    res.setdefault("mbps", {})[be] = best
    log(f"추정 첫 읽기 26.90GB, {be} ({ps}): " + ", ".join(f"{h} {best[h]:.1f}MB/s → {est[h]:.1f}분" for h in best))
bestall = min((m, be, h) for be, e in res.get("estimate_min", {}).items() for h, m in e.items())
res["best"] = dict(minutes=bestall[0], backend=bestall[1], how=bestall[2])
log(f"가장 빠른 길: {bestall[1]} / {bestall[2]} → 추정 {bestall[0]:.1f}분 ({'≤ 30분 통과' if bestall[0] <= 30 else '> 30분'})")
res["total_s"] = time.time() - T0
json.dump(res, open("/kaggle/working/h8_probe_read.json", "w"), indent=1)
log(f"== H8 PROBE DONE == 합 {res['total_s'] / 60:.1f}분")
