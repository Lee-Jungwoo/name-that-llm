# VM 안에서 nohup으로 도는 보조 프로세스: 상태 기록(gpu.log)과, 큰 결과 파일(교차 인코더 가중치 xenc_seed<seed>.pt, 약 0.87GB)을
# 40MB 조각 스냅샷으로 /content/dl에 만들어 둡니다. Colab CLI의 download가 100MB쯤부터 실패하고, 쓰는 중인 파일을 받지 않기 위해서입니다(스냅샷마다 md5).
# (v15-R13: 서버에서 되돌린 이어 하기 파일은 스냅샷하지 않음.)
# (v15-R8: R4·v14-H22 것에서 가중치 파일 이름 glob만 xenc_*seed*.pt로 바꿈(xenc_clean_seed42.pt). 가중치는 노트북이 .tmp에 쓰고 이름을 바꿈)
import glob, os, shutil, subprocess, time
OUT, DL = "/content/out", "/content/dl"
os.makedirs(DL, exist_ok=True)


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def snap(name):
    p = f"{OUT}/{name}"
    if not os.path.exists(p):
        return
    m = int(os.path.getmtime(p))
    d = f"{DL}/{name}.{m}"
    if time.time() - m < 10 or os.path.exists(d + "/DONE"):
        return
    for old in glob.glob(f"{DL}/{name}.*"):
        if old != d:
            shutil.rmtree(old, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    sh(f"cp {p} {d}/_copy && split -b 40M -d {d}/_copy {d}/part. && md5sum {d}/_copy | cut -d' ' -f1 > {d}/md5 "
       f"&& rm {d}/_copy && ls {d} | grep -c '^part' > {d}/nparts && touch {d}/DONE")


t0 = time.time()
while time.time() - t0 < 40 * 3600 and not os.path.exists("/content/run/STOP"):
    line = (time.strftime("%H:%M:%S ") + sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
            + " | ram " + sh("free -m | awk 'NR==2{print $3\"/\"$2\"MB avail \"$7}'")
            + " | disk " + sh("df -h /content | awk 'NR==2{print $3\"/\"$2}'")
            + " | papermill " + (sh("pgrep -f '[p]apermill' | head -1") or "none"))
    with open(f"{OUT}/gpu.log", "a") as f:
        f.write(line + "\n")
    for name in sorted(os.path.basename(p) for p in glob.glob(f"{OUT}/xenc_*seed*.pt")):
        if "resume" in name and os.path.exists("/content/run/RESTORED_RESUME"):  # v15-R13: 서버에서 올린 이어 하기 파일은 다시 받지 않음
            continue
        try:
            snap(name)
        except Exception as e:
            print("snap error", name, e, flush=True)
    time.sleep(20)
