# VM 안에서 nohup으로 도는 보조 프로세스: 상태 기록(gpu.log)과, .pt 결과 파일을 40MB 조각 스냅샷으로 /content/dl에 만들어 둡니다.
# 쓰는 중인 파일을 받지 않기 위해서입니다(스냅샷마다 md5).
# v15-R6b: v15-R6 colab/vm_daemon.py 복사본(이름만 바꿈). 결과가 /content/out/R6b/ 아래에 있어 스냅샷 이름은 "R6b__ntl_lora_...pt.<mtime>"
# (fetcher.sh가 R6b__를 떼고 받음). S45의 fold 가중치 5개(각 약 25MB)를 받습니다. 이것이 이어 하기 단위입니다.
import glob, os, shutil, subprocess, time
OUT, DL = "/content/out", "/content/dl"
os.makedirs(DL, exist_ok=True)
NAMES = [f"R6b/ntl_lora_v15r6b_s45_fold{i}.pt" for i in range(5)]


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def snap(name):
    p = f"{OUT}/{name}"
    if not os.path.exists(p):
        return
    m = int(os.path.getmtime(p))
    flat = name.replace("/", "__")
    d = f"{DL}/{flat}.{m}"
    if time.time() - m < 10 or os.path.exists(d + "/DONE"):
        return
    for old in glob.glob(f"{DL}/{flat}.*"):
        if old != d:
            shutil.rmtree(old, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    sh(f"cp {p} {d}/_copy && split -b 40M -d {d}/_copy {d}/part. && md5sum {d}/_copy | cut -d' ' -f1 > {d}/md5 "
       f"&& rm {d}/_copy && ls {d} | grep -c '^part' > {d}/nparts && touch {d}/DONE")


t0 = time.time()
while time.time() - t0 < 40 * 3600 and not os.path.exists("/content/run/STOP"):
    line = (time.strftime("%H:%M:%S ") + sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
            + " | ram " + sh("free -m | awk 'NR==2{print $3\"/\"$2\"MB avail \"$7}'")
            + " | disk " + sh("df -h /content | awk 'NR==2{print $4}'")
            + " | papermill " + (sh("pgrep -f '[p]apermill' | head -1") or "none"))
    with open(f"{OUT}/gpu.log", "a") as f:
        f.write(line + "\n")
    for name in NAMES:
        try:
            snap(name)
        except Exception as e:
            print("snap error", name, e, flush=True)
    time.sleep(20)
