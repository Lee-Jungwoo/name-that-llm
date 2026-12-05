# VM 안에서 nohup으로 도는 보조 프로세스: 상태 기록(gpu.log)과, fold 가중치 .pt를 40MB 조각 스냅샷으로 /content/dl에 만들어 둡니다(쓰는 중인 파일을 받지 않게, 스냅샷마다 md5).
# v15-R9b: v15-R3 colab/vm_daemon.py 복사본. 결과가 /content/out/R9b/ 아래라 스냅샷 이름은 "R9b__ntl_lora_v15h3_fold<k>_s<seed>.pt.<mtime>"
# (fetcher.sh가 R9b__를 떼고 받음). 시드 2042·3042·4042 x fold 0~4 = 15개(각 약 33MB). 이것이 이어 하기 단위입니다.
import glob, os, shutil, subprocess, time
OUT, DL = "/content/out", "/content/dl"
os.makedirs(DL, exist_ok=True)
NAMES = [f"R9b/ntl_lora_v15h3_fold{i}_s{s}.pt" for s in (2042, 3042, 4042) for i in range(5)]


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
            + " | train " + (sh("pgrep -f '[t]rain_r9b_run.py' | head -1") or "none"))
    with open(f"{OUT}/gpu.log", "a") as f:
        f.write(line + "\n")
    for name in NAMES:
        try:
            snap(name)
        except Exception as e:
            print("snap error", name, e, flush=True)
    time.sleep(20)
