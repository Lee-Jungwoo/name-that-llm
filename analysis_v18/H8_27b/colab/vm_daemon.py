# v18-H8: make_colab.py가 H11 colab/vm_daemon.py에서 만듦(경로·이름만 바꿈).
# VM 안에서 nohup으로 도는 보조 프로세스(실험 v15-H8, H6c colab/vm_daemon.py 복사): 상태 기록(gpu.log)과,
# .pt 결과 파일을 40MB 조각 스냅샷으로 /content/dl에 만들어 둡니다(Colab CLI download가 100MB쯤부터 실패하고, 쓰는 중인 파일을 받지 않기 위해서. 스냅샷마다 md5).
# 대상: /content/repo/out/v18/H8/run_main/ 의 ntl_lora_v18h8_*.pt (Stage 1 체크포인트 = 이어 하기 단위, Stage 1 가중치, fold 가중치).
# 스냅샷 이름 "<run_p0|run_main>__<파일 이름>.<mtime>" (fetcher.sh가 앞을 떼고 받음).
import glob, os, shutil, subprocess, time
OUT, DL, RUN = "/content/out", "/content/dl", "/content/repo/out/v18/H8"
os.makedirs(DL, exist_ok=True)


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def snap(p):
    m = int(os.path.getmtime(p))
    flat = os.path.basename(os.path.dirname(p)) + "__" + os.path.basename(p)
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
            + " | train " + (sh("pgrep -f '[t]rain_h8x_run' | head -1") or "none"))
    with open(f"{OUT}/gpu.log", "a") as f:
        f.write(line + "\n")
    for p in sorted(glob.glob(f"{RUN}/run_*/ntl_lora_v18h8_*.pt")):
        try:
            snap(p)
        except Exception as e:
            print("snap error", p, e, flush=True)
    time.sleep(20)
