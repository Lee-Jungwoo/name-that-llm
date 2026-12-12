import subprocess, time
print(subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True).stdout)
print('== QPROBE DONE', time.strftime('%H:%M:%S'))
