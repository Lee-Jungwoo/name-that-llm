"""dry-run stand-in for the colab CLI: exec (stdin python, run locally), upload, download. Session name ignored except 'LOSTSES' -> lost."""
import os, shutil, subprocess, sys
a = sys.argv[1:]; cmd = a[0]; ses = a[a.index('-s') + 1] if '-s' in a else ''
if os.path.exists(os.environ['FAKE_LOST_FLAG']):
    print(f"Session '{ses}' appears to be lost (404/401). Cleaning up."); sys.exit(1)
pos = [x for i, x in enumerate(a[1:], 1) if not x.startswith('-') and a[i - 1] not in ('-s', '--timeout')]
if cmd == 'exec':
    p = subprocess.run([sys.executable, '-'], input=sys.stdin.read(), capture_output=True, text=True); print(p.stdout + p.stderr); sys.exit(p.returncode)
if cmd in ('upload', 'download'):
    src, dst = pos[0], pos[1]
    if not os.path.exists(src):
        print('FileNotFoundError', src); sys.exit(1)
    shutil.copyfile(src, dst); print('ok'); sys.exit(0)
print('unknown', a); sys.exit(2)
