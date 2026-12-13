"""v21-H76 (design 783faa2): code shared by the P75 probe notebook and the Av734q38b cell, so both run the same bytes.

BNB_SNIPPET: bitsandbytes for the q38r reader subprocess only. A's cell 9 passes every `bitsandbytes-*.whl` under /kaggle/input to
one `pip install` (two same-byte copies are attached -> pip ResolutionImpossible, nothing installed, output captured; H52 W), and the
Kaggle image has no bitsandbytes (H37 t41). The reader then cannot load the NF4 base. Here one wheel goes to its own --target folder and
only the reader's env sees it (PYTHONPATH), so the main process stays as in A. Indented for the `try:` block of the q38r cell; needs the
names _qg (glob), _qs (subprocess), _qsys (sys), os. Defines _qenv (env for the reader) and _qbnb_info (dict).
P75c (R55, after P75b gate 5 FAIL on the nvidia-smi peak, no OOM): the reader env also gets PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8
so the caching allocator gives unused blocks back above 80 % of the card.
"""

BNB_SNIPPET = '''        # ours v21-H76: bitsandbytes for the reader subprocess only (A's cell 9 installs nothing: two same-byte wheels -> pip ResolutionImpossible)
        _qbnb = '/kaggle/temp/q38r_bnb'
        _qwhl = sorted(_qg.glob('/kaggle/input/**/bitsandbytes-*.whl', recursive=True))
        _qbnb_info = dict(wheels=len(_qwhl), wheel=_qwhl[0] if _qwhl else None, target=_qbnb)
        if _qwhl and not os.path.isdir(os.path.join(_qbnb, 'bitsandbytes')):
            _qpip = _qs.run([_qsys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--disable-pip-version-check', '-q',
                             '--target', _qbnb, _qwhl[0]], capture_output=True, text=True)
            _qbnb_info.update(pip_rc=_qpip.returncode, pip_err=_qpip.stderr[-300:])
        _qbnb_info['installed'] = os.path.isdir(os.path.join(_qbnb, 'bitsandbytes'))
        _qenv = dict(os.environ, PYTHONPATH=_qbnb + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
        _qenv['PYTORCH_CUDA_ALLOC_CONF'] = 'garbage_collection_threshold:0.8'   # ours v21-H76 P75c (R55): P75b nvidia-smi peak 14,885 MiB > 14,336 (cache)
        print('Q38R bnb for the reader:', _qbnb_info, flush=True)
'''


# the bytes P75b (ntl-v21-h76-q38rp75b v1) ran; P75c/d added the alloc-conf line, which left the peak the same (14,885 / 14,849 MiB) and
# was slower, so the build carries these.
BNB_SNIPPET_P75B = BNB_SNIPPET.replace("""        _qenv['PYTORCH_CUDA_ALLOC_CONF'] = 'garbage_collection_threshold:0.8'   # ours v21-H76 P75c (R55): P75b nvidia-smi peak 14,885 MiB > 14,336 (cache)
""", '')


def fake_wheel(path):
    """CPU tests only: a py3-none-any stand-in for the bitsandbytes 0.50.2 wheel (bitsandbytes/__init__.py + dist-info)."""
    import base64, hashlib, zipfile
    files = {'bitsandbytes/__init__.py': "__version__ = '0.50.2'\n",
             'bitsandbytes-0.50.2.dist-info/METADATA': 'Metadata-Version: 2.1\nName: bitsandbytes\nVersion: 0.50.2\n',
             'bitsandbytes-0.50.2.dist-info/WHEEL': 'Wheel-Version: 1.0\nGenerator: h76\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    rec = []
    for n, s in files.items():
        d = base64.urlsafe_b64encode(hashlib.sha256(s.encode()).digest()).rstrip(b'=').decode(); rec.append(f'{n},sha256={d},{len(s.encode())}')
    rec.append('bitsandbytes-0.50.2.dist-info/RECORD,,')
    with zipfile.ZipFile(path, 'w') as z:
        for n, s in files.items():
            z.writestr(n, s)
        z.writestr('bitsandbytes-0.50.2.dist-info/RECORD', '\n'.join(rec) + '\n')
