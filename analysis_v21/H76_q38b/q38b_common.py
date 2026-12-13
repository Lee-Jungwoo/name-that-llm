"""v21-H76 (design 783faa2): code shared by the P75 probe notebook and the Av734q38b cell, so both run the same bytes.

BNB_SNIPPET: bitsandbytes for the q38r reader subprocess only. A's cell 9 passes every `bitsandbytes-*.whl` under /kaggle/input to
one `pip install` (two same-byte copies are attached -> pip ResolutionImpossible, nothing installed, output captured; H52 W), and the
Kaggle image has no bitsandbytes (H37 t41). The reader then cannot load the NF4 base. Here one wheel goes to its own --target folder and
only the reader's env sees it (PYTHONPATH), so the main process stays as in A. Indented for the `try:` block of the q38r cell; needs the
names _qg (glob), _qs (subprocess), _qsys (sys), os. Defines _qenv (env for the reader) and _qbnb_info (dict).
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
        print('Q38R bnb for the reader:', _qbnb_info, flush=True)
'''
