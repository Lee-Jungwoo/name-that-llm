"""v21-H69 diagnostic (after results, 판정 밖): M10 / OVO10 alone on Bn and Cq with q38r4 removed from the OVO features
(Bn has no q38 cell, so OVO's q38r4 column brings q38r in through the side door)."""
import sys
from pathlib import Path
sys.argv = [sys.argv[0], 'test']; sys.path.insert(0, str(Path(__file__).resolve().parent))
import stack_h69 as S
S.FEATR = [f for f in S.FEATR if f[0] != 'q38r4']; print('OVO features without q38r4:', [f[0] for f in S.FEATR], flush=True)
for b, X in (('Bn', S.Bn), ('Cq', S.Cq)):
    p0 = X.argmax(1)
    Zo, _ = S.ovo(X, X, S.K10); print(b, 'OVO10 alone (no q38r4)', S.fmt(S.paired(p0, Zo.argmax(1))), flush=True)
    lab, _ = S.run69(X, 'hier', ovo_pairs=S.K10); print(b, 'M10 (no q38r4 in OVO)', S.fmt(S.paired(p0, lab)), flush=True)
