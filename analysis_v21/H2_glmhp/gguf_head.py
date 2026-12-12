"""v21-H2: print GGUF metadata KV (non-array values, array lengths) and tensor infos of a GGUF file. Pure parsing, no model code."""
import struct, sys
from collections import Counter
GT = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',
      16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0',39:'MXFP4'}
f = open(sys.argv[1], 'rb')
def u(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
def s(): n = u('Q'); return f.read(n).decode('utf-8', 'replace')
SZ = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t in SZ: return u(SZ[t])
    if t == 8: return s()
    if t == 9:
        et = u('I'); n = u('Q')
        if et == 8:
            for _ in range(n): s()
        else: f.seek(struct.calcsize('<' + SZ[et]) * n, 1)
        return f'<array type {et} len {n}>'
    raise ValueError(t)
assert f.read(4) == b'GGUF'; ver = u('I'); nt = u('Q'); nkv = u('Q')
print('version', ver, 'tensors', nt, 'kv', nkv)
for _ in range(nkv):
    k = s(); t = u('I'); v = val(t)
    print(' ', k, '=', v if not isinstance(v, str) or len(v) < 300 else v[:300] + '...')
cnt = Counter(); names = []
for _ in range(nt):
    n = s(); nd = u('I'); dims = [u('Q') for _ in range(nd)]; tt = u('I'); off = u('Q')
    cnt[GT.get(tt, tt)] += 1; names.append((n, dims, GT.get(tt, tt)))
print('tensor types', dict(cnt))
for x in names[:40]: print('  T', x)
