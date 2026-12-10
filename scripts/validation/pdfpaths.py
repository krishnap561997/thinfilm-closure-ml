"""Minimal PDF content-stream interpreter: paths (with CTM, colour, dash, op) and text (position, string)."""
import re, sys, json
TOK = re.compile(rb'\((?:\\.|[^\\)])*\)|\[|\]|<<|>>|/[^\s/\[\]()<>]+|[-+]?\d*\.?\d+|[A-Za-z\'"*]+[0-9]?\*?')
def mul(a, b):  # a then b (PDF row-vector convention): result = a x b
    return [a[0]*b[0]+a[1]*b[2], a[0]*b[1]+a[1]*b[3], a[2]*b[0]+a[3]*b[2], a[2]*b[1]+a[3]*b[3],
            a[4]*b[0]+a[5]*b[2]+b[4], a[4]*b[1]+a[5]*b[3]+b[5]]
def ap(m, x, y): return (m[0]*x+m[2]*y+m[4], m[1]*x+m[3]*y+m[5])
def run(c):
    st = []; ctm = [1,0,0,1,0,0]; gs = dict(ctm=ctm, sc=(0,), fc=(0,), w=1, dash=''); stack = []
    paths, texts, cur = [], [], []; tm = tl = [1,0,0,1,0,0]; arr = None
    for t in TOK.findall(c):
        if t == b'[': arr = []; continue
        if t == b']': st.append(arr); arr = None; continue
        if arr is not None:
            arr.append(t); continue
        if re.fullmatch(rb'[-+]?\d*\.?\d+', t): st.append(float(t)); continue
        if t[:1] in (b'(', b'/'): st.append(t); continue
        op = t.decode('latin-1'); a = st; st = []
        g = gs
        if op == 'q': stack.append(dict(g)); 
        elif op == 'Q': gs = stack.pop() if stack else g
        elif op == 'cm': g['ctm'] = mul(a[-6:], g['ctm'])
        elif op == 'm': cur.append([ap(g['ctm'], a[-2], a[-1])])
        elif op == 'l': cur[-1].append(ap(g['ctm'], a[-2], a[-1])) if cur else None
        elif op == 'c': cur[-1].append(ap(g['ctm'], a[-2], a[-1])) if cur else None
        elif op in ('v', 'y'): cur[-1].append(ap(g['ctm'], a[-2], a[-1])) if cur else None
        elif op == 're':
            x, y, w, h = a[-4:]; cur.append([ap(g['ctm'], x, y), ap(g['ctm'], x+w, y), ap(g['ctm'], x+w, y+h), ap(g['ctm'], x, y+h), ap(g['ctm'], x, y)])
        elif op in ('S', 's', 'f', 'F', 'f*', 'B', 'B*', 'b', 'b*', 'n'):
            if op != 'n':
                for p in cur: paths.append(dict(op=op, pts=p, sc=g['sc'], fc=g['fc'], w=g['w'], dash=g['dash']))
            cur = []
        elif op in ('SCN', 'SC', 'RG', 'G', 'K'): g['sc'] = tuple(x for x in a if isinstance(x, float))
        elif op in ('scn', 'sc', 'rg', 'g', 'k'): g['fc'] = tuple(x for x in a if isinstance(x, float))
        elif op == 'w': g['w'] = a[-1]
        elif op == 'd': g['dash'] = str(a[0]) if a else ''
        elif op == 'BT': tm = tl = [1,0,0,1,0,0]
        elif op == 'Tm': tm = tl = a[-6:]
        elif op in ('Td', 'TD'): tl = mul([1,0,0,1,a[-2],a[-1]], tl); tm = tl
        elif op in ('Tj', "'", 'TJ'):
            s = a[-1]
            if isinstance(s, list): s = b''.join(x[1:-1] for x in s if isinstance(x, bytes) and x[:1] == b'(')
            else: s = s[1:-1]
            x, y = ap(mul(tm, g['ctm']), 0, 0)
            texts.append(dict(x=x, y=y, s=s.decode('latin-1')))
    return paths, texts
if __name__ == '__main__':
    p, t = run(open(sys.argv[1], 'rb').read())
    json.dump(dict(paths=p, texts=t), open(sys.argv[2], 'w'))
    print(len(p), 'paths', len(t), 'texts')
