"""Stdlib text extraction from a PDF (FlateDecode content streams, Tj/TJ). Usage: python pdftext.py in.pdf > out.txt"""
import re, sys, zlib
data = open(sys.argv[1], 'rb').read()
out = []
for m in re.finditer(rb'stream\r?\n', data):
    s = m.end(); e = data.find(b'endstream', s)
    try: d = zlib.decompress(data[s:e])
    except Exception:
        try: d = zlib.decompressobj().decompress(data[s:e])
        except Exception: continue
    if b'BT' not in d: continue
    txt = []
    for blk in re.findall(rb'BT(.*?)ET', d, re.S):
        for t in re.finditer(rb'\[(.*?)\]\s*TJ|\((.*?)(?<!\\)\)\s*Tj|(T\*|Td|TD|\')', blk, re.S):
            if t.group(1) is not None:
                parts = []
                for p in re.finditer(rb'\(((?:\\.|[^\\)])*)\)|(-?\d+\.?\d*)', t.group(1)):
                    if p.group(1) is not None: parts.append(p.group(1))
                    elif float(p.group(2)) < -200: parts.append(b' ')
                txt.append(b''.join(parts))
            elif t.group(2) is not None: txt.append(t.group(2))
            else: txt.append(b'\n')
        txt.append(b'\n')
    s = b''.join(txt)
    s = re.sub(rb'\\([()\\])', rb'\1', s)
    out.append(s.decode('latin-1'))
print('\n'.join(out))
