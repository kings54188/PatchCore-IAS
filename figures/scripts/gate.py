#!/usr/bin/env python3
"""Six-item acceptance gate for PatchCore_V2_clean."""
from __future__ import annotations
import json, re, subprocess, sys, zipfile
from pathlib import Path
from lxml import etree
from pypdf import PdfReader

ROOT = Path('/home/k/projects/exeriment')
DOCX = ROOT / 'PatchCore_V2_clean.docx'
PDF = ROOT / 'PatchCore_V2_clean.pdf'
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'

checks = []
def check(name, ok, detail):
    checks.append({'name': name, 'pass': bool(ok), 'detail': detail})
    print(('PASS' if ok else 'FAIL'), name, '|', str(detail)[:170])

z = zipfile.ZipFile(DOCX)
root = etree.fromstring(z.read('word/document.xml'))
body = root.find(W + 'body')
all_text = ''.join(t.text or '' for t in body.iter(W + 't'))

n = len(PdfReader(str(PDF)).pages)
def ptext(i):
    return subprocess.run(['pdftotext','-f',str(i+1),'-l',str(i+1),'-layout',str(PDF),'-'],
                          capture_output=True,text=True).stdout
pages = [ptext(i) for i in range(n)]
pdf_text = '\n'.join(pages)
norm = lambda s: re.sub(r'\s+','',s)
def last_line(t):
    for l in reversed(t.splitlines()):
        if l.strip(): return l.strip()
    return ''

# ---- 1 forbidden strings
bad = ['阀值','测试机 A','测试机 B','（自报）','后台负载','agg2_k256',
       '22883-22892','ζ=1.0','ACACACA','E1-0','早期版本中因缺少']
counts = {b: all_text.count(b) + norm(pdf_text).count(norm(b)) for b in bad}
check('1 禁词清零', all(v==0 for v in counts.values()), counts)

# ---- 2 front matter
body_start = next(i for i,p in enumerate(pages)
                  if norm('第1章绪论') in norm(p) and norm('河南工学院本科毕业设计') in norm(p) and i>3)
zh = next(i for i,p in enumerate(pages) if '摘要：' in p)
en = next(i for i,p in enumerate(pages) if 'Abstract:' in p)
toc = [i for i,p in enumerate(pages) if re.search(r'\.{10,}\s*\d+', p)]
front_ok = (en == zh+1 and last_line(pages[zh])=='I' and last_line(pages[en])=='II'
            and last_line(pages[toc[0]])=='III' and body_start == toc[-1]+1
            and last_line(pages[body_start])=='1')
check('2 前置页码/单页摘要', front_ok, {'zh':zh+1,'en':en+1,'toc':[i+1 for i in toc],
                                        'body':body_start+1,
                                        'tails':[last_line(pages[zh]),last_line(pages[en]),
                                                 last_line(pages[toc[0]]),last_line(pages[body_start])]})
# header only from body on
hdr = [i+1 for i,p in enumerate(pages) if '河南工学院本科毕业设计' in p]
check('2b 页眉仅正文起', hdr and min(hdr)==body_start+1 and len(hdr)==n-body_start,
      {'first_header_page':min(hdr) if hdr else None,'body_start':body_start+1,'count':len(hdr)})
# privacy
cover=pages[0]; residue={}
for lab in ['学院名称','专业','班级','学生姓名','学号','指导教师姓名','指导教师职称']:
    m=re.search(re.escape(lab)+r'\s*：\s*(\S*)', cover)
    residue[lab]=m.group(1) if m else ''
check('2c 封面留白', all(set(v.replace('_','').replace('＿','').strip())==set() for v in residue.values()), residue)
ack=norm(pages[-1]).replace(norm('河南工学院本科毕业设计（论文）'),'').replace(norm('致谢'),'')
ack=re.sub(r'\d+$','',ack)
check('2d 致谢空白', ack=='', {'residual':ack[:30]})

# ---- 3 images
blips=list(body.iter(A+'blip'))
rels=etree.fromstring(z.read('word/_rels/document.xml.rels'))
relmap={r.get('Id'):r.get('Target') for r in rels}
media=[relmap.get(b.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')) for b in blips]
import hashlib
swapped={'media/image14.png':'图6.2','media/image16.png':'图6.4','media/image17.png':'图6.5',
         'media/image18.png':'图C1','media/image19.png':'图C2','media/image20.png':'图C3'}
v2z=zipfile.ZipFile(ROOT/'PatchCore V2_re.docx')
v1z=zipfile.ZipFile(ROOT/'v2clean/baseline/PatchCore_V1_re.docx')
swap_ok=all(z.read('word/'+m)==v2z.read('word/'+m) for m in swapped)
kept=[m for m in media if m not in swapped]
keep_ok=all(z.read('word/'+m)==v1z.read('word/'+m) for m in kept)
check('3 图片替换正确', len(blips)==20 and swap_ok and keep_ok,
      {'images':len(blips),'swapped':list(swapped.values()),'kept':len(kept)})

# ---- 4 formulas
naked={p:len(re.findall(p,all_text)) for p in [r'\$',r'\\frac',r'\\sum',r'\\int',r'\\mathrm','~']}
omml=len(list(body.iter(M+'oMath')))
labels=['(2-1)','(2-2)','(2-3)','(4-1)','(4-2)','(4-3)','(4-4)']
label_pages={l:[i+1 for i,p in enumerate(pages) if l in p] for l in labels}
check('4 公式', all(v==0 for v in naked.values()) and omml>=44 and all(label_pages.values()),
      {'naked':naked,'omml':omml,'labels':label_pages})

# ---- 5 tables
tbls=list(body.iter(W+'tbl'))
bad_border=[]
for t in tbls:
    bd=t.find(W+'tblPr/'+W+'tblBorders')
    if bd is None: bad_border.append('no-borders'); continue
    vals={etree.QName(e).localname:e.get(W+'val') for e in bd}
    if vals.get('left')!='nil' or vals.get('right')!='nil' or vals.get('insideV')!='nil':
        bad_border.append(vals)
    grid=t.find(W+'tblGrid')
    width=sum(int(g.get(W+'w')) for g in grid.findall(W+'gridCol')) if grid is not None else 0
    if width>9074: bad_border.append(('overflow',width))
    if any(tr.find(W+'trPr/'+W+'cantSplit') is None for tr in t.findall(W+'tr')):
        bad_border.append('no-cantSplit')
check('5 三线表规范', not bad_border, {'tables':len(tbls),'issues':bad_border[:5]})

# ---- 6 blank pages (a page carrying a full-width figure is not an orphan)
reader = PdfReader(str(PDF))
img_counts = [len(reader.pages[i].images) for i in range(n)]
blank=[]; thin=[]
for i,p in enumerate(pages):
    nn=len(norm(p))
    if i == len(pages)-1:      # 致谢 is intentionally an empty body page
        continue
    has_fig = img_counts[i] > 0 or '图' in p
    if nn<120 and not has_fig: blank.append(i+1)
    elif nn<400 and not has_fig: thin.append(i+1)
check('6 无空白/孤页', not blank and not thin, {'blank':blank,'thin':thin,'pages':n})

res={'docx':str(DOCX),'pdf':str(PDF),'pages':n,'body_start':body_start+1,
     'total':len(checks),'passed':sum(1 for c in checks if c['pass']),'checks':checks}
(ROOT/'论文正式版初稿/gate.json').write_text(json.dumps(res,ensure_ascii=False,indent=1),encoding='utf-8')
print(json.dumps({'total':res['total'],'passed':res['passed'],'pages':n}))
sys.exit(0 if res['passed']==res['total'] else 1)
