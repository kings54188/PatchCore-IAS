#!/usr/bin/env python3
"""Final wording cleanups: Arm -> 方案, figure-note captions, table-of-contents field refresh targets."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patch_lib import Doc
from docxapi import w, XML_SPACE
import omml

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'

# figure notes with the V2 wording (frozen captions stay as V1)
NOTE_64 = ('注：(a) 原图、GT 与中心框；(b) 方案 A；(c) 方案 B；(d) 方案 C 及共同色标。'
           'grid/test/glue/008.png，中心覆盖 0%；A/B/C 单图 Full AP 为 0.0023/0.6628/0.6519。'
           '三种热图使用共同色标。')
NOTE_65 = ('注：(a) 原图与 GT；(b) 方案 A；(c) 方案 B；(d) 方案 C 及共同色标。'
           'screw/test/scratch_head/007.png，中心覆盖 100%；A/B/C 单图 Full AP 为 '
           '0.7033/0.0464/0.2724。')
NOTE_C1 = ('注：(a) 全图 Pixel AP；(b) 正常–异常分数间隔（Margin）；(c) 建库时间（s）。'
           '蓝色为 1× 等容量（$M_C=M_A$），橙色为约 4× 固定比例（10%）；两种容量的结果来自'
           '不同实验批次。')
NOTE_C2 = ('注：(a) 图像 AUROC；(b) 全图 Pixel AP；(c) 全图 AU-PRO@0.30。蓝色为方案 A'
           '（224 中心裁剪），橙色为方案 C（256 重叠四窗口）；五类均为同一开发验证集。')
NOTE_C3 = ('注：(a) 原图与中心框；(b) 方案 A；(c) 方案 B；(d) 方案 C 及共同色标。'
           'cable/test/good/051.png 为正常图，GT=0，单图 Full AP 均不适用，以「—」表示；'
           '方案 A/B/C 图像得分分别为 3.8913/3.3519/4.1224。三种热图使用共同色标。')

CAP_C1 = '图C1 方案 C 在 1× 等容量与 10%（约 4×）容量配置下的性能对照'
CAP_C2 = '图C2 五类对象上方案 A 与方案 C 主要检测和定位指标对比'
CAP_C3 = '图C3 cable 最高分正常样本与窄分离间隔分析案例'


def set_paragraph_text_keep_math(p, text, ml):
    """Rewrite a note paragraph, keeping OMML for $...$ segments."""
    ppr = p.find(w('pPr'))
    for child in list(p):
        if child is not ppr:
            p.remove(child)
    parts = re.split(r'(\$[^$]+\$)', text)
    for part in parts:
        if not part:
            continue
        if part.startswith('$') and part.endswith('$') and len(part) > 2:
            p.append(ml(part[1:-1]))
        else:
            r = etree.SubElement(p, w('r'))
            r.append(etree.fromstring(
                '<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
                'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b w:val="0"/>'
                '<w:color w:val="000000"/><w:sz w:val="21"/></w:rPr>' % W))
            t = etree.SubElement(r, w('t'))
            t.text = part
            t.set(XML_SPACE, 'preserve')


def main():
    doc = Doc()
    ml = omml.element

    # ---- figure notes / captions in appendix C and 6.4.4
    targets = [
        (NOTE_64, '注：上排(a)原图、GT与中心框'),
        (NOTE_65, '注：上排(a)原图与GT'),
        (NOTE_C3, '注：上排(a)原图与中心框'),
        (NOTE_C1, '注：(a) Full Pixel AP；(b) Margin'),
        (NOTE_C2, '注：(a) Image AUROC；(b) Full Pixel AP'),
    ]
    for text, prefix in targets:
        i = doc.find_p(prefix=prefix)
        set_paragraph_text_keep_math(doc.kids[i], text, ml)
        print('note fixed:', prefix[:22])

    for cap_text, prefix in ((CAP_C1, '图C1 Arm C'), (CAP_C2, '图C2 五类对象上 Arm A')):
        i = doc.find_p(prefix=prefix)
        doc.replace_text(i, cap_text)
        print('caption fixed:', cap_text[:24])
    i = doc.find_p(prefix='图C3 cable 最高分正常样本')
    doc.replace_text(i, CAP_C3)

    # ---- 后台负载 wording in table 6.3 note
    i = doc.find_p(prefix='注：两版本测试均在同一本地主机')
    set_paragraph_text_keep_math(
        doc.kids[i],
        '注：两版本测试均在同一本地主机（i5-1155G7，14.9 GiB）完成；预测器调用耗时仅含图像裁剪与'
        '模型推理，不含排队、冷加载、渲染、落盘及 HTTP 传输；端到端耗时包含解码校验、推理、'
        '热图渲染、四张 PNG 落盘与 SQLite 提交。空闲状态下 V1.1 直接预测器调用耗时可达 '
        '0.599–0.771 s。', ml)
    print('表6.3 note tightened')

    doc.save()


if __name__ == '__main__':
    main()
