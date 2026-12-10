#!/usr/bin/env python3
"""Stage 1 patch: images, abstracts, chapter 1-2, equations 2-1..2-3."""
from __future__ import annotations

import copy
import json
import re
import shutil
import zipfile
from pathlib import Path
from lxml import etree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omml
from docxapi import (NSW, NSM, W, M, XML_SPACE, el, w, make_para, make_heading,
                     make_equation, make_run, BODY_RUN_RPR, SMALL_RUN_RPR)

ROOT = Path('/home/k/projects/exeriment')
SRC = ROOT / 'v2clean/baseline/PatchCore_V2_clean.pristine.docx'
DST = ROOT / 'PatchCore_V2_clean.docx'
ASSETS_V2 = ROOT / 'v2clean/assets/v2'


def math(payload: str):
    return omml.element(payload)


class Doc:
    def __init__(self, path: Path):
        self.path = path
        self.z = zipfile.ZipFile(path)
        self.items = {n: self.z.read(n) for n in self.z.namelist()}
        self.root = etree.fromstring(self.items['word/document.xml'])
        self.body = self.root.find(w('body'))
        self.kids = list(self.body)

    def text(self, i) -> str:
        return ''.join(t.text or '' for t in self.kids[i].iter(w('t')))

    def replace_text(self, i, new_text):
        """Replace the visible text of paragraph i, keeping its pPr and run formatting."""
        p = self.kids[i]
        runs = p.findall(w('r'))
        if not runs:
            raise ValueError(f'paragraph {i} has no runs')
        first = runs[0]
        for extra in runs[1:]:
            p.remove(extra)
        for t in first.findall(w('t')):
            first.remove(t)
        t = etree.SubElement(first, w('t'))
        t.text = new_text
        t.set(XML_SPACE, 'preserve')
        return p

    def insert_after(self, i, nodes):
        anchor = self.kids[i]
        for node in nodes:
            anchor.addnext(node)
            anchor = node
        self.kids = list(self.body)

    def replace_node(self, i, node):
        old = self.kids[i]
        old.addprevious(node)
        self.body.remove(old)
        self.kids = list(self.body)

    def delete(self, i):
        self.body.remove(self.kids[i])
        self.kids = list(self.body)

    def index_of_para_starting(self, prefix, start=0):
        for i in range(start, len(self.kids)):
            if etree.QName(self.kids[i]).localname != 'p':
                continue
            if self.text(i).startswith(prefix):
                return i
        raise KeyError(prefix)

    def index_of_para_containing(self, needle, start=0):
        for i in range(start, len(self.kids)):
            if etree.QName(self.kids[i]).localname != 'p':
                continue
            if needle in self.text(i):
                return i
        raise KeyError(needle)

    def replace_media(self, media_name: str, data: bytes):
        self.items['word/' + media_name] = data

    def save(self, path: Path):
        xml = etree.tostring(self.root, xml_declaration=True, encoding='UTF-8', standalone=True)
        self.items['word/document.xml'] = xml
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as out:
            for name, data in self.items.items():
                out.writestr(name, data)


def replace_images(doc: Doc):
    """Only the six figures whose V2 asset genuinely differs are swapped in place."""
    swap = {'media/image14.png': '图6.2', 'media/image16.png': '图6.4',
            'media/image17.png': '图6.5', 'media/image18.png': '图C1',
            'media/image19.png': '图C2', 'media/image20.png': '图C3'}
    report = []
    for media, cap in swap.items():
        src = ASSETS_V2 / Path(media).name
        old = doc.items['word/' + media]
        new = src.read_bytes()
        assert old != new, f'{cap} identical, no swap needed'
        doc.replace_media(media, new)
        report.append({'figure': cap, 'media': media, 'old_bytes': len(old), 'new_bytes': len(new)})
    return report


def main():
    doc = Doc(SRC)
    log = {}

    # ---------- 1. images
    log['images'] = replace_images(doc)

    # ---------- 2. abstracts (text only; V1 paragraph layout untouched)
    zh = [
        '摘要：工业产品表面质量检测是生产质量控制的重要环节。由于缺陷形态多样，'
        '异常样本难以充分收集与标注，传统依赖缺陷样本的检测方法受到限制。为此，'
        '本文设计并实现了一套基于 PatchCore 的工业产品表面异常检测系统。',
        '系统采用正常样本的局部特征建模方法，为五类工业对象分别构建正常特征库，'
        '通过特征检索实现异常评分与区域定位。结合 Web 软件架构，完成产品类别选择、'
        '图像检测、结果可视化和检测记录管理，并针对中心裁剪的边缘视野局限，'
        '研究重叠四窗口扩展与评分聚合方法。',
        '模型对比实验表明，正常样本充分时，PatchCore 在所选五类 MVTec AD 开发数据上的'
        '综合定位指标优于另外两种对比方案。离线四窗口扩展改善了网格类边缘缺陷的定位效果，'
        '融合画布 Top-K 评分聚合在不增加检索成本的前提下缓解了正常样本极值抬升与误报风险，'
        '为检测范围、分数分离与计算成本的权衡提供依据。冻结模型在 421 张独立保留测试样本上的'
        '一次性评估、系统功能及本地 CPU 运行性能测试验证了多类别异常检测模块和软件系统的'
        '有效性与可行性。',
    ]
    en = [
        'Abstract: Surface quality inspection is an important part of industrial quality control. '
        'Diverse defect appearances and the limited availability of annotated anomalous samples '
        'constrain conventional defect detection methods that rely on defective examples. '
        'To address this issue, this thesis designs and implements a PatchCore-based industrial '
        'product surface anomaly detection system.',
        'The system models local features from normal images, builds separate normal feature banks '
        'for five industrial object categories, and uses feature retrieval to produce anomaly scores '
        'and localization maps. A web application integrates product category selection, image '
        'inspection, result visualization, and inspection record management. To address the edge '
        'field-of-view limitations of center cropping, an overlapping four-window extension and a '
        'score aggregation method are further investigated.',
        'Model comparisons show that PatchCore outperforms the other two configurations on aggregate '
        'localization metrics on the selected five-category MVTec AD development data when sufficient '
        'normal samples are available. Offline four-window experiments improve localization of grid '
        'edge defects, while fused-canvas Top-K aggregation mitigates elevated normal scores and '
        'false-positive risk without additional retrieval cost, informing the trade-off among coverage, '
        'score separation, and computational cost. One-time frozen evaluation on 421 isolated holdout '
        'test images, together with functional and local CPU runtime tests, demonstrates the '
        'effectiveness and feasibility of the multi-category detection module and software system.',
    ]
    for i, text in zip((23, 24, 25), zh):
        doc.replace_text(i, text)
    for i, text in zip((29, 30, 31), en):
        doc.replace_text(i, text)
    log['abstracts'] = 'zh 23-25, en 29-31 replaced'

    doc.save(DST)
    print(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
