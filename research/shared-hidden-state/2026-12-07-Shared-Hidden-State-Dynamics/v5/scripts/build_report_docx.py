"""Build the editable Chinese LW-STATE-007 report from its checked Markdown source."""
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def inline(paragraph, text):
    for part in re.split(r'(\*\*[^*]+\*\*|`[^`]+`)', text):
        if part.startswith('**'):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith('`'):
            paragraph.add_run(part[1:-1])
        else:
            paragraph.add_run(part)


def cell_text(cell, text, header):
    p = cell.paragraphs[0]
    p.style = 'Table Text'
    if re.fullmatch(r'[−–0-9.+×⁻→ ]+', text):
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    inline(p, text)
    if header:
        for run in p.runs:
            run.bold = True
        shading = OxmlElement('w:shd')
        shading.set(qn('w:fill'), 'E8EDF3')
        cell._tc.get_or_add_tcPr().append(shading)
        p.paragraph_format.keep_with_next = True


def make_table(document, rows):
    rows = [[text.strip() for text in row.strip('|').split('|')] for row in rows]
    data = [rows[0], *rows[2:]]
    n = len(rows[0])
    table = document.add_table(rows=len(data), cols=n)
    table.style = 'Light Shading Accent 1'
    table.autofit = False
    widths = (2.1, 2.2, 2.2) if n == 3 else (2.15, *[4.35 / (n - 1)] * (n - 1))
    if n == 3 and rows[0][1] == '状态':
        widths = (1.35, 1.45, 3.7)
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    for i, row in enumerate(data):
        trpr = table.rows[i]._tr.get_or_add_trPr()
        trpr.append(OxmlElement('w:cantSplit'))
        if i == 0:
            trpr.append(OxmlElement('w:tblHeader'))
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            cell.width = Inches(widths[j])
            cell_text(cell, text, i == 0)
            if 0 < i < len(data) - 1 and len(data) <= 5:
                cell.paragraphs[0].paragraph_format.keep_with_next = True
    after = document.add_paragraph()
    after.paragraph_format.space_after = Pt(0)
    after.paragraph_format.line_spacing = Pt(5)
    after.add_run(' ').font.size = Pt(4)


def main(source, output):
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    document.styles.add_style('Table Text', 1)
    for name, size in [('Normal', 12), ('Title', 18), ('Heading 1', 15), ('Table Text', 10.5), ('Footer', 9)]:
        style = document.styles[name]
        style.font.name = 'Times New Roman'
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(20, 25, 33)
        rfonts = style.element.get_or_add_rPr().rFonts
        rfonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
        for attr in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme'):
            rfonts.attrib.pop(qn('w:' + attr), None)
        style.paragraph_format.space_after = Pt(6 if name != 'Table Text' else 3)
        style.paragraph_format.line_spacing = 1.10
    document.styles['Heading 1'].paragraph_format.space_before = Pt(12)
    for element in document.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
        element.set(qn('w:val'), 'nil')
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    number = OxmlElement('w:fldSimple')
    number.set(qn('w:instr'), 'PAGE')
    footer._p.append(number)
    lines = source.read_text(encoding='utf-8').splitlines()
    assert '@@' not in '\n'.join(lines)
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('|'):
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith('|'):
                j += 1
            make_table(document, lines[i:j])
            i = j
            continue
        if line.startswith('# '):
            document.add_paragraph(line[2:], style='Title')
        elif line.startswith('## '):
            document.add_heading(line[3:], level=1)
        elif line:
            p = document.add_paragraph()
            inline(p, line)
        i += 1
    document.core_properties.title = 'LW-STATE-007 共享隐状态动力学实验报告'
    document.core_properties.subject = '预测性状态预训练、独立中态读出与共享动力学'
    document.save(output)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
