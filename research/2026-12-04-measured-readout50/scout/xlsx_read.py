"""Read individual published workbook sheets without loading the entire workbook."""
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import posixpath
import sys


def catalogue(archive):
    wb = ET.fromstring(archive.read("xl/workbook.xml"))
    rel = {x.get("Id"):x.get("Target") for x in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
    ans = {}
    for sheet in wb.findall(".//{*}sheet"):
        key = next(v for k,v in sheet.attrib.items() if k.endswith("}id"))
        path = rel[key]
        ans[sheet.get("name")] = path.strip("/") if path.startswith("/") else posixpath.normpath("xl/" + path)
    return ans


def scan(path, name):
    with ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        with z.open(catalogue(z)[name]) as fp:
            for ev, row in ET.iterparse(fp, events=["end"]):
                if row.tag.split("}")[-1] != "row":
                    continue
                values = {}
                for c in row.findall("{*}c"):
                    v = c.findtext("{*}v")
                    if c.get("t") == "s" and v is not None:
                        v = shared[int(v)]
                    elif c.get("t") == "inlineStr":
                        v = "".join(c.itertext())
                    if v is not None:
                        values[c.get("r")]=v
                yield values
                row.clear()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    with ZipFile(path) as azi:
        print(catalogue(azi))
    if len(sys.argv)>2:
        sheet,limit = sys.argv[2], int(sys.argv[3])
        for idx, row in enumerate(scan(path,sheet)):
            if idx>=limit: break
            print(row)
