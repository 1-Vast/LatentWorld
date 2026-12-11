import io, json, re, struct, subprocess, zipfile, zlib
from pathlib import Path
from xml.etree import ElementTree as ET

N=25737681
URL='https://s3.amazonaws.com/pmc-oa-opendata/PMC10189188.1/mmc1.xlsx'


def fetch(l,r):
    q=subprocess.run(['curl','-fsSL','--range',f'{l}-{r}','--max-time','35',URL],capture_output=True,check=True)
    assert len(q.stdout)==r-l+1
    return q.stdout


def inflate_first(offset,raw):
    v=struct.unpack_from('<I5H3I2H',raw,offset);sz,nl,ex=v[7],v[-2],v[-1]
    name=raw[offset+30:offset+30+nl].decode()
    b=offset+30+nl+ex
    return name,zlib.decompressobj(-15).decompress(raw[b:b+sz],3000000)


def main():
    # Inspect the original XLSX central directory and first compressed worksheet records.
    tail=Path('tail2.bin').read_bytes()
    view=io.BytesIO();view.seek(N-len(tail));view.write(tail)
    book=zipfile.ZipFile(view); files={x.filename:x for x in book.infolist()}
    src=Path('mmc1.xlsx').read_bytes()
    w=files['xl/workbook.xml']
    _,meta=inflate_first(w.header_offset,src)
    sheets=[c.get('name') for c in ET.fromstring(meta).findall('.//{*}sheet')]
    def part(name):
        z=files[name].header_offset
        if z+8192<=len(src):return inflate_first(z,src)[1]
        if name=='xl/sharedStrings.xml' and z<N-len(tail):
            return inflate_first(0,fetch(z,N-len(tail)-1)+tail)[1]
        return inflate_first(0,fetch(z,min(z+8191,N-1)))[1]
    sh=part('xl/worksheets/sheet1.xml').decode()
    ss=part('xl/sharedStrings.xml').decode()
    row=re.search(r'<row[^>]* r="1"[^>]*>(.*?)</row>',sh)
    tags=re.findall(r'<c\b[^>]*?t="s"[^>]*>\s*<v>(\d+)</v>',row[1])
    strings=[re.sub('<[^>]*>','',s) for s in re.findall(r'<si>(.*?)</si>',ss)]
    cols=[strings[int(i)] for i in tags]
    assert cols and not any('PDAC' in v for v in cols)
    out={'S1_sheets':sheets,'S1_stored_columns':cols,'S1_original_bytes':N,'S1_index_verified_entries':len(files)}
    for nm in ['mmc2.xlsx','mmc3.xlsx','mmc4.xlsx']:
        with zipfile.ZipFile(nm) as z:
            assert z.testzip() is None
            r=ET.fromstring(z.read('xl/workbook.xml'))
            out[nm]=[s.get('name') for s in r.findall('.//{*}sheet')]
    Path('supplement-columns.json').write_text(json.dumps(out,indent=2))
    print(out)


if __name__=='__main__':
    main()

