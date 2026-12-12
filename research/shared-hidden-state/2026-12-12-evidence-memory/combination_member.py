"""Read only the last NCI table and the ZIP directory of the 4135059 deposit."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.request import Request,urlopen
from zipfile import ZipFile


HERE=Path('incoming/function')
DEST=HERE/'NCI-ALMANAC_subset_555300.csv'
RECEIPT=HERE/'almanac_member.json'
URLS=['https://zenodo.org/api/records/4135059/files/comboFM_data.zip/content',
      'https://zenodo.org/records/4135059/files/comboFM_data.zip?download=1']
START,SIZE=416258646,420052808
MEMBER='comboFM_data/'+DEST.name


def region(url):
    headers={'Range':f'bytes={START}-{SIZE-1}','Accept-Encoding':'identity'}
    with urlopen(Request(url,headers=headers),timeout=150) as handle:
        assert handle.status==206 and handle.headers['Content-Range']==f'bytes {START}-{SIZE-1}/{SIZE}'
        assert int(handle.headers['Content-Length'])==SIZE-START
        assert handle.headers.get('Content-Encoding','identity')=='identity'
        data=handle.read(SIZE-START)
    assert len(data)==SIZE-START
    # zipfile corrects offsets from the size and position of the central directory.
    with ZipFile(BytesIO(data)) as z:
        assert len(z.infolist())==172
        item=z.getinfo(MEMBER)
        assert sum(k.filename==MEMBER for k in z.infolist())==1
        assert item.header_offset==0 and item.compress_type==8
        assert (item.file_size,item.compress_size,item.CRC)==(29421568,3773185,0xd0d90404)
        table=z.read(item)   # decompression validates the directory CRC
    assert len(table)==29421568 and table.count(b'\n') in (555300,555301)
    report=dict(member=MEMBER,crc32='d0d90404',size=len(table),sha256=sha256(table).hexdigest(),
                range_sha256=sha256(data).hexdigest(),segment_bytes=len(data),archive_size=SIZE,
                archive_md5_verified=False,source=url.split('?')[0])
    return table,report


if __name__=='__main__':
    k=int(sys.argv[1])
    if k==0:
        assert not DEST.exists() and not RECEIPT.exists()
        payload,report=region(URLS[k])
        with DEST.open('xb') as f:
            f.write(payload)
        with RECEIPT.open('x') as f:
            json.dump(report,f,indent=2,sort_keys=True)
    else:
        assert k==1
        payload,report=region(URLS[k])
        other=json.loads(RECEIPT.read_text())
        assert payload==DEST.read_bytes() and all(other[key]==v for key,v in report.items() if key!='source')
        with Path('evidence/combination_member.json').open('x') as f:
            json.dump(dict(first=other,second=report,identical=True),f,indent=2,sort_keys=True)
    print(report)
    print(payload.split(b'\n',1)[0][:150])
