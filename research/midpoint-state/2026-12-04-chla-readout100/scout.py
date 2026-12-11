"""Inspect candidate paper methods and public source manifests on the research server."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,re,requests
from xml.etree import ElementTree as E
raw=Path('raw');raw.mkdir(exist_ok=True)
def run(pmc):
    url='https://www.ebi.ac.uk/europepmc/webservices/rest/'+pmc+'/fullTextXML'
    for attempt in range(2):
        try:
            r=requests.get(url,timeout=25);r.raise_for_status();x=E.fromstring(r.content);break
        except (ValueError,E.ParseError,requests.RequestException):
            if attempt:return
    (raw/(pmc+'.xml')).write_bytes(r.content)
    def txt(n):return ' '.join(''.join(n.itertext()).split())
    print(pmc,[(n.tag,n.attrib) for n in x.iter('media')][:14],flush=True)
    for f in x.iter('fig'):
        s=txt(f)
        if pmc=='PMC9746806' or (pmc=='PMC11068778' and f.attrib.get('id') in ['Fig1','Fig2']) or (pmc=='PMC9794691' and f.attrib.get('id')=='Fig1'):
            print(pmc,s[:2200])
    for sec in x.iter('sec'):
        if (sec.findtext('title') or '').lower() in ['data availability','drug screening','rna sequencing']:
            print(pmc,txt(sec)[:1000])
with ThreadPoolExecutor(4) as ex:list(ex.map(run,['PMC9746806','PMC11068778','PMC9794691','PMC13700283']))

