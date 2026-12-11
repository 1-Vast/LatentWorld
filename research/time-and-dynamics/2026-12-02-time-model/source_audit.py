"""Resolve survey records without copying article text or transferring dataset payloads."""
import concurrent.futures
import json
import re
from pathlib import Path
from urllib.parse import unquote,urlsplit
from html import unescape

import requests
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parent


def inspect(record):
    kind,number,label,url=record
    result=dict(kind=kind,number=number,label=label,url=url)
    try:
        doi=re.search(r"doi\.org/(10\..+)$",url)
        article=re.search(r"nature.com/articles/([^?]+)",url)
        pmc=re.search(r"/(PMC\d+)/",url)
        geo=re.search(r"acc=(GSE\d+)",url)
        if doi or article:
            ident=unquote(doi.group(1)) if doi else "10.1038/"+article.group(1)
            r=requests.get("https://api.crossref.org/works/"+ident,timeout=12);r.raise_for_status()
            m=r.json()["message"]; result.update(title=unescape(m["title"][0]),year=m["published"]["date-parts"][0][0],via="Crossref DOI")
        elif pmc:
            r=requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",params={"query":"PMCID:"+pmc.group(1),"format":"json"},timeout=12)
            r.raise_for_status(); m=r.json()["resultList"]["result"][0];result.update(title=m["title"],year=m.get("pubYear"),via="Europe PMC identifier")
        elif geo:
            r=requests.get(url+"&targ=self&form=text&view=full",timeout=12);r.raise_for_status()
            result.update(title=re.search(r"!Series_title = (.+)",r.text).group(1),via="GEO SOFT series")
        else:
            r=requests.get(url,timeout=12);r.raise_for_status()
            page=BeautifulSoup(r.content[:1_500_000],"html.parser")
            tag=page.select_one('meta[name="citation_title"],meta[property="og:title"]')
            title=tag.get("content") if tag else page.title.get_text(" ",strip=True)
            if any(word in title.lower() for word in ["cloudflare","just a moment","checking your browser"]):
                raise ValueError("browser challenge")
            result.update(title=title,via="publisher, author, or data-owner page")
    except Exception as exc:
        result.update(via="programmatic metadata unavailable",error=type(exc).__name__)
    return result


if __name__=="__main__":
    lines=(ROOT/"SURVEY.md").read_text(encoding="utf-8").splitlines()
    records=[];kind="paper"
    for line in lines:
        if line.startswith("## 18"):kind="data"
        hit=re.match(r"\|(\d+)\. \[([^\]]+)\]\((https?://[^)]+)\)",line)
        if hit: records.append((kind,int(hit[1]),hit[2],hit[3]))
    with concurrent.futures.ThreadPoolExecutor(6) as ex: checked=list(ex.map(inspect,records))
    (ROOT/"source_records.json").write_text(json.dumps(checked,indent=2,ensure_ascii=False),encoding="utf-8")
    print("Verified metadata",sum("title" in r for r in checked),"/",len(checked))
