"""Check explicitly recorded author symbols per CHLA bulk library against the fixed vocabulary."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyreadr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('raw', 'catalog', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    frame = pyreadr.read_r(str(args.raw/'all_raw_counts.rds'))[None].dropna(subset=['gene_symbol'])
    vocab = set(pd.read_csv(args.catalog, sep='\t', dtype=str).gene_symbol)
    union = set(frame.gene_symbol) & vocab
    signatures = set()
    missing = {}
    for sample, group in frame.groupby('sample_id', observed=True):
        symbols = set(group.gene_symbol)
        if group.raw_count_avg.isna().any():
            raise ValueError(f'Non-finite count in {sample}')
        signatures.add(hashlib.sha256('\n'.join(sorted(symbols)).encode()).hexdigest())
        missing[str(sample)] = sorted(union-symbols)
    result = dict(libraries=len(missing), union_native=len(union), full_library_symbol_signatures=len(signatures),
                  libraries_missing_union_symbols={k:v for k,v in missing.items() if v},
                  catalog_sha256=hashlib.sha256(args.catalog.read_bytes()).hexdigest())
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print('Compared', len(missing), 'libraries;', sum(bool(x) for x in missing.values()), 'have incomplete union support')


if __name__ == '__main__':
    main()
