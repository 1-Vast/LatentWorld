"""Audit the GSE114412 cell-to-batch join and projected assay panel before scoring."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys


def audit(metadata, counts, axis, stage, manifest, full=False):
    wanted = {(r['batch'], r['time']) for r in manifest['rows'] if r['stage'] == stage}
    with gzip.open(metadata, 'rt') as f:
        cells = {}
        for row in csv.DictReader(f, delimiter='\t'):
            barcode = row['library.barcode']
            assert barcode not in cells
            cells[barcode] = (int(row['Differentiation']), int(row['CellWeek']))
    cell_groups = Counter(cells.values())
    with axis.open() as f:
        symbols = [r['symbol'] for r in csv.DictReader(f, delimiter='\t')]
    assert len(symbols) == 2048
    with gzip.open(counts, 'rt') as f:
        columns = f.readline().rstrip('\n').split('\t')
        assert columns[0].startswith('library.barcode')
        counts_per_symbol = Counter(columns[1:])
        panel_counts = Counter(symbols)
        measurable = [s for s in symbols if s and counts_per_symbol[s] == panel_counts[s] == 1]
        assert measurable
        seen = set()
        covered = Counter()
        for raw in f:
            if not full and len(seen) >= 256:
                break
            line = raw.rstrip('\n').split('\t')
            assert len(line) == len(columns), len(line)
            barcode = line[0]
            assert barcode not in seen
            seen.add(barcode)
            if barcode in cells:
                covered[cells[barcode]] += 1
    return dict(stage=stage, metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
                metadata_cells=len(cells), expected_groups=[list(key) for key in sorted(wanted)],
                metadata_groups=[dict(batch=k[0], time=k[1], cells=v) for k,v in sorted(cell_groups.items())],
                missing_metadata_groups=[list(key) for key in sorted(wanted-set(cell_groups))],
                matrix_full=full, raw_genes=len(columns)-1, uniquely_mapped_genes=len(measurable),
                inspected_matrix_rows=len(seen), inspected_rows_in_metadata=sum(covered.values()),
                joined_counts=[dict(batch=k[0], time=k[1], cells=v) for k,v in sorted(covered.items())])


if __name__ == '__main__':
    metadata, counts, axis, manifest, output = map(Path, sys.argv[1:6])
    report = audit(metadata, counts, axis, int(sys.argv[6]), json.loads(manifest.read_text()), '--full' in sys.argv[7:])
    output.write_text(json.dumps(report, indent=2) + '\n')
