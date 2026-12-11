"""Extract selected cells from the published, column-sorted Matrix Market file."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def read_axis(path, field, delimiter=','):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return [row[field] for row in csv.DictReader(stream, delimiter=delimiter)]


def extract(matrix, genes, cells, panel, selected):
    if len(set(genes)) != len(genes) or len(set(cells)) != len(cells):
        raise ValueError('Published matrix axes must contain unique identifiers')
    if len(set(selected)) != len(selected):
        raise ValueError('Selected cell identifiers must be unique')
    positions = {cell: index for index, cell in enumerate(cells, 1)}
    slots = {positions[cell]: index for index, cell in enumerate(selected)}
    gene_index = {gene: index for index, gene in enumerate(genes, 1)}
    panel_columns = {}
    for index, name in enumerate(panel):
        if name in gene_index:
            panel_columns.setdefault(gene_index[name], []).append(index)
    totals = np.zeros(len(selected), dtype=np.float64)
    values = np.zeros((len(selected), len(panel)), dtype=np.float64)
    with matrix.open('rb') as stream:
        if stream.readline().split() != [b'%%MatrixMarket', b'matrix', b'coordinate', b'real', b'general']:
            raise ValueError('Unexpected Matrix Market header')
        shape = next(line for line in stream if not line.startswith(b'%'))
        n_genes, n_cells, expected = map(int, shape.split())
        if (n_genes, n_cells) != (len(genes), len(cells)):
            raise ValueError('Matrix dimensions disagree with the published axes')
        count = column = 0
        for line in stream:
            if not line.endswith(b'\n'):
                break
            gene, next_column, value = line.split()
            gene, next_column = int(gene), int(next_column)
            if not (1 <= gene <= n_genes and max(1, column) <= next_column <= n_cells):
                raise ValueError(f'Invalid or out-of-order coordinate at entry {count + 1}')
            column = next_column
            count += 1
            slot = slots.get(column)
            if slot is not None:
                value = float(value)
                if value < 0 or not math.isfinite(value):
                    raise ValueError(f'Invalid selected-cell count at entry {count}')
                totals[slot] += value
                for index in panel_columns.get(gene, ()):
                    values[slot, index] += value
    receipt = dict(matrix_shape=[n_genes, n_cells], entries=count, declared_entries=expected,
                   complete=count == expected, last_column=column, selected_cells=len(selected),
                   selected_complete_columns=sum(index < column or count == expected for index in slots),
                   mapped_panel_columns=sum(map(len, panel_columns.values())))
    return values, totals, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix', type=Path)
    parser.add_argument('genes', type=Path)
    parser.add_argument('barcodes', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument('selection', type=Path, help='CSV with a barcode column')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    genes = read_axis(args.genes, 'gene')
    cells = read_axis(args.barcodes, 'barcode')
    panel = read_axis(args.panel, 'symbol', '\t')
    selected = read_axis(args.selection, 'barcode')
    values, totals, receipt = extract(args.matrix, genes, cells, panel, selected)
    print(json.dumps(receipt), flush=True)
    if not receipt['complete'] or np.any(totals <= 0):
        raise SystemExit('Expression export requires the full matrix and positive selected-cell totals')
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, counts=values, library_totals=totals,
                            cells=np.asarray(selected), genes=np.asarray(panel))


if __name__ == '__main__':
    main()
