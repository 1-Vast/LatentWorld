import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mapping', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.atlas, allow_pickle=False) as bundle:
        genes = bundle['genes'].astype(str).tolist()
    measured = set(genes)
    groups = {}
    with args.mapping.open(encoding='utf-8', newline='') as stream:
        for gene, pathway, _, name, evidence, species in csv.reader(stream, delimiter='\t'):
            if species == 'Homo sapiens' and gene.startswith('ENSG') and evidence != 'IEA':
                groups.setdefault((pathway, name), set()).add(gene.split('.')[0])
    candidates = sorted(((-len(members & measured) / len(members), key, members)
                         for key, members in groups.items() if 30 <= len(members & measured) <= 250
                         and len(members & measured) / len(members) >= 0.2), key=lambda row:(row[0],row[1]))
    selected = []
    for ratio, key, members in candidates:
        covered = members & measured
        if all(len(covered & previous) / len(covered | previous) <= 0.5 for _,previous,_ in selected):
            selected.append((key, covered, len(members)))
            if len(selected) == 8:
                break
    if len(selected) != 8:
        raise ValueError('Eight eligible pathways required')
    args.out.mkdir(parents=True, exist_ok=False)
    matrix = np.array([[gene in members for _,members,_ in selected] for gene in genes], dtype=np.float32)
    np.save(args.out/'programs.npy', matrix)
    with args.mapping.open('rb') as source:

        digest = sha256()
        for block in iter(lambda: source.read(4*1024*1024), b''):
            digest.update(block)
    manifest = {'mapping_sha256':digest.hexdigest(),'atlas_sha256':sha256(args.atlas.read_bytes()).hexdigest(),
                'gene_order':genes,'programs':[{'id':key[0],'name':key[1],'members':sorted(members),'source_size':size}
                  for key,members,size in selected]}
    (args.out/'program_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__':
    main()

