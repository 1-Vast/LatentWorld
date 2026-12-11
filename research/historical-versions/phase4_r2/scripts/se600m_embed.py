"""Load the published SE-600M safetensors snapshot in the upstream encoder."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import anndata
import numpy as np
from omegaconf import OmegaConf
from safetensors.torch import load_file
import torch
from torch import nn

from state.emb.inference import Inference
from state.emb.nn.model import StateEmbeddingModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--vectors', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    clock = perf_counter()
    cfg = OmegaConf.load(args.model / 'config.yaml')
    c = cfg.model
    dims = cfg.tokenizer.token_dim
    state = load_file(args.model / 'model.safetensors')
    proteins = torch.load(args.model / 'protein_embeddings.pt', weights_only=True, map_location='cpu')
    table = torch.stack(list(proteins.values()))
    torch.testing.assert_close(table, state['pe_embedding.weight'], rtol=0, atol=0)
    network = StateEmbeddingModel(dims, c.emsize, c.nhead, c.d_hid, c.nlayers, c.output_dim, cfg=cfg)
    network.pe_embedding = nn.Embedding.from_pretrained(table)
    network.load_state_dict(state, strict=True)
    del state
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    precision = torch.bfloat16 if device == 'cuda' else torch.float32
    network.to(device=device, dtype=precision).eval().requires_grad_(False)
    inference = Inference(cfg=cfg, protein_embeds=proteins)
    inference.init_from_model(network, proteins)
    data = anndata.read_h5ad(args.input, backed='r')
    ids = data.obs_names.tolist()
    data.file.close()
    inference.encode_adata(str(args.input), str(args.output), batch_size=16)
    scored = anndata.read_h5ad(args.output)
    embedding = scored.obsm['X_emb']
    if ids != scored.obs_names.tolist() or not np.isfinite(embedding).all():
        raise ValueError('Invalid embedding row alignment or nonfinite values')
    if args.vectors:
        np.save(args.vectors, embedding[:, :c.output_dim], allow_pickle=False)
    print(json.dumps(dict(rows=len(ids),embedding_shape=list(embedding.shape),device=device,
                          precision=str(precision),torch=str(torch.__version__),seconds=perf_counter()-clock)))


if __name__ == '__main__':
    main()

