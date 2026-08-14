import pandas as pd
import numpy as np

genes = pd.read_csv("../dataPC/Run6/gene_list.txt", header=None).iloc[:,0].tolist()
gene_to_idx = {g: i for i, g in enumerate(genes)}  # dict para lookup O(1)
pairs = pd.read_csv('../data/gene_sl_gene.tsv', sep='\t')
pairs = pairs[(pairs['cell_line'] == 'MIAPaCa-2') | (pairs['cancer'].str.contains('pancreatic', case=False, na=False) )][['x_name', 'y_name']]

# Filtrar pares que están en nuestra lista de genes y convertir a índices
mask = pairs['x_name'].isin(gene_to_idx) & pairs['y_name'].isin(gene_to_idx)
pairs_filtered = pairs[mask].copy()
pairs_filtered['i'] = pairs_filtered['x_name'].map(gene_to_idx)
pairs_filtered['j'] = pairs_filtered['y_name'].map(gene_to_idx)

# Normalizar a (min, max) para evitar duplicados direccionales
pairs_filtered['i'], pairs_filtered['j'] = (
    np.minimum(pairs_filtered['i'], pairs_filtered['j']),
    np.maximum(pairs_filtered['i'], pairs_filtered['j'])
)

# Conjunto de pares positivos
existing_pairs = set(zip(pairs_filtered['i'], pairs_filtered['j']))

# Generar todos los pares (i, j) con j > i de golpe
n_genes = len(genes)
i_idx, j_idx = np.triu_indices(n_genes, k=1)  # todos los pares upper triangle

# Clasificar en pos/neg con operación vectorizada
is_pos = np.array([(i, j) in existing_pairs for i, j in zip(i_idx, j_idx)])

pos = np.column_stack([i_idx[is_pos],  j_idx[is_pos],  np.ones(is_pos.sum(),   dtype=int)])
neg = np.column_stack([i_idx[~is_pos], j_idx[~is_pos], np.zeros((~is_pos).sum(), dtype=int)])

np.save("../dataPC/Run6/pos_edge_binary.npy", pos)
np.save("../dataPC/Run6/neg_edge_binary.npy", neg)

print(f"Positivos (SL): {len(pos)}, Negativos: {len(neg)}")