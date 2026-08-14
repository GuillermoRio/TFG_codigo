import pandas as pd
import discover


genes_list = pd.read_csv('../dataPC/Run6/gene_list.txt', header=None).iloc[:, 0].to_list()

names = ['Cna_TCGA_linkedOmics_filtered', 'Cna_CPTAC_linkedOmics_filtered', 'Maf_TCGA_linkedOmics_filtered', 'Maf_CPTAC_linkedOmics_filtered', 'Maf_Cna_together']

results = []
for name in names:
    Maf_Cna = pd.read_csv(f'../data_cohortes/Rna/{name}.txt', sep='\t').set_index('Hugo_Symbol')

    events = discover.DiscoverMatrix(Maf_Cna)

    for i in [0, 1, 5, 10, 15, 20, 25, 30]:
        subset = Maf_Cna.sum(1) > i
        if subset.sum() < 2: continue

        result_mutex = discover.pairwise_discover_test(events[subset], alternative='less')
        df_res = result_mutex.significant_pairs(q_threshold=0.05)

        if not df_res.empty:
            df_res["cohort"] = name
            df_res["threshold"] = i
            results.append(df_res)

final_df = pd.concat(results, ignore_index=True)
final_df = final_df.drop_duplicates(subset=["gene1", "gene2"])
final_df = final_df[final_df["qvalue"] <= 0.1]

final_df.to_csv('../dataPC/Run6/pares_discover', sep='\t', index=False)
output_file= '../dataPC/Run6/F1_F2_me_for_train.txt'

matrix = pd.DataFrame(
    0.0,
    index=genes_list,
    columns=genes_list
)


for i in final_df.itertuples():
    matrix.loc[i.gene1, i.gene2] = i.qvalue
    matrix.loc[i.gene2, i.gene1] = i.qvalue


matrix.to_csv(output_file, sep='\t', index=False, header=False)
print(f"Matriz guardada en {output_file}")