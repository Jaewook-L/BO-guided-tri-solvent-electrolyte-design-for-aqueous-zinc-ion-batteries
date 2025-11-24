# BO-guided-tri-solvent-electrolyte-design-for-aqueous-zinc-ion-batteries

**NOTE: For access to the experimental data itself, please contact Jang Wook Choi at jangwookchoi@snu.ac.kr.**

The code in this repository shows codes used for paper 'Bayesian optimization-guided tri-solvent electrolyte design for aqueous zinc-ion batteries' by S. H. Jeong, J. Lee, J. Byun et al. The data is available at ~. You can also find more details about the data.

'AZIB_Clustering.ipynb' provides clustering process for candidate solvents based on their chemical properties. First, based on Pearson Correlation, three independent features are selected for the rationale of clustering. Then, elbow method is utilized for both within-cluster sum of squares (WCSS) and minimum cluster size, then optimal cluster size is specified. Then, clusterization results are shown with the specified cluster size. Finally, candidate solvents for BO is selected in each cluster.

Continuing from the previous code, codes for composition optimization for each set (Set 1: DMSO + DMF, Set 2: DMSO + PEG200, Set 3: DMSO + EC, Set 4: DMF + PEG200, Set 5: DMF + EC, Set 6: EC + PEG200) is provided in 'AZIB_BO framework_Final.ipynb'. BO rounds for Sets 1, 3, 4, 6 ended after round 2 (after Screening Stage) and BO rounds for Sets 2, 4 ended after round 5 (after Refinement Stage). Provided codes show how acquisition functions are adaptively selected according to the stages. Also, each code provides prediced LCE, uncertainty of suggested experimental points after each round, and plots for predicted LCE distributions over the entire formulation space after all stages.
