ERROR ESTIMATES AND SPARSITY TRADE-OFFS FOR MULTI-PARAMETER l1 REGULARIZATION
WITH GENERAL TRANSFORMS

MATLAB code and saved results for

  Qianru Liu (Henan University of Technology) and Jinyan Gai (Jilin University).

Contact: liuqr23@haut.edu.cn
License: MIT (see LICENSE)


The folders reproduce the six tables and three figures of Section 5:

    Folder                                  Paper result        Entry point
    --------------------------------------  ------------------  -----------
    Iteration_Statistics/Parameter_Ratios  Table 1             Main.m
    Iteration_Statistics/Noise_Levels      Table 2             Main.m
    Iteration_Statistics/Size_Sweep        Table 3             Main.m
    Sparsity_choice                        Table 4, Figure 3   Main.m
    Apriori_rule                           Table 5             Main.m
    Beta_grid                              Table 6             Main.m
    Compare-Result                         Figures 1 and 2     Main.m

Every script is run from its own folder and writes only into that folder.
The scripts use only base MATLAB and were run under several MATLAB releases;
no toolbox is required (parfor runs serially if the Parallel Computing
Toolbox is absent).
