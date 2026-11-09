% verify_table1.m
% Prints every column of Table 1 from the stored result files in the SLs*
% subfolders.  The solver is not re-run.
%
% Usage:  cd Sparsity_choice ; verify_table1
%
% Column mapping
%   l*       -> paraFPPA.TargetTSLs in the final file (prescribed)
%   lambda0  -> paraFPPA.lambda      in the Tag0 file
%   l0       -> Result.SLs           in the Tag0 file (attained)
%   NUM      -> Result.NUM           in the final file
%   lambda*  -> paraFPPA.lambda      in the final file (selected)
%   l        -> Result.SLs           in the final file (attained)
%   ef, ep   -> Result.Ef, Result.Ep                 (x1e-2 in the table)
%   LHS, RHS -> Result.LHS, Result.RHS               (in *_Theorem5a.mat)
%   LHS/RHS  -> Result.LHS_over_RHS                  (in *_Theorem5a.mat)

clear, clc

names = {'10_9','20_18','28_46','40_60','100_99'};
dirs  = {'SLs10_9','SLs20_18','SLs28_46','SLs40_60','SLs100_99'};
final = {'TargetTSLs10_9_Tag6-.mat', ...
         'TargetTSLs20_18_Tag2-.mat', ...
         'TargetTSLs28_46_Tag7-.mat', ...
         'TargetTSLs40_60_Tag10-1_0.mat', ...
         'TargetTSLs100_99_Tag14-.mat'};

fprintf('%9s %11s %11s  %7s %4s %11s %11s  %8s %7s %7s %11s %11s %8s\n', ...
        'l*','lambda0_1','lambda0_2','l0','NUM','lambda*_1','lambda*_2', ...
        'l','ef','ep','LHS','RHS','LHS/RHS');

for i = 1:numel(names)
    T0 = load(fullfile(dirs{i}, ['TargetTSLs' names{i} '_Tag0-.mat']));
    TF = load(fullfile(dirs{i}, final{i}));
    TT = load(fullfile(dirs{i}, ['TargetTSLs' names{i} '_Theorem5a.mat']));

    lam0 = T0.paraFPPA.lambda(:)';
    l0   = T0.Result.SLs(:)';
    lam  = TF.paraFPPA.lambda(:)';
    l    = TF.Result.SLs(:)';
    R    = TT.Result;

    fprintf('(%3d,%3d) %11.3e %11.3e  (%2d,%2d) %4d %11.3e %11.3e  (%2d,%2d) %7.3f %7.3f %11.3e %11.3e %8.2e\n', ...
        TF.paraFPPA.TargetTSLs(1), TF.paraFPPA.TargetTSLs(2), ...
        lam0(1), lam0(2), l0(1), l0(2), ...
        TF.Result.NUM, lam(1), lam(2), l(1), l(2), ...
        100*TF.Result.Ef, 100*TF.Result.Ep, ...
        R.LHS, R.RHS, R.LHS_over_RHS);
end
