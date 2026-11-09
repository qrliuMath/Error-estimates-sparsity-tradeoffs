function [z11, z21, v1, a1, b1, conv_hist] = PB_FPPA(A,c,paraFPPA,N)
%   minimize 1/2*|| A*B^hat*[z;v] - c ||_2^2 + indicator_M(z,v) + sum_j lambda_j|| z_j ||_1
num_group = paraFPPA.num_group;
alpha = paraFPPA.alpha;
gamma = paraFPPA.gamma;
rho = paraFPPA.rho;
beta = paraFPPA.beta;
MaxIter = paraFPPA.MaxIter;
lambda = paraFPPA.lambda;
group_info = paraFPPA.group_info;
I_hat =paraFPPA.I_hat;
B_hat = paraFPPA.B_hat;
B_hat_block = paraFPPA.B_hat_block;

if isfield(paraFPPA, 'TolStop')
    TolStop = paraFPPA.TolStop;
else
    TolStop = 1e-6;
end
z10 = zeros(N, 1);
z20 = zeros(N-2, 1);
v0  = zeros(2, 1);
a0  = zeros(2*N, 1);
b0  = zeros(2*N, 1);

z11 = zeros(N, 1);
z21 = zeros(N-2, 1);

Kdec = decomposition(rho*eye(2*N) + A'*A, 'lu');
AB   = A*B_hat;

conv_hist = zeros(3, 0);
kStop  = NaN;

for k = 1:MaxIter
    % z11 update
    z11 = prox_l1(z10 - alpha(1)*B_hat_block{1}'*a0...
        - alpha(1)*I_hat{1}*b0, alpha(1)*lambda(1));

    % z21 update
    z21 = prox_l1(z20 - alpha(2)*B_hat_block{2}'*a0...
        - alpha(2)*I_hat{2}*b0, alpha(2)*lambda(2));

    % v update
    v1 = v0 - gamma*B_hat_block{3}'*a0 - gamma*I_hat{3}*b0;

    % a update
    zv = [2*z11-z10; 2*z21-z20; 2*v1-v0];
    temp_a = 1/rho*a0 + B_hat*zv;
    y = prox_square(temp_a);
    a1 = rho * (temp_a - y);

    % b update
    temp_b = 1/beta*b0 + zv;
    y = prox_indicator(temp_b);
    b1 = beta * (temp_b - y);

    % ---- stopping: relative change of the solution  ----
    rel_1 = norm(z11 - z10) / max(norm(z11), realmin);
    rel_2 = norm(z21 - z20) / max(norm(z21), realmin);
    rel_v = norm(v1  - v0 ) / max(norm(v1),  realmin);
    rel_a = norm(a1  - a0 ) / max(norm(a1),  realmin);
    rel_b = norm(b1  - b0 ) / max(norm(b1),  realmin);
    rel   = max([rel_1, rel_2, rel_v, rel_a, rel_b]);
    if rel <= TolStop
        kStop = k;
    end

    z10 = z11;
    z20 = z21;
    v0 = v1;
    a0 = a1;
    b0 = b1;

    z1 = [z11; z21];
    group_norm = 0;
    for j = 1:num_group
        group_norm = group_norm + lambda(j) * norm(z1(group_info(j):group_info(j+1)-1), 1);
    end
    TargetValue = 0.5 * norm(AB*[z1;v1] - c, 2)^2 + group_norm;

    if rem(k, 5000) == 0 || k == 1 || k == MaxIter || k == kStop
        conv_hist(:, end+1) = [k; TargetValue; rel];
        fprintf(['Iter: %d, TargetValue: %f, rel = %.3e\n'], ...
                k, TargetValue, rel)
    end

    if ~isnan(kStop)
        break
    end
end
disp(' ')

    function y = prox_l1(z, tau)
        y = sign(z) .* max(abs(z) - tau, 0);
    end

    function y = prox_square(z)
        y = Kdec \ (rho*z + A'*c);
    end
    function y = prox_indicator(z)
        y = z;
    end
end
