function [w1,a1,b1,conv_hist] = FPPA(A,c,paraFPPA,N)

%  minimize 1/2*|| A*B^hat*w - c ||_2^2 + indicator_M(w) + sum_j lambda_j|| z_j ||_1

alpha = paraFPPA.alpha;
rho = paraFPPA.rho;
beta = paraFPPA.beta;
MaxIter = paraFPPA.MaxIter;
lambda = paraFPPA.lambda;
group_info = paraFPPA.group_info;
B_hat = paraFPPA.B_hat;
num_group = paraFPPA.num_group;

w0  = zeros(2*N, 1);
a0  = zeros(2*N, 1);
b0  = zeros(2*N, 1);
Kdec = decomposition(rho*eye(2*N) + A'*A, 'lu');   % factorize once, reuse every iteration
conv_hist = zeros(2, 0);
for k = 1:MaxIter
    % w update
    w1 = prox_group_l1(w0-alpha*B_hat'*a0-alpha*b0,alpha*lambda,group_info);

    % a update
    temp_a = 1/rho*a0 + B_hat*(2*w1-w0);
    y = prox_square(temp_a);
    a1 = rho*(temp_a-y);

    % b update
    temp_b = 1/beta*b0 + 2*w1-w0;
    y = prox_indicator(temp_b);
    b1 = beta * (temp_b - y);

    w0 = w1;
    a0 = a1;
    b0 = b1;

    if rem(k, 10000) == 0 || k == 1 || k == MaxIter
        group_norm = 0;
        for j = 1:num_group
            group_norm = group_norm + lambda(j) * norm(w1(group_info(j):group_info(j+1)-1), 1);
        end
        TargetValue = 0.5 * norm(A*B_hat*w1 - c, 2)^2 + group_norm;
        conv_hist(:, end+1) = [k; TargetValue];
        fprintf('Iter: %d, TargetValue: %f; \n', k, TargetValue)
    end
end
disp(' ')

    function y = prox_group_l1(z,tau,group_info)
        %% prox operator for $tau1*||group1||_1+tau2*||group2||_1$
        y = zeros(length(z),1);
        for i = 1:1:length(group_info)-1
            z_sub = z(group_info(i):group_info(i+1)-1);
            y(group_info(i):group_info(i+1)-1) = (z_sub>tau(i)).*(z_sub-tau(i))+...
                (z_sub<-tau(i)).*(z_sub+tau(i));
        end
        y(end-1:end) = z(end-1:end);
    end

    function y = prox_square(z)
        y = Kdec \ (rho*z + A'*c);
    end

    function y = prox_indicator(z)
        %% prox operator for indicator function
        y = z;
    end
end
