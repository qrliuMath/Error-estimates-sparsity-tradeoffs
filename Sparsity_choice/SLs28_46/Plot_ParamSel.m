% Parameter-choice trajectory, group (28,46)
% SL vs. lambda for each parameter group          
files = { 'TargetTSLs28_46_Tag0-.mat',   'TargetTSLs28_46_Tag1-.mat', ...
          'TargetTSLs28_46_Tag2-.mat',   'TargetTSLs28_46_Tag2-1_0.mat', ...
          'TargetTSLs28_46_Tag3-.mat',   'TargetTSLs28_46_Tag4-.mat', ...
          'TargetTSLs28_46_Tag5-.mat',   'TargetTSLs28_46_Tag6-.mat', ...
          'TargetTSLs28_46_Tag7-.mat' };
n = numel(files);
lambda_data = zeros(n,2);
SLs_data    = zeros(n,2);
for k = 1:n
    S = load(files{k});
    lambda_data(k,:) = S.paraFPPA.lambda(:)';
    SLs_data(k,:)    = S.Result.SLs(:)';
    tgt = S.paraFPPA.TargetTSLs(:)';
end

% label positions, per panel and per first-iteration of the group
lab_pos = { { [0.035   10.7], [2.15e-4  24.6], [2.35e-4  29.3], [1.20e-4  30.5] }, ...
            { [0.01410 37.6], [0.01335  41.2], [0.01310  43.1], [0.01297  45.05], ...
              [0.01275 45.05],[0.01254 45.05], [0.01242  45.3], [0.01217  45.2] } };
lab_start = { [1 2 3 4], [1 2 3 5 6 7 8 9] };

col = [0.30, 0.50, 0.84];

for j = 1:2
    fig = figure('Color','w','Units','inches','Position',[1 1 6.667 5.0]);
    lam = lambda_data(:,j);  sl = SLs_data(:,j);

    if j == 1
        h_traj = semilogx(lam, sl, 'Color', col, 'LineWidth', 2, ...
            'Marker', 'o', 'MarkerSize', 7, 'MarkerFaceColor', 'w', ...
            'DisplayName', 'Trajectory');
    else
        h_traj = plot(lam, sl, 'Color', col, 'LineWidth', 2, ...
            'Marker', 'o', 'MarkerSize', 7, 'MarkerFaceColor', 'w', ...
            'DisplayName', 'Trajectory');
    end
    hold on
    h_init  = plot(lam(1),   sl(1),   'r^', 'MarkerSize', 9, ...
        'MarkerFaceColor', 'r', 'LineWidth', 1, 'DisplayName', 'Iter 1');
    h_final = plot(lam(end), sl(end), 'rs', 'MarkerSize', 9, ...
        'MarkerFaceColor', 'r', 'LineWidth', 1, ...
        'DisplayName', sprintf('Iter %d (final)', n));
    h_tgt   = yline(tgt(j), 'r--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Target (%d)', tgt(j)));

    grid on, box on
    xlabel(sprintf('\\lambda_{%d}', j), 'FontSize', 22)
    ylabel(sprintf('$l_{%d}$', j), 'FontSize', 22, 'FontWeight', 'bold', ...
        'Interpreter', 'latex')
    ax = gca;
    ax.FontSize = 20;
    ax.XColor = 'k'; ax.YColor = 'k'; ax.LineWidth = 1; ax.TickLength = [0.012 0.012];
    ax.XMinorGrid = 'off'; ax.YMinorGrid = 'off'; ax.GridAlpha = 0.13;

    if j == 1
        xlim([5.5e-5, 7.0e-2]);  ylim([8.0, 32.5]);
    else
        xlim([0.01195, 0.01425]); ylim([36.4, 47.2]);
    end

    % ----- circled iteration numbers; coincident points share one label -----
    xl = xlim; yl = ylim; ap = ax.Position;
    circ = linspace(0, 2*pi, 80);
    hd  = 16;   dw = 4.3;  gap = 2;                   
    dy  = (yl(2)-yl(1)) / (ap(4)*360);                
    if j == 1
        dxpt = (log10(xl(2))-log10(xl(1))) / (ap(3)*480);   
    else
        dxpt = (xl(2)-xl(1)) / (ap(3)*480);                 
    end
    grp_first = 1;                         
    for k = 2:n+1
        if k <= n && lam(k) == lam(grp_first) && sl(k) == sl(grp_first)
            continue
        end
        a = grp_first; b = k-1;
        ip = find(lab_start{j} == a, 1);
        if isempty(ip)
            xp = lam(a); yp = sl(a) + 1.2;        
        else
            xp = lab_pos{j}{ip}(1); yp = lab_pos{j}{ip}(2);
        end
        if a == b
            parts = {sprintf('%d', a)};
        else
            parts = {sprintf('%d', a), '-', sprintf('%d', b)};
        end
        wpt = zeros(1, numel(parts));
        for q = 1:numel(parts)
            if strcmp(parts{q}, '-')
                wpt(q) = dw; 
            else 
                wpt(q) = 16.5; 
            end
        end
        total = sum(wpt) + gap*(numel(parts)-1);
        cur = -total/2;
        for q = 1:numel(parts)
            cpt = cur + wpt(q)/2;                     
            if j == 1
                xq = 10.^(log10(xp) + cpt*dxpt);
                xc = 10.^(log10(xq) + (wpt(q)/2)*dxpt*cos(circ));
            else
                xq = xp + cpt*dxpt;
                xc = xq + (wpt(q)/2)*dxpt*cos(circ);
            end
            if strcmp(parts{q}, '-')                  
                text(xq, yp, '-', 'FontSize', 13, 'FontWeight', 'bold', ...
                    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
            else
                yc = yp + (hd/2)*dy*sin(circ);
                patch(xc, yc, 'w', 'EdgeColor', 'k', 'LineWidth', 1);
                text(xq, yp, parts{q}, 'FontSize', 13, 'FontWeight', 'bold', ...
                    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
            end
            cur = cur + wpt(q) + gap;
        end
        grp_first = k;
    end

    legend([h_traj, h_init, h_final, h_tgt], 'Location', 'southwest', ...
        'FontSize', 13, 'Box', 'on');

    exportgraphics(fig, sprintf('ParamSel_lambda%d.pdf', j), ...
        'ContentType', 'vector');
    close(fig)
end

