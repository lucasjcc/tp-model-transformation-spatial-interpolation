function [summary,runs] = analyze_axis_cap()
% ANALYZE_AXIS_CAP Paired TS-I ablation on the 30 Random configurations.
% Run from the repository root: addpath experiments; analyze_axis_cap();
% Uses only training coordinates for the two candidate resolutions.
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'), ...
        fullfile(root,'tp-model-transformation'));
    previous = rng;
    restore = onCleanup(@() rng(previous));
    names = ["franke","peaks","sinc","gauss_mixture",repmat("wind_temperature",1,6)];
    months = [1 1 1 1 1:6];
    ratios = [.1 .3 .5];
    n = 50;
    metrics = ["nx","ny","cells","empty_pct","empty_rows","empty_cols","gaps","rules","rmse"];
    cols = ["ratio","seed","n_train","unique_x","unique_y","changed","natural", ...
        "base_"+metrics,"cap_"+metrics];
    values = nan(n*numel(names)*numel(ratios),numel(cols));
    dataset = strings(size(values,1),1);
    records = struct([]);
    for i = 1:numel(names)
        field = get_dataset(20,names(i),months(i));
        assert(size(field.X,1)==400 && all(isfinite(field.Y)));
        tag = names(i);
        if i>4, tag = "NOAA_"+string(months(i)); end
        for j = 1:numel(ratios)
            idx = 3*(i-1)+j;
            range = (idx-1)*n+(1:n);
            rho = ratios(j);
            checked = false;
            maxGap = 0;
            for k = 1:n
                seed = (j-1)*n+k;
                rng(seed,'twister');
                [train,test] = split_dataset(field,rho,names(i),'random');
                count = numel(train.Y);
                assert(count==round(400*rho) && numel(test.Y)==400-count);
                dims = estimate_grid_size(train.X);
                support = [numel(unique(train.X(:,1))),numel(unique(train.X(:,2)))];
                limited = min(dims,support);
                changed = any(limited~=dims);
                natural = interpolation_predict(train,test,'Method','natural','Extrapolation','nearest');
                direct = sqrt(mean((test.Y-natural).^2));
                [base,gap] = fit_grid(train,test,dims,k==1);
                maxGap = max(maxGap,gap);
                if changed
                    [cap,gap] = fit_grid(train,test,limited,~checked);
                    maxGap = max(maxGap,gap);
                    checked = true;
                else
                    cap = base;
                end
                dataset(range(k)) = tag;
                values(range(k),:) = [rho seed count support changed direct base cap];
            end
            t = array2table(values(range,:),'VariableNames',cols);
            d = t.cap_rmse-t.base_rmse;
            se = std(d)*sqrt(1/n+(400-count)/count);
            half = tinv(.975,n-1)*se;
            if se==0
                p = double(mean(d)==0);
            else
                p = 2*tcdf(-abs(mean(d)/se),n-1);
            end
            records(idx).dataset = tag;
            records(idx).ratio = rho;
            records(idx).changed = sum(t.changed);
            for col = ["natural","base_"+metrics,"cap_"+metrics]
                records(idx).(col) = mean(t.(col));
            end
            for side = ["base","cap"]
                records(idx).(side+"_sd_rmse") = std(t.(side+"_rmse"));
                records(idx).(side+"_sd_rules") = std(t.(side+"_rules"));
                records(idx).(side+"_n_gaps") = sum(t.(side+"_gaps"));
            end
            records(idx).delta = mean(d);
            records(idx).sd_delta = std(d);
            records(idx).ci_low = mean(d)-half;
            records(idx).ci_high = mean(d)+half;
            records(idx).wins = sum(d<0);
            records(idx).losses = sum(d>0);
            records(idx).p = p;
            records(idx).max_cno_gap = maxGap;
            fprintf('%s %d%%: changed %d, gaps %d -> %d, delta %+.7g\n', ...
                tag,round(100*rho),sum(t.changed),sum(t.base_gaps),sum(t.cap_gaps),mean(d));
        end
    end
    runs = [table(dataset),array2table(values,'VariableNames',cols)];
    summary = struct2table(records);
    m = height(summary);
    [sorted,order] = sort(summary.p);
    summary.p_holm = zeros(m,1);
    summary.p_holm(order) = min(1,cummax((m:-1:1)'.*sorted));
    assert(m==30 && all(isfinite(values),'all') && all(isfinite(summary{:,2:end}),'all'));
    assert(all(runs.cap_nx<=runs.unique_x & runs.cap_ny<=runs.unique_y));
    assert(all(runs.base_empty_rows>=max(0,runs.base_nx-runs.unique_x)));
    assert(all(runs.base_empty_cols>=max(0,runs.base_ny-runs.unique_y)));
    out = fullfile(root,'results','axis_cap');
    if ~isfolder(out), mkdir(out); end
    writetable(runs,fullfile(out,'runs.csv'));
    writetable(summary,fullfile(out,'summary.csv'));
    fprintf('%s: %d pairs, %d changed, %d Holm rejections.\n', ...
        version,height(runs),sum(runs.changed),sum(summary.p_holm<.05));
end

function [metrics,gap] = fit_grid(train,test,dims,check)
    [raw,stats] = create_grid_from_samples(train,dims,'none');
    observed = reshape(~isnan(raw.Y),dims);
    rows = sum(~any(observed,2));
    cols = sum(~any(observed,1));
    grid = create_grid_from_samples(train,dims,'interp');
    tensor = reshape(grid.Y,dims);
    assert(stats.empty_cells==nnz(~observed) && all(isfinite(tensor),'all'));
    [U,S] = hosvd_sampled_func(tensor,0,1e-2);
    truncated = n_mode_product(n_mode_product(S,U{1},1),U{2},2);
    knots = {unique(grid.X(:,1)),unique(grid.X(:,2))};
    query = max(min(grid.X),min(max(grid.X),test.X));
    F = griddedInterpolant(knots,truncated,'linear','none');
    pred = F(query(:,1),query(:,2));
    % Each CNO simplex has affine rank + 1 vertices, independent of orientation.
    widths = zeros(1,2);
    for axis = 1:2
        [~,info] = convex_affine_coordinates(U{axis});
        widths(axis) = info.affine_rank+1;
    end
    gap = 0;
    if check
        [~,~,V,W] = train_ts_model(grid,1e-2,1e-6,'Convexification','CNO');
        convex = estimate_data(test,grid,W,V);
        gap = max(abs(convex.Y-pred));
        assert(isequal(widths,cellfun(@(u) size(u,2),W(:)')) && ...
            gap<=1e-6*max(1,max(abs(pred))),'CNO replay mismatch.');
    end
    metrics = [dims prod(dims) stats.empty_cells_pct rows cols (rows+cols>0) ...
        prod(widths) sqrt(mean((pred-test.Y).^2))];
end
