function [summary,runs] = analyze_offgrid()
% ANALYZE_OFFGRID Independent continuous designs, shared by all predictors.
% Run from the repository root: addpath experiments; analyze_offgrid();
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'), ...
        fullfile(root,'tp-model-transformation'));
    previous = rng;
    restore = onCleanup(@() rng(previous));
    names = ["franke","gauss_mixture"];
    sizes = [40 120 200];
    n = 50;
    nt = 1000;
    cols = ["n_train","n_test","seed_train","seed_test","nx","ny","empty_pct", ...
        "in_hull","outside_box","natural","B","TSI","natural_in","B_in","TSI_in"];
    raw = nan(numel(names)*numel(sizes)*n,numel(cols));
    dataset = strings(size(raw,1),1);
    rows = struct([]);
    for i = 1:numel(names)
        % The reference mesh checks the analytical evaluator only.
        ref = get_dataset(20,names(i),1);
        assert(isequal(ref.evaluate(ref.X),ref.Y));
        for j = 1:numel(sizes)
            ns = sizes(j);
            idx = numel(sizes)*(i-1)+j;
            group = (idx-1)*n+(1:n);
            for k = 1:n
                id = (j-1)*n+k;
                rng(10000+id,'twister');
                train.X = rand(ns,2);
                rng(20000+id,'twister');
                test.X = rand(nt,2);
                X = [train.X;test.X];
                assert(size(unique(X,'rows'),1)==ns+nt && ~any(ismember(X,ref.X,'rows')));
                train.Y = ref.evaluate(train.X);
                truth = ref.evaluate(test.X);
                dims = estimate_grid_size(train.X);
                [grid,stats] = create_grid_from_samples(train,dims,'interp');
                tensor = reshape(grid.Y,dims);
                [U,S] = hosvd_sampled_func(tensor,0,1e-2);
                truncated = n_mode_product(n_mode_product(S,U{1},1),U{2},2);
                query = max(min(train.X),min(max(train.X),test.X));
                outside = any(query~=test.X,2);
                B = griddedInterpolant(grid.centers,tensor,'linear','none');
                TS = griddedInterpolant(grid.centers,truncated,'linear','none');
                direct = interpolation_predict(train,test,'Method','natural','Extrapolation','nearest');
                pred = [direct,B(query(:,1),query(:,2)),TS(query(:,1),query(:,2))];
                assert(isequal(size(pred),[nt 3]) && all(isfinite(pred),'all'));
                h = convhull(train.X);
                inside = inpolygon(test.X(:,1),test.X(:,2),train.X(h,1),train.X(h,2));
                assert(any(inside) && ~any(inside & outside));
                sq = (truth-pred).^2;
                raw(group(k),:) = [ns nt 10000+id 20000+id dims stats.empty_cells_pct ...
                    sum(inside) sum(outside) sqrt(mean(sq,1)) sqrt(mean(sq(inside,:),1))];
                dataset(group(k)) = names(i);
                if k==1
                    [~,~,V,W] = train_ts_model(grid,1e-2,1e-6,'Convexification','CNO');
                    explicit = estimate_data(test,grid,W,V);
                    gap = max(abs(pred(:,3)-explicit.Y));
                    assert(isequal(outside,explicit.outside_grid) && gap<1e-6);
                    % Check that the sensitivity subset uses no direct extrapolation.
                    natural = interpolation_predict(train,test,'Method','natural','Extrapolation','none');
                    assert(isequal(isfinite(natural),inside));
                end
            end
            t = array2table(raw(group,:),'VariableNames',cols);
            d = t.TSI-t.natural;
            % One independent replicate is one newly drawn training + test design.
            se = std(d)/sqrt(n);
            half = tinv(.975,n-1)*se;
            if se==0
                p = double(mean(d)==0);
            else
                p = 2*tcdf(-abs(mean(d)/se),n-1);
            end
            rows(idx).dataset = names(i);
            rows(idx).n_train = ns;
            rows(idx).n_test = nt;
            rows(idx).n_runs = n;
            for col = cols(5:end)
                rows(idx).("mean_"+col) = mean(t.(col));
                rows(idx).("sd_"+col) = std(t.(col));
            end
            rows(idx).delta = mean(d);
            rows(idx).ci_low = mean(d)-half;
            rows(idx).ci_high = mean(d)+half;
            rows(idx).p = p;
            rows(idx).wins_TSI = sum(d<0);
            rows(idx).delta_in = mean(t.TSI_in-t.natural_in);
            rows(idx).delta_trunc = mean(t.TSI-t.B);
            rows(idx).first_cno_gap = gap;
            fprintf('%s n=%d: TS-I minus direct = %+.7f, inside = %+.7f\n', ...
                names(i),ns,mean(d),rows(idx).delta_in);
        end
    end
    summary = struct2table(rows);
    runs = [table(dataset),array2table(raw,'VariableNames',cols)];
    m = height(summary);
    [ordered,order] = sort(summary.p);
    summary.p_holm = zeros(m,1);
    summary.p_holm(order) = min(1,cummax((m:-1:1)'.*ordered));
    assert(m==6 && height(runs)==300 && all(isfinite(raw),'all'));
    assert(isequal(raw(1:150,1:9),raw(151:end,1:9)));
    out = fullfile(root,'results','offgrid');
    if ~isfolder(out), mkdir(out); end
    writetable(summary,fullfile(out,'summary.csv'));
    writetable(runs,fullfile(out,'runs.csv'));
    fprintf('%s: %d paired runs, %d Holm rejections.\n',version,height(runs),sum(summary.p_holm<.05));
end
