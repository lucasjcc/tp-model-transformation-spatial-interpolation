function [summary, runs] = analyze_noaa_matched()
% ANALYZE_NOAA_MATCHED Direct natural neighbors versus the NOAA TS-I pipeline.
% From the project root: addpath experiments; [summary,runs] = analyze_noaa_matched();
% Replays the Random ablation without requiring archived results. Each row
% of runs is a shared test set. All differences are in degrees Celsius.
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'auxiliary'), fullfile(root,'interpolation-algorithm'), ...
        fullfile(root,'tp-model-transformation'));
    previous = rng;
    restore = onCleanup(@() rng(previous));
    name = 'wind_temperature';
    ratios = [.1 .3 .5];
    n = 50;
    data = zeros(6*numel(ratios)*n,9);
    rows = struct([]);
    for month = 1:6
        dataset = get_dataset(20,name,month);
        assert(size(dataset.X,1)==400 && all(isfinite(dataset.Y)));
        for j = 1:numel(ratios)
            ratio = ratios(j);
            seeds = (j-1)*n + (1:n)';
            errors = zeros(n,4);
            for k = 1:n
                rng(seeds(k),'twister');
                [train,test] = split_dataset(dataset,ratio,name,'random');
                ntrain = numel(train.Y);
                ntest = numel(test.Y);
                assert(ntrain==400*ratio && ntest==400-ntrain);
                linear = interpolation_predict(train,test,'Method','linear','Extrapolation','nearest');
                natural = interpolation_predict(train,test,'Method','natural','Extrapolation','nearest');

                % Same imputation, clamping and truncation as analyze_current_ablation.
                dims = estimate_grid_size(train.X);
                grid = create_grid_from_samples(train,dims,'interp');
                tensor = reshape(grid.Y,dims);
                knots = {unique(grid.X(:,1)),unique(grid.X(:,2))};
                query = max(min(grid.X),min(max(grid.X),test.X));
                before = griddedInterpolant(knots,tensor,'linear','none');
                [U,S] = hosvd_sampled_func(tensor,0,1e-2);
                truncated = n_mode_product(n_mode_product(S,U{1},1),U{2},2);
                after = griddedInterpolant(knots,truncated,'linear','none');
                predictions = [linear,natural,before(query(:,1),query(:,2)), ...
                    after(query(:,1),query(:,2))];
                assert(isequal(size(predictions),[ntest 4]) && all(isfinite(predictions),'all'));
                errors(k,:) = sqrt(mean((test.Y-predictions).^2,1));
                if k==1
                    [~,~,vertices,weights] = train_ts_model(grid,1e-2,1e-6,'Convexification','CNO');
                    convex = estimate_data(test,grid,weights,vertices);
                    check = max(abs(convex.Y-predictions(:,4)));
                    assert(isfinite(check) && check<1e-6,'CNO prediction check failed.');
                end
            end
            idx = (month-1)*numel(ratios)+j;
            data((idx-1)*n+(1:n),:) = [repmat([month ratio],n,1),seeds, ...
                repmat([ntrain ntest],n,1),errors];
            % Only the TS-I minus direct natural-neighbor contrast is tested.
            delta = errors(:,4)-errors(:,2);
            se = std(delta)*sqrt(1/n+ntest/ntrain);
            half = tinv(.975,n-1)*se;
            if se==0
                p = double(mean(delta)==0);
            else
                p = 2*tcdf(-abs(mean(delta)/se),n-1);
            end
            rows(idx).month = month;
            rows(idx).ratio = ratio;
            rows(idx).n = n;
            labels = {'linear','natural','B','TSI'};
            for i = 1:4
                rows(idx).(['mean_' labels{i}]) = mean(errors(:,i));
                rows(idx).(['sd_' labels{i}]) = std(errors(:,i));
            end
            rows(idx).natural_minus_linear = mean(errors(:,2)-errors(:,1));
            rows(idx).B_minus_natural = mean(errors(:,3)-errors(:,2));
            rows(idx).TSI_minus_B = mean(errors(:,4)-errors(:,3));
            rows(idx).TSI_minus_natural = mean(delta);
            rows(idx).ci_low = mean(delta)-half;
            rows(idx).ci_high = mean(delta)+half;
            rows(idx).TSI_wins = sum(delta<0);
            rows(idx).p = p;
            rows(idx).max_cno_gap_first_split = check;
            fprintf('Month %d, training %d%%: TS-I - natural = %+.7f\n',month,round(100*ratio),mean(delta));
        end
    end
    runs = array2table(data,'VariableNames',{'month','ratio','seed','n_train','n_test', ...
        'rmse_linear','rmse_natural','rmse_B','rmse_TSI'});
    summary = struct2table(rows);
    m = height(summary);
    [sorted,order] = sort(summary.p);
    summary.p_holm = zeros(m,1);
    summary.p_holm(order) = min(1,cummax((m:-1:1)'.*sorted));
    assert(m==18 && all(isfinite(summary{:,:}),'all'));
    output = fullfile(root,'results','noaa_matched');
    if ~isfolder(output), mkdir(output); end
    writetable(runs,fullfile(output,'runs.csv'));
    writetable(summary,fullfile(output,'summary.csv'));
    fprintf('%s: %d paired evaluations, %d Holm rejections. Output: %s\n', ...
        version,height(runs),sum(summary.p_holm<.05),output);
end
