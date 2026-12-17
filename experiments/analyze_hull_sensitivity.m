function results = analyze_hull_sensitivity()
% Compare representations of identical truncated tensors (no parameter tuning).
% From repository root: addpath experiments; analyze_hull_sensitivity;
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'), ...
    fullfile(root,'tp-model-transformation'));
previous = rng; restore = onCleanup(@() rng(previous));
out = fullfile(root,'results','truncation');
if ~isfolder(out), mkdir(out); end
levels = [.001 .005 .01 .025 .05 .1 .2];
records = struct([]); started = tic;
for name = ["mimo","franke","wind_temperature"]
    m = name=="mimo";
    if m
        D = get_dataset(5,name,1); ratio = .5; seeds = 1;
    else
        D = get_dataset(20,name,1); ratio = .3; seeds = 51:60;
    end
    for scheme = ["grid","random"]
        preserve = scheme=="grid";
        selected = seeds;
        if preserve, selected = seeds(1); end
        for seed = selected
            rng(seed,'twister');
            [t,test] = split_dataset(D,ratio,name,scheme);
            d = size(t.X,2); p = size(t.Y,2);
            if preserve
                dims = arrayfun(@(k) numel(unique(t.X(:,k))),1:d);
            else
                dims = estimate_grid_size(t.X);
            end
            G = create_grid_from_samples(t,dims,'interp','PreserveSampleGrid',preserve);
            A = reshape(G.Y,[dims p]);
            assert(all(isfinite(A),'all'));
            basis = arrayfun(@(n) eye(n),dims,'UniformOutput',false);
            axes = arrayfun(@(k) unique(G.X(:,k)),1:d,'UniformOutput',false);
            query = max(min(G.X),min(max(G.X),test.X));
            prev = []; cache = struct([]);
            for tau = [0 levels]
                if tau==0
                    T = A; ranks = dims;
                else
                    [U,S] = hosvd_sampled_func(A,ndims(A)-d,tau);
                    ranks = cellfun(@(u) size(u,2),U)';
                    T = S;
                    for k=1:d, T = n_mode_product(T,U{k},k); end
                end
                if isequal(ranks,prev) && tau>0 && ~isempty(cache)
                    % Identical factors/core for unchanged retained ranks.
                    assert(isequal(T,lastT));
                    for k=1:numel(cache)
                        row = cache(k); row.threshold = tau;
                        records(end+1) = row; %#ok<AGROW>
                    end
                    continue
                end
                nodal = reshape(T,[],p);
                ref = zeros(size(test.Y));
                args = num2cell(query,1);
                for j=1:p
                    F = griddedInterpolant(axes,reshape(nodal(:,j),dims),'linear','none');
                    ref(:,j) = F(args{:});
                end
                if tau==0, baseline = sqrt(mean((ref-test.Y).^2,'all')); end
                methods = ["Local","CNO","SNNN","RNO-INO"];
                if tau==0, methods = "B"; end
                first = numel(records)+1;
                for method = methods
                    if method=="Local" || method=="B"
                        core = T; W = basis; count = numel(T);
                    else
                        [~,~,core,W] = train_ts_model(G,tau,1e-6,'Convexification',method);
                        count = numel(core)+sum(cellfun(@numel,W));
                    end
                    pred = estimate_data(test,G,W,core);
                    absolute = estimate_data(test,G,W,abs(core));
                    predgap = max(abs(pred.Y-ref),[],'all');
                    rebuilt = core;
                    for k=1:d, rebuilt = n_mode_product(rebuilt,W{k},k); end
                    nodegap = max(abs(rebuilt-T),[],'all');
                    assert(all(isfinite(pred.Y),'all') && max(predgap,nodegap)<1e-6, ...
                        'Failed equivalence: %s %s %d %g %s',name,scheme,seed,tau,method);
                    vertices = reshape(core,[],p);
                    peak = cellfun(@(w) mean(max(w,[],2)),W);
                    row = struct('dataset',name,'scheme',scheme,'ratio',ratio,'seed',seed, ...
                        'threshold',tau,'method',method,'output',0,'rank_shape',join(string(ranks),"x"), ...
                        'rules',size(vertices,1),'coeff',count,'storage_ratio',count/numel(A), ...
                        'rmse_joint',sqrt(mean((pred.Y-test.Y).^2,'all')),'rmse_B',baseline, ...
                        'node_gap',nodegap,'test_gap',predgap,'mean_peak',mean(peak), ...
                        'rmse',0,'hull_min',0,'hull_max',0,'attained_min',0,'attained_max',0, ...
                        'width_ratio',0,'median_abs_sum',0,'median_relative_bound',0);
                    for j=1:p
                        row.output = j;
                        row.rmse = sqrt(mean((pred.Y(:,j)-test.Y(:,j)).^2));
                        row.hull_min = min(vertices(:,j)); row.hull_max = max(vertices(:,j));
                        row.attained_min = min(nodal(:,j)); row.attained_max = max(nodal(:,j));
                        assert(row.hull_min<=row.attained_min+1e-6 && row.hull_max>=row.attained_max-1e-6);
                        row.width_ratio = (row.hull_max-row.hull_min)/(row.attained_max-row.attained_min);
                        row.median_abs_sum = median(absolute.Y(:,j));
                        row.median_relative_bound = 1e-5*row.median_abs_sum;
                        if isempty(records)
                            records = row;
                        else
                            records(end+1) = row; %#ok<AGROW>
                        end
                    end
                end
                if tau>0, prev = ranks; lastT = T; cache = records(first:end); end
            end
            fprintf('%s %s seed %d, %.1f s\n',name,scheme,seed,toc(started));
        end
        results = struct2table(records);
        writetable(results,fullfile(out,'hulls.csv'));
    end
end
assert(height(results)==(22+6)*29);
fprintf('Max node gap %.3g, max test gap %.3g\n',max(results.node_gap),max(results.test_gap));
end
