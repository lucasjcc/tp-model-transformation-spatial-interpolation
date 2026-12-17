function [runs,summary] = analyze_truncation()
% Paired threshold sweep. Run from repository root: addpath experiments; analyze_truncation;
% No convex optimization is needed to evaluate multilinear predictions.
% Rule counts use CNO affine ranks. See analyze_hull_sensitivity for explicit checks.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'), ...
    fullfile(root,'tp-model-transformation'));
previous = rng; restore = onCleanup(@() rng(previous));
out = fullfile(root,'results','truncation');
if ~isfolder(out), mkdir(out); end
names = ["franke","peaks","sinc","gauss_mixture",repmat("wind_temperature",1,6)];
levels = [0 .001 .005 .01 .025 .05 .1 .2];
cols = ["ratio","seed","eta","threshold","nx","ny","rank1","rank2","L1","L2", ...
    "rules","coeff","storage_ratio","rmse","delta_B","delta_001","relative_loss","max_change"];
nrows = 10*(50*7+3)*numel(levels);
values = nan(nrows,numel(cols));
datasets = strings(nrows,1); schemes = datasets; pos = 0;
started = tic;
for i = 1:numel(names)
    D = get_dataset(20,names(i),max(1,i-4));
    tag = names(i);
    if i>4, tag = "NOAA_"+string(i-4); end
    for scheme = ["random","grid"]
        for j = 1:3
            ratios = [.1 .3 .5]; ratio = ratios(j);
            seeds = (j-1)*50+(1:50);
            noise = 0;
            if j==2, noise = [0 .01 .05 .10 .20]; end
            preserve = scheme=="grid";
            if preserve, seeds = 1; noise = 0; end
            for seed = seeds
                rng(seed,'twister');
                [train,test] = split_dataset(D,ratio,names(i),scheme);
                if preserve
                    dims = [numel(unique(train.X(:,1))) numel(unique(train.X(:,2)))];
                else
                    dims = estimate_grid_size(train.X);
                end
                stream = RandStream('mt19937ar','Seed',100000+seed);
                z = randn(stream,numel(train.Y),1);
                for eta = noise
                    t = train;
                    t.Y = train.Y + eta*std(train.Y)*z;
                    G = create_grid_from_samples(t,dims,'interp','PreserveSampleGrid',preserve);
                    A = reshape(G.Y,dims);
                    assert(all(isfinite(A),'all'));
                    q = max(min(G.X),min(max(G.X),test.X));
                    knots = {unique(G.X(:,1)),unique(G.X(:,2))};
                    block = zeros(numel(levels),numel(cols));
                    for h = 1:numel(levels)
                        tau = levels(h);
                        if tau==0
                            % B: local nodal basis, implicit hat functions, no weight storage.
                            T = A; ranks = [NaN NaN]; widths = dims; count = numel(A);
                        else
                            [U,S] = hosvd_sampled_func(A,0,tau);
                            T = U{1}*S*U{2}';
                            ranks = [size(U{1},2) size(U{2},2)];
                            for k = 1:2
                                [~,info] = convex_affine_coordinates(U{k});
                                widths(k) = info.affine_rank+1;
                            end
                            count = prod(widths)+sum(dims.*widths);
                        end
                        F = griddedInterpolant(knots,T,'linear','none');
                        pred = F(q(:,1),q(:,2));
                        if tau==0, baseline = pred; end
                        rmse = sqrt(mean((test.Y-pred).^2));
                        block(h,:) = [ratio seed eta tau dims ranks widths prod(widths) count ...
                            count/numel(A) rmse 0 0 norm(T-A,'fro')/norm(A,'fro') max(abs(pred-baseline))];
                    end
                    block(:,15) = block(:,14)-block(1,14);
                    block(:,16) = block(:,14)-block(levels==.01,14);
                    idx = pos+(1:numel(levels)); pos = idx(end);
                    values(idx,:) = block; datasets(idx) = tag; schemes(idx) = scheme;
                end
            end
        end
    end
    fprintf('%s: %d rows, %.1f s\n',tag,pos,toc(started));
end
assert(pos==nrows && all(isfinite(values(:,9:end)),'all'));
runs = [table(datasets,schemes,'VariableNames',{'dataset','scheme'}), ...
    array2table(values,'VariableNames',cellstr(cols))];
[group,summary] = findgroups(runs(:,{'dataset','scheme','ratio','eta','threshold'}));
summary.n = splitapply(@numel,runs.rmse,group);
for field = ["rmse","rules","coeff","storage_ratio","delta_B","delta_001","relative_loss"]
    summary.(field) = splitapply(@mean,runs.(field),group);
end
summary.sd_rmse = splitapply(@std,runs.rmse,group);
summary.sd_delta_B = splitapply(@std,runs.delta_B,group);
summary.fewer_coeff = splitapply(@sum,double(runs.storage_ratio<1),group);
summary.lower_rmse = splitapply(@sum,double(runs.delta_B<0),group);
summary.both = splitapply(@sum,double(runs.delta_B<0 & runs.storage_ratio<1),group);
ref = fullfile(root,'results','axis_cap','runs.csv');
if isfile(ref)
    old = readtable(ref,'TextType','string');
    cur = runs(runs.scheme=="random" & runs.eta==0 & runs.threshold==.01,:);
    assert(isequal(cur.dataset,old.dataset) && isequal(cur.seed,old.seed));
    gap = max(abs(cur.rmse-old.base_rmse));
    assert(gap<1e-10 && isequal(cur.rules,old.base_rules),'Reference mismatch');
    fprintf('Checked %d historical CNO rule counts and RMSEs. Max gap %.3g\n',height(cur),gap);
end
writetable(runs,fullfile(out,'runs.csv'));
writetable(summary,fullfile(out,'summary.csv'));
writetable(table(string(version),string(computer),'VariableNames',{'matlab','platform'}), ...
    fullfile(out,'environment.csv'));
end
