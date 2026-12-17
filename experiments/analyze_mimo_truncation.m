function runs = analyze_mimo_truncation()
% Repeat the 4-D random case on 50 partitions. The first is the paper's split.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'), ...
    fullfile(root,'tp-model-transformation'));
previous = rng; restore = onCleanup(@() rng(previous));
out = fullfile(root,'results','truncation');
if ~isfolder(out), mkdir(out); end
D = get_dataset(5,"mimo",1);
levels = [0 .001 .005 .01 .025 .05 .1 .2];
cols = ["seed","threshold","cells","r1","r2","r3","r4","L1","L2","L3","L4", ...
    "rules","coeff","storage_ratio","rmse_1","rmse_2","rmse_3","rmse","delta_B"];
values = zeros(50*numel(levels),numel(cols));
started = tic;
for seed = 1:50
    rng(seed,'twister');
    [t,test] = split_dataset(D,.5,"mimo","random");
    assert(size(t.X,1)==313 && size(test.X,1)==312);
    dims = estimate_grid_size(t.X);
    G = create_grid_from_samples(t,dims,'interp');
    A = reshape(G.Y,[dims 3]);
    knots = arrayfun(@(k) unique(G.X(:,k)),1:4,'UniformOutput',false);
    q = num2cell(max(min(G.X),min(max(G.X),test.X)),1);
    prev = [];
    for h=1:numel(levels)
        tau = levels(h);
        if tau==0
            T = A; ranks = nan(1,4); L = dims; coeff = numel(A);
        else
            [U,S] = hosvd_sampled_func(A,1,tau);
            ranks = cellfun(@(x) size(x,2),U)';
            if ~isequal(prev,ranks)
                T = S;
                for k=1:4
                    T = n_mode_product(T,U{k},k);
                    [~,info] = convex_affine_coordinates(U{k});
                    L(k) = info.affine_rank+1;
                end
                coeff = 3*prod(L)+sum(dims.*L);
                prev = ranks;
            end
        end
        pred = zeros(size(test.Y));
        for j=1:3
            F = griddedInterpolant(knots,T(:,:,:,:,j),'linear','none');
            pred(:,j) = F(q{:});
        end
        r = sqrt(mean((pred-test.Y).^2,1));
        joint = sqrt(mean(r.^2));
        if tau==0, B = joint; end
        values((seed-1)*numel(levels)+h,:) = [seed tau prod(dims) ranks L prod(L) ...
            coeff coeff/numel(A) r joint joint-B];
    end
    if mod(seed,5)==0, fprintf('MIMO Random %d/50, %.1f s\n',seed,toc(started)); end
end
assert(all(isfinite(values(:,8:end)),'all'));
runs = array2table(values,'VariableNames',cellstr(cols));
assert(abs(runs.rmse(1)-0.112600531960358)<1e-10);
writetable(runs,fullfile(out,'mimo_runs.csv'));
end
