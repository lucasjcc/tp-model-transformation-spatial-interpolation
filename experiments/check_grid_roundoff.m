function runs = check_grid_roundoff()
% Replay published geometries. Recompute the three TS variants for affected
% configurations only, using the canonical interpolation and CNO affine ranks.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'), ...
    fullfile(root,'tp-model-transformation'));
old = rng; restore = onCleanup(@() rng(old));
out = fullfile(root,'results','grid_roundoff');
if ~isfolder(out), mkdir(out); end
names = ["franke","peaks","sinc","gauss_mixture",repmat("wind_temperature",1,6)];
methods = ["global_mean","interp","tensor_completion"];
records = struct([]);
for i=1:numel(names)
    D = get_dataset(20,names(i),max(1,i-4));
    name = names(i);
    if i>4, name="NOAA_"+string(i-4); end
    for j=1:3
        ratios = [.1 .3 .5];
        for k=1:50
            seed = 50*(j-1)+k;
            rng(seed,'twister');
            [t,q] = split_dataset(D,ratios(j),names(i),'random');
            [d,info] = estimate_grid_size(t.X);
            raw = info.axis_lengths ./ info.Delta_t_k;
            prev = min(info.L_max,max(info.L_min,ceil(raw)+1));
            r = struct('dataset',name,'ratio',ratios(j),'seed',seed,'old_x',prev(1), ...
                'old_y',prev(2),'nx',d(1),'ny',d(2),'changed',any(d~=prev), ...
                'cells',prod(d),'upper',any(info.upper_limit_active),'at_limit',any(d==info.L_max));
            [g,s] = create_grid_from_samples(t,d,'none');
            occupied = reshape(isfinite(g.Y),d);
            r.empty = s.empty_cells_pct;
            r.gaps = any(~any(occupied,1)) || any(~any(occupied,2));
            records = [records;r]; %#ok<AGROW>
        end
    end
end
runs = struct2table(records);
writetable(runs,fullfile(out,'geometry.csv'));
disp(runs(runs.changed,:));
replay = false(height(runs),1);
for i=find(runs.changed)'
    replay = replay | (runs.dataset==runs.dataset(i) & runs.ratio==runs.ratio(i));
end
results = struct([]);
for i=find(replay)'
    x = runs(i,:);
    name = x.dataset;
    if startsWith(name,"NOAA")
        D = get_dataset(20,"wind_temperature",str2double(extractAfter(name,"_")));
    else
        D = get_dataset(20,name,1);
    end
    rng(x.seed,'twister');
    [t,q] = split_dataset(D,x.ratio,name,'random');
    dims = unique([x.nx x.ny;x.old_x x.old_y],'rows','stable');
    for j=1:size(dims,1)
        d = dims(j,:);
        for m=1:3
            [g,stats] = create_grid_from_samples(t,d,methods(m));
            assert(~stats.completion_fallback,'Unexpected TS-T fallback');
            [u,b] = hosvd_sampled_func(reshape(g.Y,d),0,.01);
            F = griddedInterpolant(g.centers,u{1}*b*u{2}','linear','none');
            p = max(min(g.X),min(max(g.X),q.X));
            y = F(p(:,1),p(:,2));
            count = 1;
            for a=1:2
                [~,info] = convex_affine_coordinates(u{a});
                count = count*(info.affine_rank+1);
            end
            if x.changed
                [~,~,V,W] = train_ts_model(g,.01,1e-6,'Convexification','CNO');
                est = estimate_data(q,g,W,V);
                assert(numel(V)==count && max(abs(est.Y-y))<1e-6);
            end
            entry = struct('dataset',name,'ratio',x.ratio,'seed',x.seed, ...
                'method',methods(m),'legacy_only',j>1,'rules',count, ...
                'rmse',sqrt(mean((y-q.Y).^2)));
            results = [results;entry]; %#ok<AGROW>
        end
    end
end
if ~isempty(results), writetable(struct2table(results),fullfile(out,'paired.csv')); end
end
