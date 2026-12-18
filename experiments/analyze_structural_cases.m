function analyze_structural_cases()
% Reproduce the fixed-split MIMO and January NOAA analyses in section 5.6.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'), ...
    fullfile(root,'tp-model-transformation'));
old = rng; restore = onCleanup(@() rng(old));
out = fullfile(root,'results','structural_cases');
if ~isfolder(out), mkdir(out); end
metrics = table(); limits = table(); robustness = table();
for name = ["mimo","wind_temperature"]
    mimo = name=="mimo";
    if mimo
        data = get_dataset(5,name,1); rho=.5; seed=1; h=.25*ones(1,4);
    else
        data = get_dataset(20,name,1); rho=.3; seed=51; h=[355 175]/19;
    end
    for scheme = ["grid","random"]
        rng(seed,'twister');
        [t,q] = split_dataset(data,rho,name,scheme);
        preserve = scheme=="grid";
        if preserve
            dims = arrayfun(@(k) numel(unique(t.X(:,k))),1:size(t.X,2));
        else
            dims = estimate_grid_size(t.X);
        end
        g = create_grid_from_samples(t,dims,'interp','PreserveSampleGrid',preserve);
        [pred,V,W,R,C] = fit(g,q);
        nodes = estimate_data(g,g,W,V);
        absPred = estimate_data(q,g,W,abs(V));
        vertices = reshape(V,[],size(q.Y,2));
        nodal = nodes.Y;
        if mimo
            metrics = [metrics; score(scheme,"Joint",q,pred,R,C)]; %#ok<AGROW>
            separate = zeros(size(pred)); nr = 0; nc = 0;
            for j=1:3
                scalar = g; scalar.Y = g.Y(:,j);
                [separate(:,j),~,~,r,c] = fit(scalar,q);
                nr = nr+r; nc = nc+c;
            end
            metrics = [metrics; score(scheme,"Separate",q,separate,nr,nc)]; %#ok<AGROW>
            fprintf('%s joint vs separate max %.12g\n',scheme,max(abs(pred-separate),[],'all'));
            if ~preserve
                for method=["global_mean","tensor_completion"]
                    [other,s] = create_grid_from_samples(t,dims,method);
                    assert(~s.completion_fallback);
                    [y,~,~,r,c] = fit(other,q);
                    metrics = [metrics;score(scheme,method,q,y,r,c)]; %#ok<AGROW>
                end
            end
            metrics = [metrics;score(scheme,"Kriging",q,kriging_predict(t,q),NaN,NaN); ...
                score(scheme,"IDW",q,idw_predict(t,q),NaN,NaN); ...
                score(scheme,"Delaunay",q,interpolation_predict(t,q,'Method','linear','Extrapolation','nearest'),NaN,NaN); ...
                score(scheme,"NN",q,neural_network_predict(t,q),NaN,NaN)]; %#ok<AGROW>
            contrast = [-.5;-.25;1];
            vertices(:,4) = vertices*contrast;
            nodal(:,4) = nodes.Y*contrast;
            axes = g.centers; axes{3} = unique([axes{3}(:);.25;.5]);
            z = cartesian(axes);
            F = griddedInterpolant(g.centers,reshape(g.Y*contrast,dims),'linear');
            args = num2cell(z,1);
            actual = data.evaluate(z)*contrast;
            fitZ = estimate_data(struct('X',z),g,W,V);
            fprintf('%s max residual on nodes %.9g, subdivided %.9g, control %.9g\n',scheme, ...
                max(abs(nodal(:,4)-data.evaluate(g.X)*contrast)), ...
                max(abs(fitZ.Y*contrast-actual)),max(abs(F(args{:})-actual)));
        end
        [stats,local,K] = bounds(q,pred,g,nodes.Y,h);
        stats.dataset = repmat(name,height(stats),1); stats.scheme = repmat(scheme,height(stats),1);
        robustness = [robustness;stats]; %#ok<AGROW>
        for j=1:size(vertices,2)
            row = table(name,scheme,j,min(vertices(:,j)),max(vertices(:,j)), ...
                min(nodal(:,j)),max(nodal(:,j)),'VariableNames', ...
                {'dataset','scheme','output','hull_min','hull_max','node_min','node_max'});
            limits = [limits;row]; %#ok<AGROW>
        end
        save(fullfile(out,name+"_"+scheme+".mat"),'q','g','V','W','pred','nodal','local','K','absPred');
        fprintf('%s %s median absolute contributions: %s\n',name,scheme,mat2str(median(absPred.Y),8));
    end
end
writetable(metrics,fullfile(out,'mimo.csv'));
writetable(limits,fullfile(out,'limits.csv'));
writetable(robustness,fullfile(out,'robustness.csv'));
end

function [y,V,W,R,C] = fit(g,q)
[~,~,V,W] = train_ts_model(g,.01,1e-6,'Convexification','CNO');
p = estimate_data(q,g,W,V);
y=p.Y; R=prod(cellfun(@(w) size(w,2),W)); C=numel(V)+sum(cellfun(@numel,W));
end

function row = score(scheme,method,q,y,R,C)
r = sqrt(mean((q.Y-y).^2,1));
row = table(scheme,method,r(1),r(2),r(3),sqrt(mean(r.^2)),R,C, ...
    'VariableNames',{'scheme','method','r1','r2','r3','joint','rules','coeff'});
end

function z = cartesian(axes)
points = cell(size(axes));
[points{:}] = ndgrid(axes{:});
z = reshape(cat(numel(axes)+1,points{:}),[],numel(axes));
end

function [stats,local,K] = bounds(q,pred,g,nodes,h)
% Each extremum is attained at a corner of a clipped grid cell.
p = size(pred,2); d = numel(h); K = zeros(p,d); F = cell(p,1);
for j=1:p
    a = reshape(nodes(:,j),g.dims);
    F{j} = griddedInterpolant(g.centers,a,'linear','none');
    for k=1:d
        shape = ones(1,d); shape(k)=g.dims(k)-1;
        steps = reshape(diff(g.centers{k}),shape);
        K(j,k) = max(abs(diff(a,1,k))./steps,[],'all');
    end
end
stats = table(); local = struct();
for alpha=[.01 .05 .10 .25 .50]
    lo = max(min(g.X),q.X-alpha*h); hi = min(max(g.X),q.X+alpha*h);
    assert(all(lo<=hi,'all'));
    lower = zeros(size(pred)); upper=lower;
    for i=1:size(q.X,1)
        axes = cell(1,d);
        for k=1:d
            v = g.centers{k}(:);
            axes{k} = [lo(i,k);v(v>lo(i,k) & v<hi(i,k));hi(i,k)];
        end
        args = num2cell(cartesian(axes),1);
        for j=1:p
            y=F{j}(args{:}); lower(i,j)=min(y); upper(i,j)=max(y);
        end
    end
    change = max(pred-lower,upper-pred);
    B = alpha*h*K';
    assert(all(change<=B+1e-9,'all'));
    globalSign = abs(pred)>B+1e-9;
    localSign = double(lower>1e-9)-double(upper< -1e-9);
    assert(all(~globalSign | localSign~=0,'all'));
    for j=1:p
        row = table(j,alpha,B(j),median(change(:,j)),max(change(:,j)), ...
            nnz(globalSign(:,j)),nnz(localSign(:,j)),'VariableNames', ...
            {'output','alpha','bound','med','largest','global_count','local_count'});
        stats = [stats;row]; %#ok<AGROW>
    end
    if alpha==.25
        local = struct('change',change,'global',globalSign,'sign',localSign);
    end
end
end
