function [summary,blocks] = analyze_runtime()
% ANALYZE_RUNTIME Warm, single-process benchmark of the four structural cases.
% From the repository root: addpath experiments; analyze_runtime();
% Timings exclude loading, splitting, accuracy checks, printing and file I/O.
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'), ...
        fullfile(root,'tp-model-transformation'));
    old = rng;
    restore = onCleanup(@() rng(old));
    out = fullfile(root,'results','runtime');
    if ~isfolder(out), mkdir(out); end
    repeats = 11;
    target = .015; % minimum nominal elapsed seconds for fast operations per block
    rows = struct([]);
    records = struct([]);
    for field = ["mimo","wind_temperature"]
        if field=="mimo"
            data = get_dataset(5,field,1);
            ratio = .5; seed = 1;
            methods = ["TP","B","linear","estimate_data"];
        else
            data = get_dataset(20,field,1);
            ratio = .3; seed = 51;
            methods = ["TP","B","linear","natural","estimate_data"];
        end
        for scheme = ["grid","random"]
            rng(seed,'twister');
            [train,test] = split_dataset(data,ratio,field,scheme);
            Q = test.X;
            n = size(Q,1);
            points = num2cell(Q,2);
            m = numel(methods);
            models = cell(m,1);
            calls = ones(m,3);
            times = nan(m,3,repeats);
            checks = zeros(m,3);
            for j = 1:m
                method = methods(j);
                model = prepare(train,scheme,method);
                models{j} = model;
                batch = predict(model,Q);
                single = predict_rows(model,points);
                reference = original(train,test,scheme,method);
                assert(isequal(size(batch),size(test.Y)) && isequal(size(single),size(test.Y)));
                checks(j,:) = [max(abs(batch-reference),[],'all'), ...
                    max(abs(single-reference),[],'all'),sqrt(mean((batch-test.Y).^2,'all'))];
                assert(all(isfinite(checks(j,:))) && max(checks(j,1:2))<1e-7, ...
                    'Prediction mismatch in %s/%s/%s (batch %.3g, single %.3g)', ...
                    field,scheme,method,checks(j,1),checks(j,2));
                % Warm the exact timed path and calibrate block lengths.
                for op = 1:3
                    elapsed = measure(op,1,train,scheme,method,model,points,Q);
                    calls(j,op) = max(1,min(5000,ceil(target/max(elapsed,1e-8))));
                end
                fprintf('Checked %s/%s/%s, RMSE %.7g, gaps %.3g %.3g\n', ...
                    field,scheme,method,checks(j,3),checks(j,1),checks(j,2));
            end
            % Rotate method order between passes to distribute timing drift.
            for k = 1:repeats
                for j = circshift(1:m,k-1)
                    for op = 1:3
                        if methods(j)=="estimate_data" && op==1
                            % This supplemental row only benchmarks the original evaluator.
                            continue
                        end
                        c = calls(j,op);
                        times(j,op,k) = measure(op,c,train,scheme,methods(j), ...
                            models{j},points,Q)/c;
                    end
                end
            end
            for j = 1:m
                model = models{j};
                x = squeeze(times(j,:,:))'.*[1e3,1e6/n,1e3];
                assert(all(isfinite(x(:,2:3)) & x(:,2:3)>0,'all'));
                if methods(j)~="estimate_data"
                    assert(all(isfinite(x(:,1)) & x(:,1)>0));
                end
                info = struct('dataset',field,'scheme',scheme,'method',methods(j), ...
                    'seed',seed,'n_train',size(train.X,1),'n_test',n);
                for k = 1:repeats
                    r = info;
                    r.block = k;
                    r.fit_calls = calls(j,1)*double(methods(j)~="estimate_data");
                    r.single_passes = calls(j,2);
                    r.batch_calls = calls(j,3);
                    r.fit_ms = x(k,1);
                    r.single_us = x(k,2);
                    r.batch_ms = x(k,3);
                    records = [records;r]; %#ok<AGROW>
                end
                stats = info;
                stats.repetitions = repeats;
                stats.data_bytes = 8*model.values;
                stats.explicit_index_bytes = model.indexBytes;
                stats.max_batch_gap = checks(j,1);
                stats.max_single_gap = checks(j,2);
                stats.rmse = checks(j,3);
                labels = ["fit_ms","single_us","batch_ms"];
                for op = 1:3
                    stats.(labels(op)) = median(x(:,op));
                    stats.(labels(op)+"_q1") = prctile(x(:,op),25);
                    stats.(labels(op)+"_q3") = prctile(x(:,op),75);
                end
                rows = [rows;stats]; %#ok<AGROW>
                fprintf('%s %s %s: fit %.4g ms, single %.4g us, batch %.4g ms\n', ...
                    field,scheme,methods(j),stats.fit_ms,stats.single_us,stats.batch_ms);
            end
        end
    end
    summary = struct2table(rows);
    blocks = struct2table(records);
    writetable(summary,fullfile(out,'summary.csv'));
    writetable(blocks,fullfile(out,'blocks.csv'));
    env = table(string(version),string(computer),string(getenv('PROCESSOR_IDENTIFIER')), ...
        maxNumCompThreads,repeats,target,'VariableNames', ...
        {'matlab','platform','processor','threads','blocks','target_seconds'});
    writetable(env,fullfile(out,'environment.csv'));
end

function seconds = measure(op,c,train,scheme,method,model,points,Q)
    start = tic;
    switch op
        case 1
            for i = 1:c
                result = prepare(train,scheme,method);
            end
        case 2
            for i = 1:c
                for h = 1:numel(points)
                    result = predict(model,points{h});
                end
            end
        case 3
            for i = 1:c
                result = predict(model,Q);
            end
    end
    seconds = toc(start);
    assert(~isempty(result));
end

function grid = make_grid(train,scheme)
    preserve = scheme=="grid";
    if preserve
        dims = arrayfun(@(k) numel(unique(train.X(:,k))),1:size(train.X,2));
    else
        dims = estimate_grid_size(train.X);
    end
    grid = create_grid_from_samples(train,dims,'interp','PreserveSampleGrid',preserve);
end

function model = prepare(train,scheme,method)
    model.method = method;
    model.indexBytes = 0;
    if method=="linear" || method=="natural"
        % The fixed training sets have unique rows. Use the same canonical
        % order as interpolation_predict, and share simplices across outputs.
        [X,idx] = sortrows(train.X);
        Y = train.Y(idx,:);
        model.values = numel(X)+numel(Y);
        if size(X,2)==2
            model.F = scatteredInterpolant(X,Y,char(method),'nearest');
        else
            model.X = X;
            model.Y = Y;
            model.tri = delaunayn(X);
            model.indexBytes = 8*numel(model.tri);
        end
        return
    end
    grid = make_grid(train,scheme);
    model.lo = min(grid.X);
    model.hi = max(grid.X);
    model.values = sum(grid.dims);
    if method=="B"
        values = reshape(grid.Y,[grid.dims size(grid.Y,2)]);
        model.F = griddedInterpolant(grid.centers,values,'linear','none');
        model.values = model.values+numel(values);
    else
        [~,~,V,W] = train_ts_model(grid,1e-2,1e-6,'Convexification','CNO');
        model.V = V;
        if method=="estimate_data"
            model.grid = grid;
            model.W = W;
            model.values = NaN;
        else
            for k = 1:numel(W)
                model.F{k} = griddedInterpolant(grid.centers(k),W{k},'linear','none');
            end
            model.values = model.values+numel(V)+sum(cellfun(@numel,W));
        end
    end
end

function Y = predict(model,Q)
    switch model.method
        case "TP"
            Q = max(model.lo,min(model.hi,Q));
            n = size(Q,1);
            d = size(Q,2);
            % Mix the same nodal weights and contract the core once for all outputs.
            Y = reshape(model.F{1}(Q(:,1)),n,[])*reshape(model.V,size(model.V,1),[]);
            for k = 2:d
                w = reshape(model.F{k}(Q(:,k)),n,[]);
                Y = reshape(Y,n,size(w,2),[]);
                Y = sum(Y.*w,2);
            end
            Y = reshape(Y,n,[]);
        case "estimate_data"
            result = estimate_data(struct('X',Q),model.grid,model.W,model.V);
            Y = result.Y;
        case "B"
            Q = max(model.lo,min(model.hi,Q));
            Y = reshape(model.F(Q),size(Q,1),[]);
        otherwise
            if size(Q,2)==2
                Y = model.F(Q);
            else
                [id,w] = tsearchn(model.X,model.tri,Q);
                inside = ~isnan(id);
                Y = zeros(size(Q,1),size(model.Y,2));
                nodes = model.tri(id(inside),:);
                if any(inside)
                    data = reshape(model.Y(nodes(:),:),size(nodes,1),size(nodes,2),[]);
                    Y(inside,:) = reshape(sum(w(inside,:).*data,2),size(nodes,1),[]);
                end
                if any(~inside)
                    Y(~inside,:) = model.Y(knnsearch(model.X,Q(~inside,:)),:);
                end
            end
    end
end

function Y = predict_rows(model,points)
    data = cellfun(@(q) predict(model,q),points,'UniformOutput',false);
    Y = vertcat(data{:});
end

function Y = original(train,test,scheme,method)
    if method=="linear" || method=="natural"
        Y = interpolation_predict(train,test,'Method',char(method),'Extrapolation','nearest');
        return
    end
    grid = make_grid(train,scheme);
    if method=="B"
        q = max(min(grid.X),min(max(grid.X),test.X));
        Y = zeros(size(test.Y));
        for j = 1:size(Y,2)
            F = griddedInterpolant(grid.centers,reshape(grid.Y(:,j),grid.dims),'linear','none');
            Y(:,j) = F(q);
        end
    else
        [~,~,V,W] = train_ts_model(grid,1e-2,1e-6,'Convexification','CNO');
        result = estimate_data(test,grid,W,V);
        Y = result.Y;
    end
end
