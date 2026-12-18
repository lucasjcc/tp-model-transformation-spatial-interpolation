function [Train_Dataset_Grid, grid_stats] = create_grid_from_samples(Train_Dataset, n_bins_vec, fill_method, varargin)
    % CREATE_GRID_FROM_SAMPLES Aggregate samples, then impute empty grid cells.
    % Inputs:
    %   Train_Dataset: X contains [N x D] coordinates; Y contains [N x P] responses.
    %   n_bins_vec: grid node counts for all D directions.
    %   fill_method: interp (default), linear, natural, global_mean, kriging,
    %       knn, tensor_completion, or none (retain missing values).
    %   'KrigingModel': struct forwarded to kriging_predict for that fill.
    %   'NeighborCount': number of nearest neighbors for knn (default 5).
    %   'PreserveSampleGrid': false (default). True keeps the original axes
    %       of a complete Cartesian sample grid, including nonuniform axes.
    %       n_bins_vec must match its distinct node counts. No imputation is
    %       needed; repeated observations at a node are averaged.
    % Outputs:
    %   Train_Dataset_Grid: grid coordinates, responses, centers and dims.
    %       For virtual grids (PreserveSampleGrid=false), constant axes
    %       within roundoff collapse to one node, even with explicit
    %       multi-node requests. Interpolation on the remaining axis is
    %       linear, with nearest-boundary extrapolation.
    %   grid_stats: optional diagnostics AFTER within-cell averaging and
    %               BEFORE imputation: .dims, .total_cells, .empty_cells,
    %               .empty_cells_pct (0 to 100). Empty means no observations.
    
    X_train = Train_Dataset.X;
    Y_train = Train_Dataset.Y;

    if nargin < 3
        fill_method = 'interp';
    end
    % Preserve the former numeric KNN argument and manual Kriging struct.
    if isscalar(varargin) && isnumeric(varargin{1}) && strcmpi(fill_method,'knn')
        varargin = {'NeighborCount',varargin{1}};
    elseif isscalar(varargin) && isstruct(varargin{1}) && strcmpi(fill_method,'kriging')
        varargin = {'KrigingModel',varargin{1}};
    end
    p = inputParser;
    p.PartialMatching = false;
    addParameter(p,'KrigingModel',struct(),@(v) isstruct(v) && (isscalar(v) || numel(v)==size(Y_train,2)));
    addParameter(p,'NeighborCount',5,@(v) isnumeric(v) && isscalar(v) && ...
        isfinite(v) && v >= 1 && v == fix(v));
    addParameter(p,'PreserveSampleGrid',false,@(v) ...
        (islogical(v) || isnumeric(v)) && isscalar(v) && isreal(v) && ...
        isfinite(v) && (v == 0 || v == 1));
    parse(p,varargin{:});
    options = p.Results;

    % Relative tolerance used by low-rank tensor completion.
    singular_value_tolerance = 1e-2;

    n_bins_vec = reshape(n_bins_vec, 1, []); 
    d = size(X_train,2);
    if isrow(Y_train) && size(X_train,1) > 1, Y_train = Y_train(:); end
    validateattributes(X_train,{'numeric'},{'2d','real','finite','nonempty'});
    validateattributes(n_bins_vec,{'numeric'},{'vector','numel',d,'integer','positive','finite'});
    validateattributes(Y_train,{'numeric'},{'2d','real','finite','nrows',size(X_train,1),'nonempty'});
    p_out = size(Y_train,2);
    centers = cell(1,d);
    min_v = min(X_train, [], 1);
    max_v = max(X_train, [], 1);
    % Virtual grids collapse constant axes to avoid repeated centers and
    % invalid histogram edges. Preserved grids use exact node membership.
    constant_axes = (max_v - min_v) <= 32 * eps(max(abs(X_train), [], 1));
    if ~options.PreserveSampleGrid
        n_bins_vec(constant_axes) = 1;
    end
    
    for i = 1:d
        if options.PreserveSampleGrid
            centers{i} = unique(X_train(:,i))';
            if numel(centers{i}) ~= n_bins_vec(i)
                error('grid:SampleGridMismatch', ...
                    'Preserved sample axes must match the requested node counts.');
            end
        elseif constant_axes(i)
            centers{i} = min_v(i);
        else
            centers{i} = linspace(min_v(i), max_v(i), n_bins_vec(i));
        end
    end
    if options.PreserveSampleGrid && ...
            size(unique(X_train,'rows'),1) ~= prod(n_bins_vec)
        error('grid:IncompleteSampleGrid', ...
            'PreserveSampleGrid requires a complete Cartesian sample grid.');
    end
    
    % Tensor modes follow ndgrid ordering: mode 1 is x1, mode 2 is x2.
    coords = cell(1,d);
    [coords{:}] = ndgrid(centers{:});
    grid_coordinates = reshape(cat(d+1,coords{:}),[],d);
    
    dims = n_bins_vec; 

    subs = zeros(size(X_train));
    
    for i = 1:d
        if options.PreserveSampleGrid
            % Exact node membership also preserves adjacent floating-point
            % coordinates whose midpoint would round onto an endpoint.
            [~,~,loc] = unique(X_train(:,i));
        else
            edges = [-inf, (centers{i}(1:end-1) + centers{i}(2:end))/2, inf];
            [~, ~, loc] = histcounts(X_train(:, i), edges);
        end
        subs(:, i) = loc;
    end
    
    % Keep bin indices within the dimensions accepted by accumarray.
    subs = max(1,min(subs,dims));
    grid_count = accumarray(subs, 1, dims, @sum, 0);
    Y_grid = zeros(prod(dims),p_out);
    for j = 1:p_out
        sums = accumarray(subs, Y_train(:,j), dims, @sum, NaN);
        Y_grid(:,j) = sums(:) ./ grid_count(:);
    end

    % Preserve occupancy before any fill method can conceal empty cells.
    grid_stats = struct('dims', dims, 'total_cells', prod(dims), ...
        'empty_cells', nnz(grid_count == 0), ...
        'empty_cells_pct', 100 * nnz(grid_count == 0) / prod(dims), ...
        'completion_fallback', false, 'completion_error', '');
    
    missing = grid_count(:) == 0;
    if any(missing) && ~strcmpi(fill_method,'none')
        known = struct('X',grid_coordinates(~missing,:), 'Y',Y_grid(~missing,:));
        query = struct('X',grid_coordinates(missing,:));
        switch lower(fill_method)
            case {'interp','linear','natural'}
                method = 'natural';
                if strcmpi(fill_method,'linear') || nnz(~constant_axes) > 3
                    method = 'linear';
                end
                predicted = interpolate_grid_points(known, query, method, constant_axes);
            case 'kriging'
                try
                    predicted = kriging_predict(known,query,options.KrigingModel);
                catch ME
                    warning('grid:KrigingFallback','Kriging failed, using linear interpolation: %s',ME.message);
                    predicted = interpolate_grid_points(known,query,'linear',constant_axes);
                end
            case 'global_mean'
                predicted = repmat(mean(Y_train,1,'omitnan'),nnz(missing),1);
            case 'knn'
                k = min(options.NeighborCount,size(known.X,1));
                [~,idx] = sort(spatial_distance(query.X,known.X),2);
                neighbors = reshape(known.Y(idx(:,1:k),:),nnz(missing),k,p_out);
                predicted = reshape(mean(neighbors,2),[],p_out);
            case 'tensor_completion'
                % Impute each field on the same spatial mask before joint HOSVD.
                predicted = zeros(nnz(missing),p_out);
                try
                    for j = 1:p_out
                        [~,~,completed] = iHOOI(reshape(Y_grid(:,j),dims),singular_value_tolerance);
                        predicted(:,j) = completed(missing);
                    end
                catch ME
                    grid_stats.completion_fallback = true;
                    grid_stats.completion_error = sprintf('%s: %s', ME.identifier, ME.message);
                    warning('grid:CompletionFallback','Tensor completion failed, using interpolation: %s',ME.message);
                    method = 'natural';
                    if d > 3, method = 'linear'; end
                    predicted = interpolate_grid_points(known,query,method,constant_axes);
                end
            otherwise
                error('Unknown method.');
        end
        Y_grid(missing,:) = predicted;
    end
    Train_Dataset_Grid.Y = Y_grid;
    Train_Dataset_Grid.X = grid_coordinates;
    Train_Dataset_Grid.centers = centers;
    Train_Dataset_Grid.dims = dims;
end

function predictions = interpolate_grid_points(known, query, method, constant_axes)
    % INTERPOLATE_GRID_POINTS Fill query nodes, including collapsed grids.
    %   known has X/Y samples; query.X contains targets. method selects
    %   interpolation; constant_axes marks collapsed coordinate axes.
    %   predictions is one response per query, with boundary clamping in 1-D.
    % A collapsed grid cannot form a 2-D triangulation. Interpolate along
    % its active axis, or use the only known value if one cell is occupied.
    active = find(~constant_axes);
    if isempty(active) || size(known.X,1) == 1
        predictions = repmat(known.Y(1,:), size(query.X, 1), 1);
    elseif isscalar(active)
        coordinates = known.X(:, active);
        targets = max(min(coordinates), min(max(coordinates), query.X(:, active)));
        predictions = interp1(coordinates, known.Y, targets, 'linear');
    else
        known.X = known.X(:,active);
        query.X = query.X(:,active);
        predictions = interpolation_predict(known, query, ...
            'Method', method, 'Extrapolation', 'nearest');
    end
end
