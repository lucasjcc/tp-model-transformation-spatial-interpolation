function Estimated_Dataset = estimate_data(Test_Dataset, Train_Dataset_Grid, weights, S, varargin)
% ESTIMATE_DATA Evaluate a multi-output convex TP model using linear weights.
%   Test_Dataset.X: finite [N x D]; Y is not needed.
%   Train_Dataset_Grid.X: original grid coordinates; weights={W1,...,WD}.
%   S: core of size [L1,...,LD,P] with P outputs per rule.
%   'Extrapolation': 'clamp' (default) limits queries to the grid box and
%   extends its boundary values; 'error' rejects external queries.
%   Output X retains ORIGINAL queries; Y is [N x P]; outside_grid records
%   which queries lie outside the box. Clamping does not certify field
%   accuracy outside the sampled domain.
    p = inputParser;
    p.PartialMatching = false;
    addParameter(p,'Extrapolation','clamp', ...
        @(v) ((ischar(v) && isrow(v)) || (isstring(v) && isscalar(v))) && any(strcmpi(v,{'clamp','error'})));
    parse(p,varargin{:});
    X = Test_Dataset.X;
    d = size(Train_Dataset_Grid.X,2);
    validateattributes(X,{'numeric'},{'2d','real','finite','ncols',d});
    validateattributes(S,{'numeric'},{'real','finite','nonempty'});
    if ~iscell(weights) || numel(weights) ~= d || ndims(S) > d+1
        error('tp:BadWeights','Expected one factor per input and at most one trailing output mode.');
    end
    axes = cell(1,d);
    for mode = 1:d
        axes{mode} = unique(Train_Dataset_Grid.X(:,mode));
        validateattributes(weights{mode},{'numeric'},{'2d','real','finite','nonempty'});
        if size(weights{mode},1) ~= numel(axes{mode}) || size(weights{mode},2) ~= size(S,mode)
            error('tp:BadWeights','Factor dimensions do not match grid/core in mode %d.',mode);
        end
        if min(weights{mode}(:)) < -1e-10 || norm(sum(weights{mode},2)-1,inf) > 1e-8
            error('tp:NotConvex','Prediction requires convex weights at the grid nodes.');
        end
    end
    lower = cellfun(@min,axes);
    upper = cellfun(@max,axes);
    outside = any(X < lower | X > upper,2);
    if strcmpi(p.Results.Extrapolation,'error') && any(outside)
        error('tp:OutsideGrid','Queries outside the grid box are not allowed.');
    end
    queries = max(lower,min(upper,double(X)));
    Estimated_Dataset.X = X;
    Estimated_Dataset.outside_grid = outside;
    n = size(X,1);
    outputs = size(S,d+1);
    Estimated_Dataset.Y = zeros(n,outputs);
    if n == 0, return; end
    mu = cell(1,d);
    for mode = 1:d
        if isscalar(axes{mode})
            mu{mode} = repmat(weights{mode},n,1);
        else
            mu{mode} = interp1(axes{mode},weights{mode},queries(:,mode),'linear');
        end
    end
    if d == 2 && outputs == 1
        for i = 1:n
            Estimated_Dataset.Y(i) = mu{1}(i,:)*S*mu{2}(i,:)';
        end
        return;
    end
    % Contract the first index fastest, as in ndgrid. Limit temporary storage.
    first = reshape(S,size(S,1),[]);
    batch = max(1,floor(1e6/size(first,2)));
    for start = 1:batch:n
        rows = start:min(start+batch-1,n);
        y = mu{1}(rows,:)*first;
        for mode = 2:d
            y = reshape(y,numel(rows),size(S,mode),[]);
            y = sum(y .* mu{mode}(rows,:),2);
        end
        Estimated_Dataset.Y(rows,:) = reshape(y,numel(rows),outputs);
    end
end
