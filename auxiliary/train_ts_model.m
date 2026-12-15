function [U_canonical, S_canonical, S_convex, U_convex, Imputed_Tensor, info] = ...
        train_ts_model(Train_Dataset_Grid, singular_value_tolerance, convexification_tolerance, varargin)
% TRAIN_TS_MODEL Fit a shared-antecedent TP model with selectable convexification.
%   [Uc,Sc,S,W,A,info] = train_ts_model(grid,Tsv,Tconv,...)
%   grid.X: complete ndgrid-ordered [N x D]; grid.Y: [N x P], NaNs allowed.
%   'Convexification': 'SNNN', 'CNO', 'RNO-INO' (default, case-insensitive).
%   'CNOOptions': options struct for cno_matrix, used only for CNO.
%   singular_value_tolerance is in (0,1]; convexification_tolerance is positive.
%   U_canonical/S_canonical are the truncated factors/core; U_convex/S_convex
%   are the equivalent convex factors/core. Imputed_Tensor is the filled grid.
%   info.type, info.mode and info.reconstruction_error diagnose the hull
%   transformation, separately from HOSVD truncation or imputation error.
%   Each canonical factor satisfies Uc{n}=W{n}*V{n}; V{n} transforms Sc.
    p = inputParser;
    p.PartialMatching = false;
    choices = {'SNNN','CNO','RNO-INO'};
    addParameter(p,'Convexification','RNO-INO', ...
        @(v) ((ischar(v) && isrow(v)) || (isstring(v) && isscalar(v))) && any(strcmpi(v,choices)));
    addParameter(p,'CNOOptions',struct(),@(v) isstruct(v) && isscalar(v));
    parse(p,varargin{:});
    type = upper(char(p.Results.Convexification));
    validateattributes(singular_value_tolerance,{'numeric'}, ...
        {'scalar','real','finite','>',0,'<=',1});
    validateattributes(convexification_tolerance,{'numeric'}, ...
        {'scalar','real','finite','positive'});
    X = Train_Dataset_Grid.X;
    Y = Train_Dataset_Grid.Y;
    validateattributes(X,{'numeric'},{'2d','real','finite','nonempty'});
    validateattributes(Y,{'numeric'},{'2d','real','nonempty','nrows',size(X,1)});
    d = size(X,2);
    outputs = size(Y,2);
    dims = arrayfun(@(j) numel(unique(X(:,j))),1:d);
    if prod(dims) ~= size(X,1) || ~issortedrows(X,d:-1:1) || any(all(diff(X,1,1)==0,2))
        error('tp:BadGrid','Expected a complete Cartesian grid in ndgrid order.');
    end
    Tensor = reshape(double(Y),[dims,outputs]);
    if any(isinf(Tensor(:)))
        error('tp:BadGrid','Grid responses may contain NaN, but not Inf.');
    end
    % Complete missing observations without treating outputs as spatial modes.
    if outputs > 1 && any(isnan(Tensor(:)))
        for j = 1:outputs
            if any(isnan(Y(:,j)))
                [~,~,filled] = iHOOI(reshape(Y(:,j),dims),singular_value_tolerance);
                Y(:,j) = filled(:);
            end
        end
        Tensor = reshape(Y,[dims,outputs]);
    end
    if any(isnan(Tensor(:)))
        [U_canonical,S_canonical,Imputed_Tensor] = iHOOI(Tensor,singular_value_tolerance);
    elseif ~any(Tensor(:))
        % Zero tensors have a valid one-component representation. The legacy
        % HOSVD ratio sigma/sigma(1) is undefined when all singular values vanish.
        U_canonical = arrayfun(@(n) ones(n,1)/sqrt(n),dims','UniformOutput',false);
        S_canonical = zeros([ones(1,d),outputs]);
        Imputed_Tensor = Tensor;
    else
        [U_canonical,S_canonical] = hosvd_sampled_func(Tensor,ndims(Tensor)-d,singular_value_tolerance);
        Imputed_Tensor = Tensor;
    end
    S_convex = S_canonical;
    U_convex = cell(1,d);
    info.type = type;
    info.mode = cell(1,d);
    for mode = 1:d
        [U_convex{mode},vertices,info.mode{mode}] = convexify_matrix( ...
            U_canonical{mode},type,convexification_tolerance,p.Results.CNOOptions);
        S_convex = n_mode_product(S_convex,vertices,mode);
    end
    original = S_canonical;
    reconstructed = S_convex;
    for mode = 1:d
        original = n_mode_product(original,U_canonical{mode},mode);
        reconstructed = n_mode_product(reconstructed,U_convex{mode},mode);
    end
    info.reconstruction_error = norm(reconstructed(:)-original(:))/max(norm(original(:)),realmin);
    if any(~isfinite(S_convex(:))) || info.reconstruction_error > max(1e-10,10*convexification_tolerance)
        error('tp:ReconstructionLost','Convexification did not preserve the canonical tensor.');
    end
end
