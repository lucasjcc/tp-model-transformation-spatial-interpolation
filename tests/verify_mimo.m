function verify_mimo()
% VERIFY_MIMO Run from the project root with addpath('tests'); verify_mimo
    addpath('auxiliary','interpolation-algorithm','tp-model-transformation', ...
        'model-analyzes','formal-guarantees');
    state = rng;
    restore = onCleanup(@() rng(state));
    rng(1);
    D = get_dataset(5,'mimo',1);
    assert(isequal(size(D.X),[625,4]) && isequal(size(D.Y),[625,3]));
    assert(isequal(D.evaluate(D.X),D.Y));
    assert(norm(D.Y(:,1)-D.X*[0.4;-0.3;0.2;0.1],inf)<1e-14);
    assert(isequal(D.Y(:,2),(2*D.X(:,1)-1).*(2*D.X(:,2)-1)));
    contrast = D.Y(:,3)-0.5*D.Y(:,1)-0.25*D.Y(:,2);
    assert(norm(contrast-0.75*D.X(:,4).*(D.X(:,3)==0.25),inf)<1e-14);
    probe = D.evaluate([0 0 0.125 1; 0 0 0.375 1; 0 0 0.625 1]);
    assert(norm(probe*[-0.5;-0.25;1]-[0.375;0.375;0],inf)<1e-14);

    [T,Q] = split_dataset(D,0.5,'mimo','grid');
    [G,stats] = create_grid_from_samples(T,[4 4 4 4],'none','PreserveSampleGrid',true);
    assert(stats.empty_cells==0 && isequal(G.Y,T.Y) && isequal(G.X,T.X));
    for method = ["CNO","SNNN","RNO-INO"]
        [~,~,S,U,H,info] = train_ts_model(G,1e-2,1e-6,'Convexification',method);
        assert(isequal(size(H),[4 4 4 4 3]) && numel(U)==4 && info.reconstruction_error<1e-9);
        assert(size(S,5)==3 && numel(S)==3*prod(cellfun(@(w)size(w,2),U)));
        fit = estimate_data(G,G,U,S);
        assert(max(abs(fit.Y-G.Y),[],'all')<1e-9);
        E = estimate_data(Q,G,U,S);
        assert(isequal(size(E.Y),[369 3]) && ~any(E.outside_grid));
        % The grid omits the right endpoint of the peak at x3 = 0.5.
        assert(max(abs(E.Y(:,1:2)-Q.Y(:,1:2)),[],'all')<1e-9);
        assert(abs(max(abs(E.Y(:,3)-Q.Y(:,3)))-0.375)<1e-9);
        % Compare against independent multilinear interpolation of each field.
        for j = 1:3
            F = griddedInterpolant(G.centers,H(:,:,:,:,j),'linear');
            assert(norm(F(Q.X)-E.Y(:,j),inf)<1e-9);
        end
        outside = estimate_data(struct('X',[0 0 0 2]),G,U,S);
        assert(outside.outside_grid && norm(outside.Y-D.evaluate([0 0 0 1]))<1e-9);
    end

    [T,Q] = split_dataset(D,0.1,'mimo','random');
    dims = estimate_grid_size(T.X);
    assert(isequal(size(T.Y),[63 3]) && isempty(intersect(T.X,Q.X,'rows')));
    raw = create_grid_from_samples(T,dims,'none');
    for fill = ["global_mean","interp","kriging","knn","tensor_completion","none"]
        G = create_grid_from_samples(T,dims,fill);
        if fill~="none", assert(all(isfinite(G.Y),'all')); end
        [~,~,S,U,H] = train_ts_model(G,1e-2,1e-6,'Convexification','SNNN');
        known = isfinite(raw.Y);
        assert(all(isfinite(H(:))) && isequal(H(known),raw.Y(known)));
        E = estimate_data(Q,G,U,S);
        assert(isequal(size(E.Y),size(Q.Y)) && all(isfinite(E.Y),'all'));
    end
    [Y,V,models] = kriging_predict(T,Q);
    assert(numel(models)==3 && isequal(size(V),size(Q.Y)));
    assert(isequal(Y,kriging_predict(T,Q,models)));
    assert(numel(fit_variogram(T))==3);
    T.Y(:,3) = 1;
    [Y,~,models] = kriging_predict(T,Q,struct('fit_variogram',true));
    assert(numel(models)==3 && all(Y(:,3)==1));
    assert(isequal(idw_predict(T,T),T.Y));
    [~,~,rmse,~,~,~,~,channels] = calculate_erros(Q.Y,E.Y);
    assert(abs(rmse^2-mean(channels(:,3).^2))<1e-12);

    % Scalar smoke tests use the original two-axis subgrid for each benchmark.
    for name = ["linear_sine","exp_2d","franke","peaks","sinc","gauss_mixture","saddle","wind_temperature"]
        D = get_dataset(20,name,1);
        [T,Q] = split_dataset(D,0.5,name,'grid');
        assert(isequal(size(T.X),[196 2]) && isequal(size(Q.Y),[204 1]));
        G = create_grid_from_samples(T,[14 14],'interp','PreserveSampleGrid',true);
        [~,~,S,U] = train_ts_model(G,1e-2,1e-6,'Convexification','SNNN');
        E = estimate_data(Q,G,U,S);
        assert(iscolumn(E.Y) && all(isfinite(E.Y)) && ismatrix(S));
    end
    disp('MIMO and scalar checks passed.');
end
