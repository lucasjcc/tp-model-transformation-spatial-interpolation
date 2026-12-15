function plot_mimo_slices(reference, prediction, train, grid)
% PLOT_MIMO_SLICES Plot coordinate projections and a common observed (x3,x4) slice.
    figure('Name','Training projections');
    tiledlayout(1,2);
    for j = [1,3]
        nexttile;
        scatter(train.X(:,j),train.X(:,j+1),18,'filled');
        xline(grid.centers{j},':');
        yline(grid.centers{j+1},':');
        xlabel(sprintf('x_%d',j)); ylabel(sprintf('x_%d',j+1));
        axis square;
    end
    sgtitle('Training projections and TP grid lines');

    [~,idx] = min(sum((train.X(:,3:4)-0.5).^2,2));
    fixed = train.X(idx,3:4);
    rows = all(reference.X(:,3:4)==fixed,2);
    observed = all(train.X(:,3:4)==fixed,2);
    x = unique(reference.X(rows,1));
    y = unique(reference.X(rows,2));
    figure('Name','MIMO fields','Position',[100,100,1000,830]);
    tiledlayout(size(reference.Y,2),3,'TileSpacing','compact');
    for j = 1:size(reference.Y,2)
        actual = reference.Y(rows,j);
        fitted = prediction.Y(rows,j);
        limits = [min([actual;fitted]),max([actual;fitted])];
        fields = [actual,fitted,abs(actual-fitted)];
        titles = ["Reference","TP reconstruction","Absolute error"];
        for col = 1:3
            nexttile;
            imagesc(x,y,reshape(fields(:,col),numel(x),numel(y))');
            axis xy square; colorbar;
            if col < 3 && diff(limits)>0, clim(limits); end
            if col == 1
                hold on;
                scatter(train.X(observed,1),train.X(observed,2),14,'k','filled');
            end
            xlabel('x_1'); ylabel('x_2');
            title(sprintf('y_%d  %s',j,titles(col)));
        end
    end
    sgtitle(sprintf('x_3 = %.3g, x_4 = %.3g   (dots mark training nodes)',fixed));
end
