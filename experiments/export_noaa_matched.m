function export_noaa_matched()
% EXPORT_NOAA_MATCHED Generate English LaTeX rows and a vector PDF from the replay.
% Run after analyze_noaa_matched. Copy outputs into the article as needed.
    root = fileparts(fileparts(mfilename('fullpath')));
    out = fullfile(root,'results','noaa_matched');
    T = readtable(fullfile(out,'summary.csv'));
    T = sortrows(T,{'month','ratio'});
    months = {'Jan','Feb','Mar','Apr','May','Jun'};
    assert(isequal(T.month,repelem((1:6)',3)) && ...
        isequal(T.ratio,repmat([.1;.3;.5],6,1)) && all(T.n==50));
    file = fopen(fullfile(out,'noaa_matched_rows.tex'),'wt');
    assert(file~=-1);
    closeTable = onCleanup(@() fclose(file));
    for i = 1:height(T)
        label = '';
        if mod(i-1,3)==0
            label = months{T.month(i)};
            if i>1, fprintf(file,'%s\n','\addlinespace[3pt]'); end
        end
        fprintf(file,['%s & $%d\\%%$ & \\rmsecell{%.4f}{%.4f} & $%+.5f$ & $%+.5f$ ' ...
            '& $%+.5f$ & $[%+.5f,\\,%+.5f]$ & %d \\\\\n'], ...
            label,round(100*T.ratio(i)),T.mean_natural(i),T.sd_natural(i), ...
            T.natural_minus_linear(i),T.B_minus_natural(i),T.TSI_minus_natural(i), ...
            T.ci_low(i),T.ci_high(i),T.TSI_wins(i));
    end

    % Show the change of comparator on one common horizontal scale.
    fig = figure('Visible','off','Color','w','Units','pixels','Position',[80 80 940 336]);
    cleanup = onCleanup(@() close(fig));
    if isprop(fig,'Theme'), fig.Theme = 'light'; end
    layout = tiledlayout(fig,1,3,'TileSpacing','compact','Padding','compact');
    blue = [0.05 .32 .57];
    orange = [.78 .28 .04];
    for j = 1:3
        ax = nexttile(layout);
        set(ax,'Color','w','XColor','k','YColor','k');
        hold(ax,'on');
        t = T(j:3:end,:);
        x1 = t.mean_TSI-t.mean_linear;
        x2 = t.TSI_minus_natural;
        y = (6:-1:1)';
        xline(ax,0,'-','Color',[.30 .33 .36],'LineWidth',1.2);
        plot(ax,[x1 x2]',[y y]','Color',[.60 .65 .70],'LineWidth',1.7);
        p1 = plot(ax,x1,y,'o','Color',blue,'MarkerFaceColor','w','MarkerSize',7,'LineWidth',1.6);
        p2 = plot(ax,x2,y,'d','Color',orange,'MarkerFaceColor',orange,'MarkerSize',7);
        set(ax,'YLim',[.45 6.55],'YTick',1:6,'YTickLabel',fliplr(months), ...
            'XLim',[-.027 .032],'XTick',-.02:.01:.03,'XGrid','on','TickDir','out', ...
            'FontName','Arial','FontSize',12,'TickLength',[.01 .01],'Box','off');
        xtickformat(ax,'%.2f');
        xtickangle(ax,0);
        title(ax,sprintf('%d%% training',round(100*t.ratio(1))),'Color','k','FontSize',13);
    end
    xlabel(layout,'Mean paired RMSE difference (TS-I minus direct method, ^{\circ}C)','Color','k','FontSize',13);
    lg = legend([p1 p2],{'Direct linear','Direct natural neighbor'}, ...
        'Orientation','horizontal','Box','off','TextColor','k','FontSize',12);
    lg.Layout.Tile = 'south';
    exportgraphics(fig,fullfile(out,'noaa_matched.pdf'),'ContentType','vector','BackgroundColor','white');
end
