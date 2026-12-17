function export_truncation()
% Export the manuscript figure and table to results/truncation (no paper edits).
root = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(root,'results','truncation');
s = readtable(fullfile(out,'summary.csv'),'TextType','string');
h = readtable(fullfile(out,'hulls.csv'),'TextType','string');
assert(height(h)==812 && height(s)==800);
assert(max(h.node_gap)<1e-6 && max(h.test_gap)<1e-6);
tau = [.001 .005 .01 .025 .05 .1 .2];
sets = ["franke","NOAA_1"];
colors = [0.04 0.31 0.52; .78 .29 .06];
fig = figure('Visible','off','Color','w','Units','pixels','Position',[50 50 950 590]);
cleanup = onCleanup(@() close(fig));
if isprop(fig,'Theme'), fig.Theme = 'light'; end
layout = tiledlayout(fig,2,2,'Padding','compact','TileSpacing','compact');
titles = ["(a) Franke","(b) NOAA, January","(c) Franke","(d) NOAA, January"];
markers = {'o','s'};
for k=1:4
    ax = nexttile(layout); hold(ax,'on');
    ax.FontSize = 12; ax.FontName = 'Arial'; ax.Box='off'; ax.TickDir='out';
    ax.YGrid = 'on'; ax.GridAlpha = .12;
    u = s(s.dataset==sets(1+mod(k-1,2)) & s.scheme=="random" & s.ratio==.3,:);
    for j=1:2
        r = sortrows(u(u.eta==(j-1)*.20,:),'threshold');
        assert(isequal(r.threshold(2:end)',tau) && all(r.n==50));
        if k<3
            y = r.rmse(2:end);
            yline(ax,r.rmse(1),':','Color',colors(j,:),'LineWidth',1.6);
        else
            y = r.storage_ratio(2:end);
        end
        lineHandles(j) = plot(ax,1:7,y,'Color',colors(j,:),'LineWidth',1.7, ...
            'Marker',markers{j},'MarkerSize',6,'MarkerFaceColor','w'); %#ok<AGROW>
    end
    ax.XLim=[.8 7.2]; ax.XTick=1:7;
    if k>2
        yline(ax,1,':','Color',[.2 .2 .2],'LineWidth',1.6);
        ax.YLim=[0 3.2]; ax.YTick=0:1:3;
        ax.XTickLabel = {'0.001','0.005','0.01','0.025','0.05','0.1','0.2'};
        ax.XTickLabelRotation = 0;
        xlabel(ax,'Relative cutoff T_{sv}');
        ylabel(ax,'Mean coefficient ratio to B');
    else
        ax.XTickLabel={};
        if k==1
            ylabel(ax,'Mean RMSE'); ylim(ax,[.034 .074]);
        else
            ylabel(ax,'Mean RMSE (°C)'); ylim(ax,[.414 .426]);
        end
    end
    title(ax,titles(k),'FontSize',13);
end
lg = legend(lineHandles,{'No added noise','Added noise (\eta = 0.20)'}, ...
    'Orientation','horizontal','Box','off','FontSize',12);
lg.Layout.Tile = 'north';
exportgraphics(fig,fullfile(out,'truncation.pdf'),'ContentType','vector','BackgroundColor','white');
exportgraphics(fig,fullfile(out,'truncation.png'),'Resolution',120,'BackgroundColor','white');
% Compare hull width relative to the attained nodal range and median sum of
% absolute contributions. Each output is evaluated separately.
methods = ["CNO","SNNN","RNO-INO"];
labels = ["Franke","NOAA Jan.","MIMO ($\widehat y_2$)"];
names = ["franke","wind_temperature","mimo"];
f = fopen(fullfile(out,'hull_rows.tex'),'w');
assert(f~=-1); c = onCleanup(@() fclose(f));
for i=1:3
    for cutoff = [.01 .1]
        entry = strings(1,6);
        for j=1:3
            rows = h(h.scheme=="random" & h.dataset==names(i) & h.threshold==cutoff & ...
                h.method==methods(j) & h.output==1+(i==3),:);
            assert(height(rows)==10-9*(i==3));
            entry(j) = format_value(median(rows.width_ratio));
            entry(j+3) = format_value(median(rows.median_abs_sum));
        end
        fprintf(f,'%s & %.2f & %s %s\n',labels(i),cutoff,join(entry," & "),'\\');
    end
end
end

function label = format_value(v)
if v>=1000
    e = floor(log10(v));
    label = sprintf('$%.2f\\times10^{%d}$',v/10^e,e);
else
    label = sprintf('%.2f',v);
end
end
