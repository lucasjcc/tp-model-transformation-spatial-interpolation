function export_structural_cases()
% Rebuild the four structural illustrations from analyze_structural_cases.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'auxiliary'));
out = fullfile(root,'results','structural_cases');
m = {load(fullfile(out,'mimo_grid.mat')),load(fullfile(out,'mimo_random.mat'))};
names = ["Grid","Random"];
fig = panels(4,2);
for k=1:4
    for j=1:2
        nexttile;
        h = plot(m{j}.g.centers{k},m{j}.W{k},'-o','MarkerSize',3);
        yline(.5,':'); ylim([0 1.02]);
        title(sprintf('%s, x_%d',names(j),k));
        ylabel('Weight'); legend(h,string(1:numel(h)),'Location','eastoutside');
    end
end
finish(fig,out,'mimo_weights');

fig = panels(1,2);
x = (0:.005:1)'; u = ones(size(x));
nexttile; hold on;
for b=[0 .5 1]
    y = predict_at(m{1},[x b*u .25*u u]);
    plot(x,y(:,2),'DisplayName',sprintf('x_2 = %.1f',b));
end
title('(a) Grid'); xlabel('x_1'); ylabel('Predicted y_2'); legend('Location','best');
nexttile; hold on;
plot(x,.75*max(0,1-4*abs(x-.25)),'k','LineWidth',2,'DisplayName','Reference');
for j=1:2
    y = predict_at(m{j},[u u x u]);
    plot(x,y*[-.5;-.25;1],'--','DisplayName',names(j));
end
title('(b) Output contrast'); xlabel('x_3'); ylabel('Contrast'); legend('Location','best');
finish(fig,out,'mimo_effects');

models = {load(fullfile(out,'wind_temperature_random.mat')), ...
    load(fullfile(out,'wind_temperature_grid.mat'))};
s = models{1};
lon = unique(s.q.X(:,1)); lat = unique(s.q.X(:,2));
assert(numel(lon)==20 && numel(lat)==20);
point = double([lon(11) lat(11)]);
fig = panels(3,2);
labels = ["(a) Longitude","(b) Latitude"];
w = cell(1,2);
for k=1:2
    nexttile;
    v = s.g.centers{k};
    w{k} = interp1(v,s.W{k},point(k));
    plot(v,s.W{k}); xline(point(k),'k--');
    title(labels(k)); xlabel('Degrees'); ylabel('Weight');
end
Z = s.V.*(w{1}'*w{2});
assert(abs(sum(Z,'all')-predict_at(s,point))<1e-9);
fprintf('Signed totals %.8f %.8f, prediction %.8f\n',sum(Z(Z>0)),sum(Z(Z<0)),sum(Z,'all'));
cells = {s.V,Z}; labels = ["(c) Consequents","(d) Signed contributions"];
for j=1:2
    nexttile; imagesc(cells{j}); colorbar; axis xy;
    title(labels(j)+" (°C)"); xlabel('Latitude index'); ylabel('Longitude index');
    for col=[3 14]
        rectangle('Position',[col-.5 5.5 1 1],'EdgeColor','r','LineWidth',1.5);
    end
end
nexttile([1 2]);
x = linspace(min(s.q.X(:,1)),max(s.q.X(:,1)),501)';
idx = s.q.X(:,2)==point(2);
assert(any(idx) && any(all(s.q.X==point,2)));
F = griddedInterpolant(s.g.centers,reshape(s.nodal,s.g.dims),'linear');
A = griddedInterpolant(s.g.centers,reshape(abs(s.nodal),s.g.dims),'linear');
X = min(max(s.g.X),max(min(s.g.X),s.q.X));
fprintf('Local basis: median %.8f, max residual %.8g\n', ...
    median(A(X(:,1),X(:,2))),max(abs(F(X(:,1),X(:,2))-s.pred)));
for col=[14 3]
    fprintf('Rule (6,%d): weight %.8f, vertex %.8f, contribution %.8f\n', ...
        col,w{1}(6)*w{2}(col),s.V(6,col),Z(6,col));
end
plot(x,predict_at(s,[x repmat(point(2),size(x))]),'-',s.q.X(idx,1),s.q.Y(idx),'ko');
title('(e) January NOAA at 4.605° N'); xlabel('Longitude (degrees east)');
ylabel('Anomaly (°C)'); legend('TS-I','Test nodes');
finish(fig,out,'noaa_rule_interpretation');

fig = panels(2,2);
for j=1:2
    s = models{j}; X = s.q.X;
    nexttile; scatter(X(:,1),X(:,2),18,s.local.change,'filled'); colorbar;
    title(names(3-j)+" | Local change (°C)"); xlabel('Longitude (°E)'); ylabel('Latitude (°N)');
    nexttile; hold on;
    for k=[-1 1]
        idx = s.local.sign==k;
        scatter(X(idx,1),X(idx,2),16,'filled');
    end
    idx = s.local.sign==0; plot(X(idx,1),X(idx,2),'kx');
    idx = s.local.global; plot(X(idx,1),X(idx,2),'k.');
    legend('Negative','Positive','Uncertain','Global','Location','southoutside','NumColumns',2);
    title(names(3-j)+" | Sign"); xlabel('Longitude (°E)'); ylabel('Latitude (°N)');
end
finish(fig,out,'noaa_robustness');
end

function y = predict_at(s,X)
p = estimate_data(struct('X',X),s.g,s.W,s.V);
y = p.Y;
end

function fig = panels(rows,cols)
fig = figure('Visible','off','Color','w','Position',[20 20 940 310*rows]);
tiledlayout(fig,rows,cols,'TileSpacing','compact');
end

function finish(fig,out,name)
exportgraphics(fig,fullfile(out,[name '.pdf']),'ContentType','vector');
close(fig);
end
