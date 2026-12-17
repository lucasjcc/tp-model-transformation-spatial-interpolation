function s = summarize_truncation()
% Reconcile the explicit hull study with the sweeps and aggregate paired results.
root = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(root,'results','truncation');
m = readtable(fullfile(out,'mimo_runs.csv'));
t = readtable(fullfile(out,'runs.csv'),'TextType','string');
h = readtable(fullfile(out,'hulls.csv'),'TextType','string');
assert(height(m)==400 && height(t)==28240 && height(h)==812);
assert(all(isfinite(m.rmse)) && max(h.node_gap)<1e-6 && max(h.test_gap)<1e-6);
[g,s] = findgroups(m(:,'threshold'));
for key = ["rmse","rmse_1","rmse_2","rmse_3","rules","coeff","storage_ratio","delta_B"]
    s.(key) = splitapply(@mean,m.(key),g);
end
s.sd_rmse = splitapply(@std,m.rmse,g);
s.sd_delta_B = splitapply(@std,m.delta_B,g);
s.lower_rmse = splitapply(@sum,double(m.delta_B < -1e-10),g);
s.fewer_coeff = splitapply(@sum,double(m.storage_ratio<1),g);
s.both = splitapply(@sum,double(m.storage_ratio<1 & m.delta_B < -1e-10),g);
assert(all(splitapply(@numel,m.seed,g)==50));
writetable(s,fullfile(out,'mimo_summary.csv'));
% Compare reported CNO sizes and RMSEs, including MIMO seed 1.
models = h(h.output==1 & ~ismember(h.method,["Local","B"]),:);
[group,~] = findgroups(models(:,{'dataset','scheme','seed','threshold'}));
assert(all(splitapply(@numel,models.rules,group)==3));
assert(all(splitapply(@(x) max(x)-min(x),models.rules,group)==0));
matched = 0;
for i=find(models.method=="CNO")'
    row = models(i,:);
    if row.dataset=="mimo"
        if row.scheme=="grid", continue; end
        u = m(m.seed==row.seed & m.threshold==row.threshold,:);
    else
        tag = row.dataset;
        if tag=="wind_temperature", tag="NOAA_1"; end
        u = t(t.dataset==tag & t.ratio==row.ratio & t.eta==0 & t.scheme==row.scheme & ...
            (t.seed==row.seed | t.scheme=="grid") & t.threshold==row.threshold,:);
    end
    assert(height(u)==1 && u.coeff==row.coeff && u.rules==row.rules && abs(u.rmse-row.rmse_joint)<1e-6);
    matched = matched+1;
end
fprintf('%d explicit CNO fits matched. %d sets of three hulls checked.\n',matched,max(group));
% Positive reductions in both criteria; ignore differences at roundoff scale.
z = t(t.eta==0 & t.threshold>0,:);
[group,counts] = findgroups(z(:,{'scheme','threshold'}));
counts.cases = splitapply(@numel,z.coeff,group);
counts.fewer_coeff = splitapply(@sum,double(z.storage_ratio<1),group);
counts.both = splitapply(@sum,double(z.storage_ratio<1 & z.delta_B < -1e-10),group);
writetable(counts,fullfile(out,'counts.csv'));
disp(s)
end
