function [summary,cv] = analyze_gaussian_range()
% Reproduce the auxiliary, reference, and inner five-fold range comparisons.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'));
old = rng; restore = onCleanup(@() rng(old));
out = fullfile(root,'results','gaussian_range');
if ~isfolder(out), mkdir(out); end
D = get_dataset(20,'gauss_mixture',1);
[x,y] = meshgrid(((0:19)+.5)/20);
A.X = [x(:),y(:)]; A.Y = D.evaluate(A.X);
assert(~any(ismember(A.X,D.X,'rows')));
ranges = [.05 .10 .125 .15 .175 .20 .225 .25 .275 .30 .35 .40 .50 .75 1 1.5];
ratios = [.1 .3 .5];
aux = zeros(150,numel(ranges)); ref = aux; validation = aux;
cv = table((1:150)',repelem(ratios',50),'VariableNames',{'seed','ratio'});
cv.range = nan(150,1); cv.rmse = nan(150,1);
for s=1:150
    rng(1000+s,'twister');
    [at,aq] = split_dataset(A,cv.ratio(s),'gauss_mixture','random');
    rng(s,'twister');
    [t,q] = split_dataset(D,cv.ratio(s),'gauss_mixture','random');
    rng(2000+s,'twister');
    fold = 1+mod(randperm(numel(t.Y))',5);
    for j=1:numel(ranges)
        m = struct('range',ranges(j));
        aux(s,j) = sqrt(mean((kriging_predict(at,aq,m)-aq.Y).^2));
        yh = nan(size(t.Y));
        for k=1:5
            idx = fold==k;
            train = struct('X',t.X(~idx,:),'Y',t.Y(~idx));
            yh(idx) = kriging_predict(train,struct('X',t.X(idx,:)),m);
        end
        validation(s,j) = sqrt(mean((yh-t.Y).^2));
    end
    [~,selected] = min(validation(s,:));
    cv.range(s) = ranges(selected);
    for j=1:numel(ranges)
        ref(s,j) = sqrt(mean((kriging_predict(t,q,struct('range',ranges(j)))-q.Y).^2));
    end
    cv.rmse(s) = ref(s,selected);
    if mod(s,50)==0, fprintf('Gaussian mixture: %d/150 splits\n',s); end
end
assert(all(isfinite([aux ref validation]),'all'));
[~,best] = min(mean(aux,1));
summary = table(ranges',mean(aux,1)','VariableNames',{'range','auxiliary'});
for j=1:3
    idx = cv.ratio==ratios(j);
    summary.(sprintf('mean%d',100*ratios(j))) = mean(ref(idx,:),1)';
    summary.(sprintf('sd%d',100*ratios(j))) = std(ref(idx,:),0,1)';
    fprintf('CV %.1f: median %.3f RMSE %.5f SD %.5f\n',ratios(j), ...
        median(cv.range(idx)),mean(cv.rmse(idx)),std(cv.rmse(idx)));
end
summary.reference = mean(ref,1)';
fprintf('Auxiliary selection %.3f, RMSE %.5f, reference %.5f\n', ...
    ranges(best),summary.auxiliary(best),summary.reference(best));
writetable(summary,fullfile(out,'summary.csv'));
writetable(cv,fullfile(out,'cv.csv'));
save(fullfile(out,'paired.mat'),'aux','ref','validation','ranges','cv');
end
