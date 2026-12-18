function verify_research_fixes()
% Check rounding at a grid transition and the TS-T failure path without
% depending on the text, visibility or ordering of MATLAB warnings.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'auxiliary'),fullfile(root,'interpolation-algorithm'), ...
    fullfile(root,'tp-model-transformation'));
x = (0:6)';
for scale = [1 6 16]
    assert(estimate_grid_size(x*scale,'NeighborCount',1,'Alpha',1.5+eps(1.5))==10);
    assert(estimate_grid_size(x*scale,'NeighborCount',1,'Alpha',1.5+1e-9)==11);
end
data = get_dataset(20,'franke',1);
old = rng; restore = onCleanup(@() rng(old));
rng(51,'twister');
[t,~] = split_dataset(data,.3,'franke','random');
d = estimate_grid_size(t.X);
[~,s] = create_grid_from_samples(t,d,'tensor_completion');
assert(~s.completion_fallback && isempty(s.completion_error));
ref = create_grid_from_samples(t,d,'interp');

folder = tempname;
mkdir(folder);
file = fullfile(folder,'iHOOI.m');
state = warning('off','grid:CompletionFallback');
cleanup = onCleanup(@() restore_environment(folder,file,state));
fid = fopen(file,'w');
assert(fid>=0);
fprintf(fid,'function varargout=iHOOI(varargin)\nerror(''test:Forced'',''forced failure'');\nend\n');
fclose(fid);
addpath(folder,'-begin');
clear iHOOI
[g,s] = create_grid_from_samples(t,d,'tensor_completion');
assert(s.completion_fallback && contains(s.completion_error,'test:Forced'));
assert(isequal(g.Y,ref.Y));
disp('Grid rounding and TS-T fallback checks passed.');
end

function restore_environment(folder,file,state)
warning(state);
rmpath(folder);
clear iHOOI
if isfile(file), delete(file); end
rmdir(folder);
end
