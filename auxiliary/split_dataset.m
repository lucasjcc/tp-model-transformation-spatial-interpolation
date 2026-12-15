function [Train_Dataset, Test_Dataset] = split_dataset(Dataset, train_ratio, dataset_type, sampling_method)
% SPLIT_DATASET Partition X/Y observations into training and test structures.
%   Dataset has [N x D] coordinates and [N x P] responses. Grid sampling
%   selects a Cartesian subgrid, falling back to random for incomplete grids.
%   Outputs contain disjoint subsets in their X and Y fields.
    if train_ratio <= 0 || train_ratio >= 1
        error("train_ratio must be between 0 and 1 (e.g., 0.7).");
    end

    n_total_samples = size(Dataset.X, 1);
    indices = 1:n_total_samples;

    if strcmpi(sampling_method, "random")
        rand_indices = randperm(n_total_samples);
        n_train = round(train_ratio * n_total_samples);

        train_idx = rand_indices(1:n_train);
        test_idx  = rand_indices(n_train+1:end);

    elseif strcmpi(sampling_method, "grid")
        d = size(Dataset.X,2);
        dims = arrayfun(@(j) numel(unique(Dataset.X(:,j))), 1:d);
        if prod(dims) ~= n_total_samples || size(unique(Dataset.X,'rows'),1) ~= n_total_samples
            warning('Incomplete Cartesian grid. Reverting to random.');
            [Train_Dataset, Test_Dataset] = split_dataset(Dataset, train_ratio, dataset_type, "random");
            return;
        end
        target = floor(train_ratio * n_total_samples);
        counts = round(dims * (target / n_total_samples)^(1/d));
        counts = min(dims, max(min(2,dims), counts));
        if all(counts == dims)
            [~,axis_idx] = max(dims);
            if dims(axis_idx) <= 2
                error('grid:TooSmall','Cannot hold out nodes while retaining both endpoints on each axis.');
            end
            counts(axis_idx) = counts(axis_idx)-1;
        end
        train_mask = true(n_total_samples,1);
        for j = 1:d
            nodes = unique(Dataset.X(:,j));
            selected = round(linspace(1,dims(j),counts(j)));
            train_mask = train_mask & ismember(Dataset.X(:,j),nodes(selected));
        end
        train_idx = indices(train_mask);
        test_idx = indices(~train_mask);
        fprintf('Grid Sampling: %s sub-grid. Effective ratio = %.2f%% (Target: %.2f%%)\n', ...
            strjoin(string(counts),' x '), 100*numel(train_idx)/n_total_samples, 100*train_ratio);
    else
        error("Unknown sampling method. Use 'random' or 'grid'.");
    end

    Train_Dataset.X = Dataset.X(train_idx, :);
    Train_Dataset.Y = Dataset.Y(train_idx, :);

    Test_Dataset.X = Dataset.X(test_idx, :);
    Test_Dataset.Y = Dataset.Y(test_idx, :);
end
