function monte_carlo(datasets, iterations, sampling, directory, ratios)
% MONTE_CARLO Run the original benchmark script with temporary selections.
%   monte_carlo("mimo",2,["random","grid"],tempdir)
%   monte_carlo(["franke","mimo"],1) or monte_carlo() for script defaults.
%   Pass [.1 .3 .5] as the fifth argument for the published ratio and seed order.
    arguments
        datasets (1,:) string = strings(1,0)
        iterations (1,:) double = zeros(1,0)
        sampling (1,:) string = strings(1,0)
        directory (1,1) string = ""
        ratios (1,:) double = zeros(1,0)
    end
    if ~isempty(iterations)
        validateattributes(iterations,{'numeric'},{'scalar','finite','integer','positive'});
    end
    if any(~ismember(sampling,["random","grid"]))
        error('mc:BadSampling','Choose random, grid or both.');
    end
    if ~isempty(ratios)
        validateattributes(ratios,{'double'},{'finite','real','>',0,'<',1});
        assert(numel(unique(round(100*ratios)))==numel(ratios),'Ratios must have distinct file tags.');
    end
    mc_options = struct('datasets',datasets,'iterations',iterations, ...
        'sampling',sampling,'directory',directory,'ratios',ratios); %#ok<NASGU>
    monte_carlo_simulation
end
