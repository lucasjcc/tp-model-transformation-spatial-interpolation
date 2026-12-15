function monte_carlo(datasets, iterations, sampling, directory)
% MONTE_CARLO Run the original benchmark script with temporary selections.
%   monte_carlo("mimo",2,["random","grid"],tempdir)
%   monte_carlo(["franke","mimo"],1) or monte_carlo() for script defaults.
    arguments
        datasets (1,:) string = strings(1,0)
        iterations (1,:) double = zeros(1,0)
        sampling (1,:) string = strings(1,0)
        directory (1,1) string = ""
    end
    if ~isempty(iterations)
        validateattributes(iterations,{'numeric'},{'scalar','finite','integer','positive'});
    end
    if any(~ismember(sampling,["random","grid"]))
        error('mc:BadSampling','Choose random, grid or both.');
    end
    mc_options = struct('datasets',datasets,'iterations',iterations, ...
        'sampling',sampling,'directory',directory); %#ok<NASGU>
    monte_carlo_simulation
end
