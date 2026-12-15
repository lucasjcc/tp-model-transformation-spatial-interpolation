function [absolute_error, MAE, RMSE, RE, confidence, MaxAE, StdErr, per_output] = calculate_erros(real_data, estimated_data)
% CALCULATE_ERROS Compute prediction errors and a local confidence map.
%   real_data and estimated_data must have the same size. absolute_error
%   contains elementwise absolute errors; MAE, RMSE, RE, MaxAE and StdErr
%   are aggregate metrics. confidence is the local standard deviation of
%   absolute_error, computed when at least five outputs are requested.

    if ~isequal(size(real_data), size(estimated_data))
        error('Real and estimated data matrices must have the same size.');
    end

    signed_error = double(real_data) - double(estimated_data);

    absolute_error = abs(real_data - estimated_data);

    MAE = mean(absolute_error(:));
    RMSE = sqrt(mean(signed_error(:).^2));
    RE = norm(signed_error, 'fro') / norm(double(real_data), 'fro');
    MaxAE = max(absolute_error(:));
    StdErr = std(signed_error(:));

    if nargout >= 5
        confidence = zeros(size(absolute_error));
        for j = 1:size(absolute_error,2)
            confidence(:,j) = stdfilt(absolute_error(:,j));
        end
    end
    if nargout >= 8
        % Rows are output channels. Columns match the benchmark table.
        per_output = [(vecnorm(signed_error,2,1)./vecnorm(double(real_data),2,1))', ...
            mean(absolute_error,1)', sqrt(mean(signed_error.^2,1))', ...
            std(signed_error,0,1)', max(absolute_error,[],1)'];
    end
end
