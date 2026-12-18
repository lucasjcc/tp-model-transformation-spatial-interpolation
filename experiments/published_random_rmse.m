function values = published_random_rmse(table_dir,ratio,dataset)
% Rounded means and SDs used exclusively for comparison or plotting.
% Never treat table cells as individual Monte Carlo observations.
file = fullfile(table_dir,sprintf('results_random_%02d_calibrated.tex',round(10*ratio)));
lines = readlines(file);
rows = lines(contains(lines,'\rmsecell{'));
labels = ["Franke","Peaks","Sinc","Gaussian mixture","NOAA (January)", ...
    "NOAA (February)","NOAA (March)","NOAA (April)","NOAA (May)","NOAA (June)"];
assert(numel(rows)==10 && startsWith(strtrim(rows(dataset)),labels(dataset)+" &"));
numbers = regexp(char(rows(dataset)),'\d+\.\d{3}','match');
assert(numel(numbers)==14);
values = reshape(str2double(numbers),2,7);
end
