function build_hmode_traces(shots, outDir, window, yagAveraging)
%BUILD_HMODE_TRACES  Small HDF5 files with only the time traces of the n_e,av / heating figure.
%   build_hmode_traces(90834, '/path/to/hmode_traces')
%   build_hmode_traces(77040, outDir, [0.6 1.6], true)
%
%   Writes <outDir>/shot_<N>.h5 with n_e,av (TS), ohmic / ECRH / NBI1 / NBI2 / DNBI power (gdat 'powers'), Ip and B0 on the
%   ELM-mode time grids (see pexdb/build_hmode_traces.py). outDir must NOT be the database folder:
%   the files have the same names as the database ones.
%   window        time window [s]                       (default [0.6 1.6])
%   yagAveraging  'TS_YAG_averaging' of get_edge_data   (default false: true is only for old
%                 3-laser TS data, and fails in get_edge_data for shots such as 90834)

if nargin < 3 || isempty(window), window = [0.6 1.6]; end
if nargin < 4 || isempty(yagAveraging), yagAveraging = false; end

script = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'pexdb', 'build_hmode_traces.py');
if ~isfolder(outDir), mkdir(outDir); end

for shot = shots(:)'
    fprintf('[%d] fetching TS, equilibrium, heating...\n', shot);
    E = get_edge_data(shot, [], 'l', {'TS'}, 'TS_YAG_averaging', yagAveraging);
    H = gdat(shot, 'powers');
    assert(isfield(E, 'LIUQE'), 'get_edge_data returned no LIUQE field (needed for Ip and B0)');
    S = struct('EdgeData', E, 'heating', H, 'shot', shot);

    tmp = [tempname() '.mat'];
    cleanup = onCleanup(@() delete(tmp));
    save(tmp, '-struct', 'S', '-v7');
    % MATLAB's bundled libstdc++ breaks system python -> blank LD_LIBRARY_PATH
    [status, out] = system(sprintf('LD_LIBRARY_PATH= python3 "%s" "%s" "%s" --t0=%g --t1=%g', ...
                                   script, tmp, outDir, window(1), window(2)));
    fprintf('%s', out);
    clear cleanup
    if status ~= 0, error('build_hmode_traces.py exited with status %d', status); end
end
end
