function M = fetch_mhd_energy(shot, window, dt, cacheDir, refresh)
%FETCH_MHD_ENERGY  Time derivative of the MHD stored energy, dW_MHD/dt [W], from LIUQE.
%   M = fetch_mhd_energy(shot, window, dt) runs LIUQE on the uniform grid window(1):dt:window(2)
%   (defaults [0.6 1.2] s and 2e-4 s) and returns a struct with the fields
%       t_dMHD   time vector [s]
%       dEMHD    dW_MHD/dt [W], same length
%       EMHD     W_MHD (stored energy) [J], same length
%   The derivative is taken between samples and interpolated back to the LIUQE times.
%   Slow (window/dt LIUQE time points), so it is only used for ELMy H-mode shots, where
%   build_database.py uses it as power_mhd and as one of the ELM-detection signals.
%   Returns [] (with a warning) if LIUQE fails.
%   M = fetch_mhd_energy(shot, window, dt, cacheDir) keeps the result in <cacheDir>/MHD_<shot>.mat (the folder of
%   the hdf5 files): if the file exists and covers `window` with the same step `dt`, it is read (cropped to
%   `window`) and LIUQE is not run; otherwise LIUQE runs and the file is written (replaced). refresh = true
%   ignores an existing file.

if nargin < 2 || isempty(window), window = [0.6 1.2]; end
if nargin < 3 || isempty(dt),     dt = 2e-4; end
if nargin < 4, cacheDir = ''; end
if nargin < 5 || isempty(refresh), refresh = false; end

cacheFile = '';
if ~isempty(cacheDir)
    cacheFile = fullfile(cacheDir, sprintf('MHD_%d.mat', shot));
    if isfile(cacheFile) && ~refresh
        M = read_cache(cacheFile, shot, window, dt);
        if ~isempty(M), return; end
    end
end

try
    [~, ~, LY] = liuqe(shot, window(1):dt:window(2), 'idml', 1);
    t  = LY.t(:)';
    W  = LY.Wk(:)';
    P  = diff(W) ./ diff(t);                            % derivative between samples
    tP = (t(1:end-1) + t(2:end)) / 2;                   % at the midpoints
    M  = struct('t_dMHD', t, 'dEMHD', interp1(tP, P, t, 'linear', 'extrap'), 'EMHD', W);   % [W]
catch err
    warning('fetch_mhd_energy:liuqe', '[%d] dEMHD not computed: %s', shot, err.message);
    M = [];
end

if ~isempty(M) && ~isempty(cacheFile)
    try
        if ~isfolder(cacheDir), mkdir(cacheDir); end
        save(cacheFile, '-struct', 'M', '-v7');         % -v7: readable by scipy.io.loadmat
        fprintf('[%d] dW_MHD/dt saved in %s\n', shot, cacheFile);
    catch err
        warning('fetch_mhd_energy:save', '[%d] could not save %s: %s', shot, cacheFile, err.message);
    end
end
end

function M = read_cache(file, shot, window, dt)
%READ_CACHE  The saved LIUQE result cropped to `window`, or [] if it is unusable (missing fields, other step, does
%   not cover the window).
M = [];
try
    C = load(file);
    if ~all(isfield(C, {'t_dMHD', 'dEMHD', 'EMHD'})), error('missing fields'); end
    t = C.t_dMHD(:)';
    if numel(t) < 3, error('too few samples'); end
    if abs(median(diff(t)) - dt) > 0.01 * dt
        error('time step %g s, not %g s', median(diff(t)), dt);
    end
    if t(1) > window(1) + dt/2 || t(end) < window(2) - dt/2
        error('covers %g-%g s, not %g-%g s', t(1), t(end), window(1), window(2));
    end
    k = t >= window(1) - dt/2 & t <= window(2) + dt/2;
    dE = C.dEMHD(:)';
    E  = C.EMHD(:)';
    M = struct('t_dMHD', t(k), 'dEMHD', dE(k), 'EMHD', E(k));
    fprintf('[%d] dW_MHD/dt read from %s (LIUQE not run)\n', shot, file);
catch err
    fprintf('[%d] %s not used (%s): running LIUQE\n', shot, file, err.message);
    M = [];
end
end
