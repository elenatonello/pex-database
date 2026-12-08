function EQ = fetch_equilibrium(shot)
%FETCH_EQUILIBRIUM  All the equilibrium data that tcv_get_ids_equilibrium reads, without the IDS.
%   EQ = fetch_equilibrium(shot) returns a struct with the groups vacuum_toroidal_field,
%   global_quantities, boundary, constraints, profiles_1d and profiles_2d on the LIUQE time EQ.time,
%   over the whole shot. Time is always the LAST dimension: (t), (rho, t), (channel, t), (R, Z, t).
%
%   COCOS 17 (TCV LIUQE and IMAS DD4: no transform needed). As in tcv_get_ids_equilibrium, psi is
%   absolute: the separatrix is at psi = global_quantities.psi_boundary (not 0).
%   The factor 0.996 on f, f df/dpsi and phi is the same as in tcv_get_ids_equilibrium.
%
%   A quantity that cannot be read is left out and listed in EQ.errors; the others are still returned.

errors = {};

b0Liu = gd('b0', 'source', 'liuqe');             % only used for the LIUQE time array
if isempty(b0Liu), error('fetch_equilibrium:noLiuqe', '[%d] no LIUQE time base', shot); end
t  = b0Liu.t(:)';
nt = numel(t);

%% Vacuum toroidal field (original magnetics data, interpolated on the LIUQE times)
vac = struct;
b0 = gd('b0');
if ~isempty(b0)
    ok = isfinite(b0.data);
    vac.b0 = reshape(interpos(21, b0.t(ok), b0.data(ok), t), 1, []);
    vac.r0 = b0.r0;
end

%% Global quantities                     output name     gdat request
G = struct;
G = add(G, {'area',          'area_edge'
            'beta_normal',   'betan'
            'beta_pol',      'betap'
            'beta_tor',      'beta'
            'energy_mhd',    'w_mhd'
            'ip',            'ip'
            'li_3',          'li'
            'r_axis',        'r_axis'
            'z_axis',        'z_axis'
            'psi_axis',      'psi_axis'
            'psi_boundary',  'psi_edge'
            'q_95',          'q95'
            'q_axis',        'q0'
            'volume',        'volume'});

%% Boundary
B = struct;
B = add(B, {'elongation',          'kappa'
            'minor_radius',        'a_minor'
            'triangularity',       'delta'
            'triangularity_lower', 'delta_bottom'
            'triangularity_upper', 'delta_top'
            'r_geometric_axis',    'rgeom'
            'z_geometric_axis',    'zgeom'
            'r_lcfs',              'r_contour_edge'
            'z_lcfs',              'z_contour_edge'
            'n_x_point',           'tcv_eq(''''n_xpts'''',''''liuqe.m'''')'
            'r_x_point',           'tcv_eq(''''r_xpts'''',''''liuqe.m'''')'
            'z_x_point',           'tcv_eq(''''z_xpts'''',''''liuqe.m'''')'});
% NaN in the unused X-point slots
if all(isfield(B, {'n_x_point', 'r_x_point', 'z_x_point'}))
    unused = (1:size(B.r_x_point, 1))' > fix(B.n_x_point(:)');
    B.r_x_point(unused) = NaN;
    B.z_x_point(unused) = NaN;
end

%% 1D profiles
P = struct;
P = add(P, {'dpressure_dpsi',   'pprime'
            'f_df_dpsi',        'ttprime'
            'f',                'rbphi_rho'
            'phi',              'phi_tor'
            'pressure',         'pressure'
            'q',                'q_rho'
            'rho_tor',          'rhotor'
            'rho_volume_norm',  'rhovol'
            'volume',           'volume_rho'});
if isfield(P, 'f'),         P.f         = 0.996   * P.f;         end
if isfield(P, 'phi'),       P.phi       = 0.996   * P.phi;       end
if isfield(P, 'f_df_dpsi'), P.f_df_dpsi = 0.996^2 * P.f_df_dpsi; end

vol = gd('volume_rho');
if ~isempty(vol)
    P.rho_pol = vol.x(:);                         % radial grid of all the profiles
    if isfield(P, 'rho_tor'), P.rho_tor_norm = P.rho_tor ./ P.rho_tor(end, :); end
    if isfield(G, 'psi_axis'), P.psi = (1 - P.rho_pol.^2) * G.psi_axis; end
end

% Minimum of q
try
    [G.q_min, i] = min(P.q, [], 1);
    G.q_min_rho_tor_norm = reshape(P.rho_tor_norm(sub2ind(size(P.rho_tor_norm), i, 1:nt)), 1, []);
catch err
    note('q_min', err);
end
% Toroidal field on the magnetic axis
try
    G.b_field_axis = P.f(1, :) ./ G.r_axis;
catch err
    note('b_field_axis', err);
end

% Flux surface averages (psitbx), then j_tor and j_parallel
try
    fsd  = psitbxtcv2(shot, vol.t, 'FS', 'LIUQE.M', false);
    grho = metric(fsd, -1);
    mfs  = metric(grho.grid, [2, 3]);
    den  = sum(mfs ./ grho, [2, 3]);
    fsav = @(x) sum(x .* mfs ./ grho, [2, 3]) ./ den;
    R    = metric(fsd, 3);
    tmp  = fsav(1 ./ R.^2);          P.gm1 = reshape(tmp.x, [], nt);     % <1/R^2>
    tmp  = fsav(1 ./ R);             P.gm9 = reshape(tmp.x, [], nt);     % <1/R>
    tmp  = fsav(grho.^2 ./ R.^2);
    % <|grad psi|^2 / R^2>, with grad psi = 2 rho_pol (psi_boundary - psi_axis) grad rho_pol
    gradpsi2 = reshape(tmp.x, [], nt) .* 4 .* P.rho_pol.^2 .* G.psi_axis.^2;
    mu0 = 4e-7 * pi;
    % Eq. (30) of the COCOS paper, sigma_Bp = -1 and e_Bp = 1 (COCOS 17)
    P.j_tor = 2*pi .* P.dpressure_dpsi ./ P.gm9 + 2*pi .* P.gm1 ./ P.gm9 .* P.f_df_dpsi ./ mu0;
    jpar = 2*pi .* P.dpressure_dpsi .* P.f ...
         + P.f_df_dpsi ./ mu0 .* (2*pi .* P.f .* P.gm1 + gradpsi2 ./ (2*pi) ./ P.f);
    P.j_parallel = jpar ./ vac.b0;
catch err
    note('flux surface averages / j_tor / j_parallel', err);
end

%% 2D maps on the (R, Z) grid
M = struct;
psi = gd('psi');
if ~isempty(psi)
    M.r   = psi.dim{1}(:);
    M.z   = psi.dim{2}(:);
    M.psi = psi.data;
end
bf = gd('bfields');                               % only exists for LIUQE.M, trial 1
try
    M.b_field_r   = bf.Br.data;
    M.b_field_z   = bf.Bz.data;
    M.b_field_tor = bf.Btor.data;
catch err
    note('bfields', err);
end

%% Constraints of the reconstruction: measured, reconstructed and weight
C = struct;
try
    mdsconnect('tcvdata.epfl.ch');
    cleanup = onCleanup(@() mdsclose());
    mdsopen('tcv_shot', shot);

    magTime = mdsvalue('\magnetics::bpol_003:dim0');
    it  = iround_os(magTime, t);                  % magnetics sample nearest to each LIUQE time
    req = mdscvt(magTime(it), 'f');
    C.time_measurement = reshape(magTime(it), 1, []);

    % LIUQE order is E F G OH; the output order is that of IDS pf_active/coil
    order = [18, 19*ones(1,6), 1:16, 17*ones(1,6)];
    coils = [{'OH_001'}, repmat({'OH_002'}, 1, 6), ...
             arrayfun(@(k) sprintf('E_%03d', k), 1:8, 'UniformOutput', false), ...
             arrayfun(@(k) sprintf('F_%03d', k), 1:8, 'UniformOutput', false), ...
             repmat({'G_001'}, 1, 6)];

    % measured, transposed to (channel, t)
    C.bpol_probe_measured       = mdsvalue('\magnetics::bpol_003[$1,*]', req).';
    C.flux_loop_measured        = mdsvalue('tcv_idealloop("flux")[$1,*]', req).';
    C.ip_measured               = reshape(mdsvalue('\magnetics::iplasma:trapeze[$1]', req), 1, []);
    C.diamagnetic_flux_measured = reshape(mdsvalue('\results::dmlcor[$1]', req), 1, []);
    ipol = mdsvalue('\magnetics::ipol[$1,$2]', req, coils).';
    ipol(27:29, :) = -ipol(27:29, :);             % bottom G coils
    ipol(30:32, :) = 0;                           % TOR_001, not used in LIUQE
    C.pf_current_measured = ipol;

    % reconstructed
    C.bpol_probe_reconstructed       = mdsvalue('tcv_eq("b_probe","liuqe.m")');
    C.flux_loop_reconstructed        = mdsvalue('tcv_eq("psi_loop","liuqe.m")');
    C.ip_reconstructed               = reshape(mdsvalue('tcv_eq("i_pl","liuqe.m")'), 1, []);
    C.diamagnetic_flux_reconstructed = reshape(mdsvalue('tcv_eq("tor_flux_dml","liuqe.m")'), 1, []);
    ipol = mdsvalue('tcv_eq("i_pol","liuqe.m")');
    ipol = ipol(order, :);
    ipol(27:29, :) = -ipol(27:29, :);
    ipol(30:32, :) = 0;
    C.pf_current_reconstructed = ipol;

    % weights = 1/error^2 (old parameters tree)
    bErr  = mdsvalue('\results::parameters:berr') ./ mdsvalue('\results::parameters:vvv[0:37]');
    fErr  = mdsvalue('\results::parameters:ferr') ./ mdsvalue('\results::parameters:www[0:37]') * 2*pi;
    ipErr = mdsvalue('\results::parameters:plcerr') * 1e3;
    dErr  = 0.13e-3 ./ mdsvalue('\results::parameters:idml');
    cErr  = mdsvalue('\results::parameters:cerr') ./ mdsvalue('\results::parameters:uuu[0:18]') * 1e3;
    cErr  = cErr(order);
    cErr(30:32) = NaN;                            % TOR: exact, no weight
    C.bpol_probe_weight       = 1 ./ bErr(:).^2;
    C.flux_loop_weight        = 1 ./ fErr(:).^2;
    C.ip_weight               = 1 ./ ipErr.^2;
    C.diamagnetic_flux_weight = 1 ./ dErr.^2;
    C.pf_current_weight       = 1 ./ cErr(:).^2;
    C.pf_current_name = char([coils, repmat({'TOR_001'}, 1, 3)]);
catch err
    note('constraints', err);
end

%% Absolute psi (LIUQE gives it relative to the boundary), as in tcv_get_ids_equilibrium
if isfield(G, 'psi_boundary')
    if isfield(G, 'psi_axis'), G.psi_axis = G.psi_axis + G.psi_boundary; end
    if isfield(P, 'psi'),      P.psi      = P.psi + G.psi_boundary;      end
    if isfield(M, 'psi'),      M.psi      = M.psi + reshape(G.psi_boundary, 1, 1, []); end
else
    % without the offset these cannot be stored consistently
    if isfield(G, 'psi_axis'), G = rmfield(G, 'psi_axis'); end
    if isfield(P, 'psi'),      P = rmfield(P, 'psi');      end
    if isfield(M, 'psi'),      M = rmfield(M, 'psi');      end
end

EQ = struct('time', t, 'cocos', 17, 'vacuum_toroidal_field', vac, 'global_quantities', G, ...
            'boundary', B, 'constraints', C, 'profiles_1d', P, 'profiles_2d', M);
EQ.errors = errors;


%% Nested functions
    function d = gd(request, varargin)
        % gdat call; [] (and an entry in errors) if it fails or returns nothing
        d = [];
        try
            d = gdat(shot, request, 'doplot', 0, varargin{:});
            if isfield(d, 'data') && isempty(d.data) && ~strcmp(request, 'bfields')
                error('fetch_equilibrium:empty', 'no data');
            end
        catch e
            d = [];
            note(request, e);
        end
    end

    function s = add(s, list)
        % s.(list{k,1}) = data of the gdat request list{k,2}
        for k = 1:size(list, 1)
            d = gd(list{k, 2});
            if isempty(d), continue; end
            x = d.data;
            if isvector(x), x = reshape(x, 1, []); end
            s.(list{k, 1}) = x;
        end
    end

    function note(what, e)
        errors{end+1} = sprintf('%s: %s', what, e.message);
        warning('fetch_equilibrium:missing', '[%d] %s: %s', shot, what, e.message);
    end
end
