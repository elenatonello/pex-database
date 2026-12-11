"""Write only the H-mode time traces of the n_e,av / heating figure to <out_dir>/shot_<N>.h5.

Usage (normally called by matlab/build_hmode_traces.m):
    python3 build_hmode_traces.py source.mat out_dir [--t0=0.6] [--t1=1.6]

source.mat holds EdgeData (TS, LIUQE), heating and shot. The processing is that of build_database.py in
ELM mode (heating on the 0.1 ms grid, TS held on the 5 ms grid), so shotdb reads the file as usual:

    thomson_scattering/{time, n_e_average_inside_lcfs, time_sample, measured}
    heating/{time, power_ohmic, power_ecrh, power_nbi1, power_nbi2, power_dnbi, ...}
    equilibrium/{time, global_quantities/ip, vacuum_toroidal_field/b0}
"""
import os
import sys

import h5py
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_database as bd                                  # noqa: E402

TS_KEEP = ("time", "n_e_average_inside_lcfs", "time_sample", "measured")


def convert(src, out_dir, t0=0.6, t1=1.6):
    m = sio.loadmat(src, squeeze_me=True, struct_as_record=False)
    m = type("M", (), {k: v for k, v in m.items() if not k.startswith("__")})()
    shot = int(m.shot)
    dst = os.path.join(out_dir, f"shot_{shot}.h5")
    if os.path.exists(dst):
        with h5py.File(dst, "r") as f:
            if "traces_only" not in f.attrs:
                raise SystemExit(f"{dst} is a full database file: choose another output folder")

    bd.REGIME_OVERRIDE = "H"                                 # keeps NBI time-resolved
    bd.configure("elm", t0, t1)

    bd.set_grid("slow")
    bd.set_hold(True)
    ts = {k: v for k, v in bd.d_ts(m).items() if k in TS_KEEP}

    bd.set_hold(False)
    q = bd.need_available(bd.get(m.EdgeData, "LIUQE"), "LIUQE")
    eq = {"time": bd.T_FRAMES,
          "global_quantities": {"ip": bd.resample(q.i_p, q.t, 0), "ip_units": "A"},
          "vacuum_toroidal_field": {"b0": bd.resample(q.b_zero, q.t, 0), "b0_units": "T"}}

    bd.set_grid("fast")
    heating = bd.d_heating(m)

    os.makedirs(out_dir, exist_ok=True)
    with h5py.File(dst, "w") as f:
        f.attrs.update(shot=shot, regime="H", time_mode="elm", traces_only=1, t_start=t0, t_end_window=t1,
                       window=bd.WINDOW, dt_frame=bd.DT)
        t_end = getattr(m.EdgeData, "tend", None)
        if t_end is not None:
            f.attrs["t_end"] = float(t_end)
        f.create_dataset("t", data=bd.T_FRAMES)
        f.create_dataset("t_slow", data=bd.GRIDS["slow"][0])
        bd.write_h5(f, {"thomson_scattering": ts, "heating": heating, "equilibrium": eq})
    print(f"wrote {dst}")
    return dst


if __name__ == "__main__":
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(pos) != 2:
        raise SystemExit(__doc__)
    convert(pos[0], pos[1], **{k: float(v) for k, v in opts.items()})
