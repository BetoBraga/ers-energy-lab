"""Runs every experiment and writes the figures and tables used in the README."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from erslab import estimation as est
from erslab import ocp, track, vehicle
from erslab.battery import TEST, CellModel, build_cell_model, validation_table
from erslab.ecm import predict_voltage
from erslab.mpc import PlantMismatch, run_closed_loop
from erslab.plotting import NEUTRAL, SERIES, TEXT_2, style

TRACKS = ("Monza", "Spa", "Silverstone", "Sakhir")


def make_pack(cell: CellModel) -> vehicle.Pack:
    return vehicle.Pack(cell.params, cell.ocv)


# ----------------------------------------------------------------------------- battery
def battery_section(cell: CellModel, fig_dir: Path) -> dict:
    import matplotlib.pyplot as plt

    table = validation_table(cell)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    pulse = cell.profile("RW4_pulse")
    m = pulse.time_s < 3 * 3600
    t_h = pulse.time_s[m] / 3600
    axes[0].plot(t_h, pulse.voltage_v[m], color=NEUTRAL, lw=2.4, label="measured")
    axes[0].plot(t_h, predict_voltage(cell.params, cell.ocv, pulse)[m], color=SERIES[0], label="2RC model")
    axes[0].set(title="Identification: 1 A pulses, cell RW4", xlabel="time (h)", ylabel="voltage (V)")
    axes[0].legend(loc="lower left")
    rw = cell.profile("RW4_rw002")
    m = (rw.time_s > 600) & (rw.time_s < 1800)
    t_m = rw.time_s[m] / 60
    axes[1].plot(t_m, rw.voltage_v[m], color=NEUTRAL, lw=2.4, label="measured")
    axes[1].plot(
        t_m, predict_voltage(cell.isothermal, cell.ocv, rw)[m], color=SERIES[1], label="isothermal model"
    )
    axes[1].plot(t_m, predict_voltage(cell.params, cell.ocv, rw)[m], color=SERIES[0], label="Arrhenius model")
    axes[1].set(
        title="Validation: unseen random-walk cycle (open loop)", xlabel="time (min)", ylabel="voltage (V)"
    )
    axes[1].legend(loc="lower left")
    fig.savefig(fig_dir / "ecm_fit.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    z = np.linspace(0, 1, 200)
    ax.plot(100 * z, cell.ocv(z), color=SERIES[0])
    ax.set(title="Open-circuit voltage from a C/50 discharge", xlabel="state of charge (%)", ylabel="OCV (V)")
    fig.savefig(fig_dir / "ocv.png")
    plt.close(fig)
    p = cell.params
    return {
        "params": p.as_dict(),
        "activation_energy_kj_mol": p.activation_energy_kj_mol,
        "isothermal_params": cell.isothermal.as_dict(),
        "fit": cell.fit_stats,
        "validation": table.to_dict(orient="records"),
        "ocv_capacity_ah": cell.ocv.capacity_ah,
    }


# -------------------------------------------------------------------------- estimation
SCENARIO = {"z0_guess": 0.6, "bias_a": 0.05, "sigma_i": 0.02, "sigma_v": 0.005}


def estimation_section(cell: CellModel, fig_dir: Path) -> dict:
    import matplotlib.pyplot as plt

    rows = []
    traces = {}
    for name in TEST:
        prof = cell.profile(name)
        truth = prof.coulomb_soc()
        meas = est.corrupt(prof, SCENARIO["bias_a"], SCENARIO["sigma_i"], SCENARIO["sigma_v"], seed=1)
        aged = name == "RW4_rw400"
        # the BMS knows the capacity from its last full reference cycle; R0 it must track itself
        q_bms = prof.capacity_ah
        z0 = SCENARIO["z0_guess"]
        cands = {
            "coulomb counting": est.coulomb_counting(meas, q_bms, z0),
            "voltage look-up": est.voltage_lookup(cell.params, cell.ocv, meas),
        }
        ekf = est.run_ekf(cell.params, cell.ocv, meas, q_bms, z0)
        ukf = est.run_ukf(cell.params, cell.ocv, meas, q_bms, z0)
        ekf_r0 = est.run_ekf(cell.params, cell.ocv, meas, q_bms, z0, est.FilterConfig(estimate_r0=True))
        cands.update(
            {"EKF": ekf.soc.to_numpy(), "UKF": ukf.soc.to_numpy(), "EKF + R0": ekf_r0.soc.to_numpy()}
        )
        nis = {"EKF": ekf.nis.mean(), "UKF": ukf.nis.mean(), "EKF + R0": ekf_r0.nis.mean()}
        for k, zhat in cands.items():
            row = {"profile": name, "aged": aged, "estimator": k, **est.metrics(truth, zhat, prof.time_s)}
            row["nis_mean"] = float(nis.get(k, np.nan))
            rows.append(row)
        if name == "RW4_rw002":
            traces = {"t": prof.time_s, "truth": truth, **cands, "sd": ekf.soc_sd.to_numpy()}
        if aged:
            r0_track = ekf_r0[["time_s", "r0"]]
    table = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    t = traces["t"] / 60
    axes[0].plot(t, 100 * traces["truth"], color=NEUTRAL, lw=2.6, label="truth (lab coulomb count)")
    for k, c in (("coulomb counting", SERIES[1]), ("voltage look-up", SERIES[3]), ("EKF", SERIES[0])):
        axes[0].plot(
            t,
            100 * traces[k],
            color=c,
            lw=1.2 if k == "voltage look-up" else 1.6,
            label=k,
            alpha=0.8 if k == "voltage look-up" else 1,
        )
    axes[0].set(
        title="SoC from a wrong start (60% vs 100%), biased sensor", xlabel="time (min)", ylabel="SoC (%)"
    )
    axes[0].legend(loc="lower left", fontsize=8.5)
    err = 100 * (traces["EKF"] - traces["truth"])
    band = 200 * traces["sd"]
    axes[1].fill_between(t, -band, band, color=SERIES[0], alpha=0.15, lw=0, label="EKF ±2σ")
    axes[1].plot(t, err, color=SERIES[0], label="EKF error")
    axes[1].plot(t, 100 * (traces["UKF"] - traces["truth"]), color=SERIES[2], lw=1.2, label="UKF error")
    axes[1].axhline(0, color=TEXT_2, lw=0.8)
    axes[1].set(
        ylim=(-6, 6),
        title="Estimation error and the filter's own uncertainty",
        xlabel="time (min)",
        ylabel="SoC error (pp)",
    )
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.savefig(fig_dir / "soc_estimation.png")
    plt.close(fig)

    summary = (
        table[~table.aged]
        .groupby("estimator")[["rmse_after_10min_pct", "max_after_10min_pct", "nis_mean"]]
        .mean()
        .sort_values("rmse_after_10min_pct")
    )
    aged = table[table.aged].set_index("estimator")[
        ["rmse_after_10min_pct", "max_after_10min_pct", "nis_mean"]
    ]
    return {
        "scenario": SCENARIO,
        "per_profile": table.to_dict(orient="records"),
        "fresh_mean": summary.reset_index().to_dict(orient="records"),
        "aged": aged.reset_index().to_dict(orient="records"),
        "aged_r0_final": float(r0_track["r0"].iloc[-1]),
        "r0_identified": cell.params.r0,
    }


# --------------------------------------------------------------------------------- laps
def laps_section(cell: CellModel, fig_dir: Path) -> tuple[dict, dict[str, ocp.LapSolution]]:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    car, pack = vehicle.Car(), make_pack(cell)
    rows, sols = [], {}
    for name in TRACKS:
        trk = track.load_tum(name)
        for key, reg in vehicle.REGULATIONS.items():
            s = ocp.solve_lap(trk, car, reg, pack)
            base = ocp.solve_no_ers(trk, car, reg, pack)
            sols[f"{name}/{key}"] = s
            f = s.frame()
            h = s.f_harvest * reg.eta_motor * trk.ds / 1e6
            harvest_braking = float(np.sum(h[s.f_brake > 10.0]))
            harvest_engine = float(np.sum(h[(f.p_ice_kw > 0.5 * reg.p_ice_w / 1e3).to_numpy()]))
            rows.append(
                {
                    "track": name,
                    "rules": reg.name,
                    "length_m": trk.length,
                    "lap_time_s": s.lap_time_s,
                    "lap_time_no_ers_s": base.lap_time_s,
                    "ers_gain_s": base.lap_time_s - s.lap_time_s,
                    "harvest_mj": s.harvested_mj,
                    "deploy_mj": s.deployed_mj,
                    "battery_loss_mj": s.loss_mj,
                    "harvest_while_braking_mj": harvest_braking,
                    "harvest_engine_over_half_power_mj": harvest_engine,
                    "energy_value_s_per_mj": s.energy_value_s_per_mj,
                    "vmax_kph": 3.6 * s.v.max(),
                    "solve_s": s.stats.get("solve_time_s", np.nan),
                    "iterations": s.stats["iterations"],
                }
            )
    table = pd.DataFrame(rows)

    a, b = sols["Monza/2025"].frame(), sols["Monza/2026"].frame()
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True)
    km = a.s_m / 1000
    axes[0].plot(km, a.v_kph, color=SERIES[0], label="2014-25 rules")
    axes[0].plot(km, b.v_kph, color=SERIES[1], label="2026 rules")
    axes[0].set(
        ylabel="speed (km/h)", title="Monza, minimum-time lap: what the optimiser does with each rule set"
    )
    axes[0].legend(loc="lower right", ncol=2)
    axes[1].plot(km, a.p_mguk_kw, color=SERIES[0])
    axes[1].plot(km, b.p_mguk_kw, color=SERIES[1])
    axes[1].axhline(0, color=TEXT_2, lw=0.8)
    axes[1].set(ylabel="MGU-K power (kW)\n+ deploy / − harvest")
    axes[2].plot(km, a.energy_mj, color=SERIES[0])
    axes[2].plot(km, b.energy_mj, color=SERIES[1])
    axes[2].set(ylabel="stored energy (MJ)", xlabel="distance (km)")
    fig.savefig(fig_dir / "lap_monza.png")
    plt.close(fig)

    trk = sols["Monza/2026"].track
    p = b.p_mguk_kw.to_numpy()
    pts = np.column_stack([trk.x, trk.y])
    segs = np.stack([pts, np.roll(pts, -1, axis=0)], axis=1)
    cmap = LinearSegmentedColormap.from_list("ers", [SERIES[0], "#d9d9d9", SERIES[1]])
    lc = LineCollection(
        list(segs), cmap=cmap, norm=TwoSlopeNorm(0, -350, 350), linewidths=4, capstyle="round"
    )
    lc.set_array(p)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Monza, 2026 rules: where the MGU-K deploys and harvests")
    cb = fig.colorbar(lc, ax=ax, shrink=0.7, label="MGU-K power (kW): harvest ← → deploy")
    cb.outline.set_visible(False)
    fig.savefig(fig_dir / "track_map_monza_2026.png")
    plt.close(fig)
    return {"laps": table.to_dict(orient="records")}, sols


# ---------------------------------------------------------------------------------- MPC
def mpc_section(cell: CellModel, ref: ocp.LapSolution, fig_dir: Path, laps: int = 4) -> dict:
    import matplotlib.pyplot as plt

    car, pack = vehicle.Car(), make_pack(cell)
    reg = ref.reg
    mm = PlantMismatch()
    runs = {
        c: run_closed_loop(ref, car, reg, pack, laps=laps, controller=c, mismatch=mm, soc_error0=0.03)
        for c in ("open_loop", "mpc")
    }
    # oracle: the offline optimum re-solved with the true plant parameters
    true_car = replace(car, cda_m2=car.cda_m2 * mm.cda_factor, mass_kg=car.mass_kg + mm.mass_kg)
    true_reg = replace(reg, eta_motor=mm.eta_motor)
    oracle = ocp.solve_lap(ref.track, true_car, true_reg, pack.with_resistance(mm.r_factor))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw={"width_ratios": [2.2, 1]})
    for c, col, lab in (("open_loop", SERIES[1], "fixed offline plan"), ("mpc", SERIES[0], "MPC + EKF")):
        log = runs[c].log
        x = (log.step * ref.track.ds) / 1000
        axes[0].plot(x, log.energy_true_mj, color=col, label=lab)
    axes[0].axhline(0.5, color=TEXT_2, lw=0.8, ls="--")
    axes[0].text(0.1, 0.56, "bottom of usable window", color=TEXT_2, fontsize=8.5)
    for k in range(1, laps):
        axes[0].axvline(k * ref.track.length / 1000, color="#cccccc", lw=0.8)
    axes[0].set(
        title=f"{laps} laps of Monza on a car that differs from the model",
        xlabel="distance (km)",
        ylabel="stored energy (MJ)",
    )
    axes[0].set_ylim(0.3, 5.2)
    axes[0].legend(loc="upper left", ncol=2)
    width = 0.38
    lt = {c: runs[c].laps.lap_time_s.to_numpy() for c in runs}
    xs = np.arange(1, laps + 1)
    axes[1].bar(xs - width / 2, lt["open_loop"], width, color=SERIES[1], label="fixed plan")
    axes[1].bar(xs + width / 2, lt["mpc"], width, color=SERIES[0], label="MPC")
    axes[1].axhline(oracle.lap_time_s, color=TEXT_2, lw=1, ls="--", label="oracle optimum")
    lo = min(oracle.lap_time_s, lt["mpc"].min()) - 0.6
    axes[1].set(
        ylim=(lo, max(lt["open_loop"].max(), lt["mpc"].max()) + 0.4),
        xlabel="lap",
        ylabel="lap time (s)",
        title="Lap times",
    )
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
    fig.savefig(fig_dir / "mpc_closed_loop.png")
    plt.close(fig)
    out = {
        "mismatch": mm.__dict__,
        "reference_lap_s": ref.lap_time_s,
        "oracle_lap_s": oracle.lap_time_s,
        "laps": {c: runs[c].laps.to_dict(orient="records") for c in runs},
        "meta": {c: runs[c].meta for c in runs},
        "grip_violations": {c: int(runs[c].log.grip_violation.sum()) for c in runs},
        "deploy_cut_steps_open_loop": int((runs["open_loop"].log.energy_hat_mj <= 0.5).sum()),
    }
    return out


def run(out_dir: str | Path = "reports", fig_dir: str | Path = "docs/figures", laps: int = 4) -> dict:
    style()
    out, figs = Path(out_dir), Path(fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    cell = build_cell_model()
    res: dict = {"battery": battery_section(cell, figs)}
    res["estimation"] = estimation_section(cell, figs)
    lap_res, sols = laps_section(cell, figs)
    res.update(lap_res)
    res["mpc"] = mpc_section(cell, sols["Monza/2026"], figs, laps=laps)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    return res
