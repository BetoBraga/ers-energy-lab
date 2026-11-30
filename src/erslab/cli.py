"""Command-line interface: ``erslab battery | estimate | lap | mpc | report``."""

from __future__ import annotations

import json

import typer

app = typer.Typer(add_completion=False, help="Battery estimation and ERS energy management for F1.")


@app.command()
def battery() -> None:
    """Identify the 2RC cell model on NASA data and print validation errors."""
    from erslab.battery import build_cell_model, validation_table

    m = build_cell_model()
    typer.echo(json.dumps(m.params.as_dict(), indent=2))
    typer.echo(validation_table(m).round(2).to_string(index=False))


@app.command()
def estimate(profile: str = "RW4_rw002", z0: float = 0.6, bias: float = 0.05, ukf: bool = False) -> None:
    """Run the SoC filter on a shipped random-walk cycle from a wrong initial SoC."""
    from erslab import estimation as est
    from erslab.battery import build_cell_model

    m = build_cell_model()
    prof = m.profile(profile)
    meas = est.corrupt(prof, bias, 0.02, 0.005, seed=1)
    run = est.run_ukf if ukf else est.run_ekf
    out = run(m.params, m.ocv, meas, prof.capacity_ah, z0)
    typer.echo(json.dumps(est.metrics(prof.coulomb_soc(), out.soc.to_numpy(), prof.time_s), indent=2))


@app.command()
def lap(track_name: str = typer.Argument("Monza"), rules: str = "2026", out: str | None = None) -> None:
    """Minimum-time lap with optimal MGU-K deploy/harvest on a TUM race line."""
    from erslab import ocp, track, vehicle
    from erslab.battery import build_cell_model

    m = build_cell_model()
    sol = ocp.solve_lap(
        track.load_tum(track_name), vehicle.Car(), vehicle.REGULATIONS[rules], vehicle.Pack(m.params, m.ocv)
    )
    typer.echo(
        json.dumps(
            {
                "lap_time_s": sol.lap_time_s,
                "harvest_mj": sol.harvested_mj,
                "deploy_mj": sol.deployed_mj,
                "energy_value_s_per_mj": sol.energy_value_s_per_mj,
            },
            indent=2,
        )
    )
    if out:
        sol.frame().to_csv(out, index=False)


@app.command()
def mpc(
    track_name: str = typer.Argument("Monza"), rules: str = "2026", laps: int = 3, horizon: int = 120
) -> None:
    """Closed-loop MPC + EKF over several laps on a car that differs from the model."""
    from erslab import mpc as m_
    from erslab import ocp, track, vehicle
    from erslab.battery import build_cell_model

    m = build_cell_model()
    car, reg, pack = vehicle.Car(), vehicle.REGULATIONS[rules], vehicle.Pack(m.params, m.ocv)
    ref = ocp.solve_lap(track.load_tum(track_name), car, reg, pack)
    res = m_.run_closed_loop(ref, car, reg, pack, laps=laps, horizon=horizon)
    typer.echo(res.laps.round(3).to_string(index=False))
    typer.echo(json.dumps(res.meta, indent=2))


@app.command()
def report(out_dir: str = "reports", fig_dir: str = "docs/figures", laps: int = 4) -> None:
    """Run every experiment and regenerate the README figures and results.json."""
    from erslab.report import run

    run(out_dir, fig_dir, laps)
    typer.echo(f"wrote {out_dir}/results.json and figures in {fig_dir}")


if __name__ == "__main__":
    app()
