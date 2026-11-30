from typer.testing import CliRunner

from erslab.cli import app


def test_cli_battery_and_estimate():
    runner = CliRunner()
    r = runner.invoke(app, ["battery"])
    assert r.exit_code == 0, r.output
    assert "rmse_mv_thermal" in r.output
    r = runner.invoke(app, ["estimate", "--profile", "RW4_rw003"])
    assert r.exit_code == 0, r.output
    assert "rmse_after_10min_pct" in r.output
