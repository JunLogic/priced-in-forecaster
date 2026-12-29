from implied.cli import main


def test_bounds_command(capsys):
    main(["bounds", "--atom", "W=0.38:0.40", "--atom", "P=0.34:0.36", "--constraint", "P -> W", "--target", "W & ~P"])
    out = capsys.readouterr().out
    assert "[0.0200, 0.0600]" in out and "(+1)·P(W) (-1)·P(P)" in out


def test_ask_with_plan_offline(capsys):
    from pathlib import Path
    plan = Path(__file__).resolve().parents[1] / "examples" / "plans" / "wilson.json"
    main(["ask", "--demo", "--plan", str(plan)])
    out = capsys.readouterr().out
    assert "MODE: bounded" in out


def test_search_offline(capsys):
    main(["search", "Jess Wilson premier", "--demo", "--k", "3"])
    assert "demo:vic-wilson" in capsys.readouterr().out
