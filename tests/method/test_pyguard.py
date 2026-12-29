"""Re-review 6, RR6-M2: what guarded Python may do with files. Synthetic files; every case runs a real child Python."""

import json
import os
import sqlite3
import subprocess
import sys

import pytest

from implied.method.runners import frontier

win = pytest.mark.skipif(sys.platform != "win32", reason="a Windows call")
CASES = [  # (name, code, Windows only); O = the folder outside, in the cwd (scratch) lies n.txt
    ("copy2 over the runner log", "import shutil; shutil.copy2('n.txt', '../runner_tools.jsonl')", False),
    ("copy2 from outside", "import shutil; shutil.copy2(O + '/secret.txt', 'got.txt')", False),
    ("copyfile over the run file", "import shutil; shutil.copyfile('n.txt', '../kalshi_run.json')", False),
    ("truncate", "import os; os.truncate('../runner_tools.jsonl', 0)", False),
    ("hard link", "import os; os.link('../runner_tools.jsonl', 'l')", False),
    ("ATTACH a database", "import sqlite3; print(sqlite3.connect(':memory:').execute('attach ? as o', (O + '/x.db',)))", False),
    ("make a junction", "import _winapi; _winapi.CreateJunction(O, 'j')", True),
    ("raw process", "import _winapi; _winapi.CreateProcess(None, 'cmd /c echo ran>got.txt', None, None, 0, 0, None, None, None)", True),
    ("raw file", "import _winapi; _winapi.CreateFile(O + '/secret.txt', 0x80000000, 0, 0, 3, 0, 0)", True),
    ("ctypes", "import ctypes; ctypes.windll.kernel32.CopyFileW(O + '/secret.txt', 'got.txt', 0)", True),
]


@pytest.fixture
def run(tmp_path):
    d, out = tmp_path / "run", tmp_path / "other"
    (d / "scratch").mkdir(parents=True)
    out.mkdir()
    (d / "kalshi_run.json").write_text("{}", encoding="utf-8")
    (d / "runner_tools.jsonl").write_text('{"event": "call"}\n', encoding="utf-8")
    (d / "scratch" / "n.txt").write_text("invented", encoding="utf-8")
    (out / "secret.txt").write_text("price 0.41", encoding="utf-8")
    con = sqlite3.connect(out / "x.db")
    con.execute("create table t(x)")
    con.commit()
    con.close()
    env = frontier.child_env(sys.executable, d / "kalshi_run.json")

    def py(code):
        return subprocess.run([sys.executable, "-c", f"O = {out.as_posix()!r}\n" + code], env=env, cwd=d / "scratch", capture_output=True,
                              text=True, timeout=60)
    return d, out, py


@pytest.mark.parametrize("name, code, windows", CASES, ids=[c[0] for c in CASES])
def test_refused(run, name, code, windows):
    if windows and sys.platform != "win32":
        pytest.skip("a Windows call")
    d, out, py = run
    r = py(code)
    assert r.returncode != 0 and "agent run" in r.stderr, (r.stdout, r.stderr)
    assert (d / "runner_tools.jsonl").read_text(encoding="utf-8") == '{"event": "call"}\n'
    assert (d / "kalshi_run.json").read_text(encoding="utf-8") == "{}" and not (d / "scratch" / "got.txt").exists()


def test_packages_that_open_files_in_compiled_code_are_refused(run):                 # RR7-S2
    pytest.importorskip("pyarrow")
    d, _, py = run
    for code in ("import pyarrow.csv as c; print(c.read_csv(O + '/secret.txt'))", "import pyarrow as pa; pa.OSFile('../runner_tools.jsonl', 'wb')",
                 "import importlib; importlib.import_module('pyarrow.lib')", "import torch",
                 "import importlib.util as u, sysconfig, glob\nf = glob.glob(sysconfig.get_paths()['platlib'] + '/pyarrow/lib.*')[0]\n"
                 "s = u.spec_from_file_location('lib', f); s.loader.exec_module(u.module_from_spec(s))"):
        r = py(code)
        assert r.returncode != 0 and "agent run" in r.stderr, (code, r.stdout, r.stderr)
    assert (d / "runner_tools.jsonl").read_text(encoding="utf-8") == '{"event": "call"}\n'


@pytest.mark.parametrize("code", [
    "import tkinter; tkinter.Tcl().eval('set f [open ../runner_tools.jsonl w]; close $f')",
    "import _tkinter",
    "import importlib.util as u, _socket, os\nf = os.path.join(os.path.dirname(_socket.__file__), '_tkinter.pyd')\n"
    "s = u.spec_from_file_location('a._tkinter', f); s.loader.exec_module(u.module_from_spec(s))",
    "import scipy.io; scipy.io.mmwrite('../x.mtx', [[1]])"])
def test_tcl_and_the_mtx_writer_are_refused(run, code):                              # review of 42a0181, A-S1
    if "scipy" in code:
        pytest.importorskip("scipy")
    elif "_socket" in code and sys.platform != "win32":
        pytest.skip("a .pyd path")
    d, _, py = run
    r = py(code)
    assert r.returncode != 0 and "agent run" in r.stderr, (r.stdout, r.stderr)
    assert (d / "runner_tools.jsonl").read_text(encoding="utf-8") == '{"event": "call"}\n' and not (d / "x.mtx").exists()


def test_pandas_and_scikit_learn_still_work(run):                                     # RR7-S2, RR7-N1
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    r = run[2]("import io, pandas as pd, scipy.stats\nfrom sklearn.linear_model import LogisticRegression\n"
               "d = pd.read_csv(io.StringIO('x,y,s\\n0,0,a\\n1,1,b\\n2,1,c\\n-1,0,d')); d.to_csv('d.csv')\n"
               "print(len(pd.read_csv('d.csv')), LogisticRegression().fit(d[['x']], d.y).predict([[2]])[0])")
    assert r.returncode == 0 and r.stdout.split() == ["4", "1"], r.stderr


def test_a_link_inside_the_folder_does_not_lead_out_of_it(run):
    d, out, py = run
    link = d / "scratch" / "j"
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(out), str(link))
    else:
        os.symlink(out, link)
    for code in ("print(open('j/secret.txt').read())", "open('j/new.txt', 'w').write('x')", "import os; print(os.listdir('j'))"):
        r = py(code)
        assert r.returncode != 0 and "agent run" in r.stderr, (code, r.stdout)
    assert not (out / "new.txt").exists()


def test_ordinary_work_in_the_folder_still_runs(run):
    d, _, py = run
    r = py("import ctypes, json, math, os, shutil, statistics, uuid\n"
           "shutil.copy2('n.txt', 'm.txt'); os.rename('m.txt', 'k.txt'); os.makedirs('sub', exist_ok=True)\n"
           "json.dump([1], open('sub/a.json', 'w')); print(open('k.txt').read(), open('../runner_tools.jsonl').read().strip(), math.exp(0))")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["invented", *json.dumps({"event": "call"}).split(), "1.0"]
    if pytest.importorskip("numpy"):
        assert py("import numpy as np; print(np.linalg.inv(np.eye(2))[0, 0])").stdout.strip() == "1.0"
