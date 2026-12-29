import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from implied.method import provenance
from implied.method.runners import arms
from implied.method.runners.local import LocalBackend
from implied.method.runners import prompts
from runner_helpers import make_bank
from test_fix3 import _fx, _l1, _made


@pytest.mark.parametrize('token', ['$(example)', '`example`', ';', '&&', '||', '|', '>', '<'])
def test_shell_metacharacters_are_never_trusted_tool_commands(token):
    command = f'python -m implied.method run-tool base-rate "{token}"'
    assert not provenance.is_run_tool_command('Bash', {'command': command}, 'base-rate')


def test_plain_quoted_tool_command_is_trusted():
    assert provenance.is_run_tool_command(
        'Bash', {'command': '"C:/Program Files/Python/python.exe" -m implied.method run-tool base-rate "A question?"'},
        'base-rate',
    )


@pytest.mark.skipif(not hasattr(sys.flags, "safe_path"), reason="safe path requires Python 3.11")
@pytest.mark.parametrize('safe_path, add_cwd, expected', [(False, False, False), (True, True, False), (True, False, True)])
def test_trusted_python_tool_needs_a_safe_module_path(tmp_path, safe_path, add_cwd, expected):
    src = Path(__file__).resolve().parents[2] / 'src'
    guard = src / 'implied' / 'method' / 'runners' / 'pyguard'
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(guard), str(src)] + (['.'] if add_cwd else []))}
    env.pop('PYTHONSAFEPATH', None)
    probe = (
        'import sys, runpy\n'
        'sys.orig_argv = [sys.executable, "-m", "implied.method", "run-tool"]\n'
        f'print(runpy.run_path({str(guard / "sitecustomize.py")!r})["_IS_TOOL"])\n'
    )
    result = subprocess.run([sys.executable, *(['-P'] if safe_path else []), '-c', probe], cwd=tmp_path, env=env,
                            check=True, capture_output=True, text=True)
    assert result.stdout.strip() == str(expected)


def test_comparison_backend_rejects_an_arbitrary_search_callback():
    def external_search(query):
        pytest.fail('Comparison arm tried the external search callback')

    with pytest.raises(ValueError, match='NewsSearch'):
        LocalBackend('fixture', 'http://127.0.0.1:1', search=external_search)


def test_p0_uses_the_tool_point_even_when_the_interval_is_wide():
    answer = {'n': 2, 'p0': 0.5, 'p0_event_weighted': 0.6, 'ci95': [0.09, 0.91]}
    assert provenance.p0_consistent(0.505, answer)
    assert not provenance.p0_consistent(0.506, answer)
    assert not provenance.p0_consistent(0.6, answer)


def test_python_calc_can_supply_code_counts_and_market_counts_cannot():
    calls = [
        {'tool': 'python_calc', 'input': {'code': '20 + 22'}, 'result': '42'},
        {'tool': 'kalshi_tool', 'input': {'argv': ['search', 'example']}, 'result': '51'},
        {'tool': 'Bash', 'input': {'command': 'python -m implied.method kalshi-tool search example'}, 'result': '52'},
    ]
    assert provenance.texts_from_calls(calls) == ['42']


def test_research_must_finish_before_the_record_is_written():
    record = _fx('fx04_stale_anchor_h1')
    _made(record, pages=[e['source_url'] for e in record['evidence']])
    write = {'tool': 'Write', 'input': {'file_path': 'scratch/record.json'}, 'is_error': False}
    search = {'tool': 'WebSearch', 'input': {'query': 'example'}, 'is_error': False}
    record['log']['tool_calls'] += [write, search]
    assert not _l1(record, [])['records'][0]['checks']['research_step']['ok']
    record['log']['tool_calls'].append({'tool': 'Edit', 'input': {'file_path': 'record.json'}, 'is_error': False})
    assert _l1(record, [])['records'][0]['checks']['research_step']['ok']


def test_runner_keeps_record_write_markers_without_record_contents(tmp_path):
    write = {'tool': 'Write', 'input': {'file_path': 'record.json', 'content': 'private draft'},
             'at': None, 'result_at': None, 'is_error': False, 'result_chars': 0}
    job = prompts.load_tasks([make_bank(tmp_path)])[0]
    wrapped, _ = prompts.finalise(_fx(), job, runner_id='frontier:test', model='test', setup={},
                                  tool_log=[write], retrieval_log=[], transcript_path='fixture',
                                  started_at='2026-12-13T00:00:00Z', finished_at='2026-12-13T00:00:01Z')
    call = wrapped['log']['tool_calls'][1]
    assert call['tool'] == 'Write' and call['input'] == {'file_path': 'record.json'}


def test_snapshot_fingerprints_index_and_reports_dirty_source(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    index = tmp_path / 'index.sqlite'
    index.write_bytes(b'first')
    before = arms.news_snapshot(str(repo), str(tmp_path), str(index))
    assert before['index_sha256'] == hashlib.sha256(b'first').hexdigest()
    assert before['news_dirty'] is False
    index.write_bytes(b'second')
    (repo / 'fixture.py').write_text('value = 1', encoding='utf-8')
    after = arms.news_snapshot(str(repo), str(tmp_path), str(index))
    assert after['index_sha256'] == hashlib.sha256(b'second').hexdigest()
    assert after['news_dirty'] is True
