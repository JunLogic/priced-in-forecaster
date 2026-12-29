import hashlib
import json
from pathlib import Path

import pytest

from implied.news.index import connect
from implied.method import l1
from implied.method.runners import arms, frontier, local, prompts
from runner_helpers import make_bank
from test_fix3 import _fx


def test_registered_news_rejects_an_index_changed_after_registration(tmp_path):
    snap = tmp_path / 'snapshots' / 'refresh-test'
    snap.mkdir(parents=True)
    index = snap / 'index.sqlite'
    connect(index).close()  # an empty but real index
    expected = hashlib.sha256(index.read_bytes()).hexdigest()
    (snap / 'snapshot.json').write_text(json.dumps({'snapshot_id': snap.name, 'index_sha256': expected}), encoding='utf-8')
    _, actual_index, identity = arms.registered_news(snap.name, tmp_path)
    assert Path(actual_index) == index and identity == {'id': snap.name, 'sha256': expected}
    index.write_bytes(b'modified index')
    with pytest.raises(ValueError, match='registry entry'):
        arms.registered_news(snap.name, tmp_path)


def test_a_batch_does_not_start_without_the_document_table(tmp_path, monkeypatch):
    """Slow searches used up 16 of 17 Opus runs on 20 Dec: the error comes before the first run (review, C-S2)."""
    snap = tmp_path / 'snapshots' / 'refresh-test'
    snap.mkdir(parents=True)
    connect(snap / 'index.sqlite').close()
    sha = hashlib.sha256((snap / 'index.sqlite').read_bytes()).hexdigest()
    (snap / 'snapshot.json').write_text(json.dumps({'snapshot_id': snap.name, 'index_sha256': sha}), encoding='utf-8')
    monkeypatch.setattr('implied.news.fastsearch.os.replace', lambda *a: (_ for _ in ()).throw(PermissionError('in use')))
    with pytest.raises(RuntimeError, match='no document table file'):
        arms.registered_news(snap.name, tmp_path)


@pytest.mark.parametrize('other_hash, match', [('a', True), ('b', False), (None, False)])
def test_l1_compares_only_b_and_g0_at_the_same_as_of(other_hash, match):
    b, g0, live = (_fx() for _ in range(3))
    for record, runner, hash_char in zip((b, g0, live), ('frontier:b', 'local:g0', 'frontier-live:b'),
                                         ('a', other_hash, 'c')):
        record['record_id'] = runner
        record['log']['runner_id'] = runner
        if hash_char is not None:
            record['log']['news_snapshot'] = {'id': 'refresh-fixture', 'sha256': hash_char * 64}
    checked = l1.check_records([b, g0, live])['records']
    assert [r['checks']['paired_news_snapshot']['ok'] for r in checked[:2]] == [match, match]
    assert 'paired_news_snapshot' not in checked[2]['checks']


def test_b_and_g0_dry_runs_pin_the_identical_snapshot(tmp_path, monkeypatch, capsys):
    bank = make_bank(tmp_path / 'bank')
    index = tmp_path / 'index.sqlite'
    index.write_bytes(b'fixture')
    identity = {'id': 'refresh-test', 'sha256': hashlib.sha256(index.read_bytes()).hexdigest()}
    src = Path(__file__).resolve().parents[2] / 'src'
    monkeypatch.setattr(arms, 'registered_news', lambda sid: (str(src), str(index), identity))
    common = ['--tasks', str(bank), '--root', str(tmp_path / 'runs'), '--batch', 'fixture', '--limit', '1',
              '--news-snapshot', identity['id'], '--model', 'model-fixture', '--dry-run']
    assert frontier.main(common + ['--claude', 'fixture-command']) == 0
    b_output = capsys.readouterr().out
    assert local.main(common + ['--api', 'ollama', '--base-url', 'http://127.0.0.1:1']) == 0
    g_output = capsys.readouterr().out
    for output in (b_output, g_output):
        assert 'DRY RUN: 1 tasks' in output and json.dumps(identity, sort_keys=True) in output
    assert not (tmp_path / 'runs').exists()
    task = prompts.load_tasks([bank])[0]
    result, _ = prompts.finalise(_fx(), task, runner_id='frontier:b', model='fixture', setup={'news_snapshot': identity},
                                tool_log=[], retrieval_log=[], transcript_path='fixture', started_at=task['as_of'],
                                finished_at=task['as_of'])
    assert result['log']['news_snapshot'] == identity
