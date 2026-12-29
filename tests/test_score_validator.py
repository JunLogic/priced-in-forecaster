import csv
import importlib.util
from pathlib import Path
import pytest

PATH = Path(__file__).resolve().parents[1] / 'scripts/labels_v1/score_validator.py'
spec = importlib.util.spec_from_file_location('score_validator', PATH)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def test_exact_interval_boundaries():
    assert score.interval(0, 72)[0] == 0
    assert score.interval(72, 72)[1] == 1
    assert score.interval(20, 72)[0] < 20 / 72 < score.interval(20, 72)[1]


def test_export_validation_and_mapping(tmp_path):
    manifest = {'rows': [{'pair_id': 'p', 'stratum': 'S1', 'haiku': 'CLUE'}]}
    path = tmp_path / 'x.csv'
    def write(rows):
        with path.open('w', encoding='utf8', newline='') as f:
            w = csv.writer(f); w.writerow(['pair_id','ARJUN_FIRST_LABEL','ARJUN_LABEL','ARJUN_NOTE']); w.writerows(rows)
    write([['p','INFORMATIVE','ANSWER KEY','note']])
    r = score.load_export(path, manifest)[0]
    assert (r['ARJUN_FIRST_LABEL'], r['ARJUN_LABEL']) == ('CLUE', 'AK')
    for rows in ([], [['p','','ANSWER KEY','']], [['p','INFORMATIVE','ANSWER KEY',''], ['p','INFORMATIVE','ANSWER KEY','']], [['unknown','INFORMATIVE','ANSWER KEY','']]):
        write(rows)
        with pytest.raises(ValueError): score.load_export(path, manifest)
