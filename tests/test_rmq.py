import gc
import json
import os
from pathlib import Path
import random
import subprocess

import pytest
from pixie import RMQ

IMPLEMENTATIONS = ['sparse-table', 'segment-tree', 'hybrid-btree',
                   'cartesian-rmm', 'cartesian-hybrid-btree', 'cartesian-btree']


@pytest.mark.parametrize('implementation', IMPLEMENTATIONS)
def test_queries_against_oracle(implementation):
    rng = random.Random(37)
    for size in [0, 1, 7, 65, 513, 1025]:
        values = [rng.randrange(-20, 20) for _ in range(size)]
        rmq = RMQ(values, implementation=implementation)
        assert len(rmq) == size
        assert rmq.implementation == implementation
        assert rmq.memory_usage_bytes > 0
        if size:
            ranges = [(0, size), (size-1, size)]
            for _ in range(50):
                left = rng.randrange(size)
                ranges.append((left, rng.randrange(left+1, size+1)))
            for left, right in ranges:
                expected = min(range(left, right), key=values.__getitem__)
                assert rmq.arg_min(left, right) == expected
                assert rmq.range_min(left, right) == values[expected]
        for left, right in [(-1, size), (0, 0), (1, 0), (0, size+1)]:
            with pytest.raises(IndexError):
                rmq.arg_min(left, right)
            with pytest.raises(IndexError):
                rmq.range_min(left, right)


def test_owned_source_and_limits():
    values = [2**63-1, -2**63, -2**63, 0]
    rmq = RMQ(values)
    values[:] = [1]
    assert rmq.arg_min(0, 4) == 1
    assert rmq.range_min(0, 4) == -2**63
    exported = rmq.values
    exported[1] = 99
    del values, exported
    gc.collect()
    assert rmq.arg_min(0, 4) == 1
    for invalid in [[2**63], [-2**63-1], [1.5], ['1']]:
        with pytest.raises((TypeError, OverflowError)):
            RMQ(invalid)
    with pytest.raises(ValueError):
        RMQ([1], implementation='unknown')


@pytest.mark.parametrize('load_mode', ['ram', 'mmap'])
@pytest.mark.parametrize('validation', ['full', 'quick'])
def test_roundtrip(tmp_path, load_mode, validation):
    values = [7, 2, 2, -1, 5] * 130
    path = tmp_path / 'index.pixie'
    RMQ(values).save(path)
    loaded = RMQ.load(path, values, load_mode=load_mode, validation=validation)
    path.unlink()
    values.clear()
    gc.collect()
    assert loaded.arg_min(0, len(loaded)) == 3
    assert loaded.range_min(0, len(loaded)) == -1
    loaded.save(path)
    assert RMQ.load(path, loaded.values).arg_min(1, 3) == 1


def test_empty_roundtrip(tmp_path):
    path = tmp_path / 'empty.pixie'
    RMQ([]).save(path)
    assert len(RMQ.load(path, [])) == 0


@pytest.mark.parametrize('load_mode', ['ram', 'mmap'])
def test_load_errors(tmp_path, load_mode):
    path = tmp_path / 'index.pixie'
    values = list(range(600))
    RMQ(values).save(path)
    original = path.read_bytes()
    for corrupt in [b'', original[:24], b'BADMAGIC'+original[8:], original+b'\0']:
        path.write_bytes(corrupt)
        with pytest.raises(ValueError):
            RMQ.load(path, values, load_mode=load_mode)
    path.write_bytes(original)
    for bad_source in [values[:-1], list(reversed(values))]:
        with pytest.raises(ValueError):
            RMQ.load(path, bad_source, load_mode=load_mode)
    with pytest.raises(ValueError):
        RMQ.load(path, values, load_mode='other')
    with pytest.raises(ValueError):
        RMQ.load(path, values, validation='other')
    with pytest.raises(RuntimeError):
        RMQ.load(tmp_path / 'absent', values, load_mode=load_mode)


@pytest.mark.parametrize('implementation', [i for i in IMPLEMENTATIONS if i != 'cartesian-hybrid-btree'])
def test_nonserializable(tmp_path, implementation):
    path = tmp_path / 'untouched'
    path.write_bytes(b'preserve')
    with pytest.raises(ValueError):
        RMQ([1, 0], implementation=implementation).save(path)
    assert path.read_bytes() == b'preserve'


@pytest.mark.parametrize('load_mode', ['ram', 'mmap'])
def test_cli_interchange(tmp_path, load_mode):
    cli = os.environ.get('PIXIE_CLI')
    if not cli:
        pytest.skip('Set PIXIE_CLI to run actual CLI interchange tests')
    values = [7, 2, 2, -1, 5] * 130
    data = tmp_path / 'values.txt'
    data.write_text(' '.join(map(str, values)))
    cli_artifact = tmp_path / 'cli.pixie'
    subprocess.run([cli, 'rmq', 'build', '--data', str(data), '--output', str(cli_artifact)], check=True, capture_output=True, text=True)
    loaded = RMQ.load(cli_artifact, values, load_mode=load_mode)
    assert loaded.arg_min(0, len(values)) == 3
    python_artifact = tmp_path / 'python.pixie'
    RMQ(values).save(python_artifact)
    assert python_artifact.read_bytes() == cli_artifact.read_bytes()
    queries = [{'op': 'arg_min', 'ranges': [[1, 3], [0, len(values)], [513, 650]]},
               {'op': 'min', 'ranges': [[0, len(values)], [1, 3]]}]
    output = subprocess.run([cli, 'rmq', 'query', '--data', str(data), '--index', str(python_artifact),
                             '--load-mode', load_mode, '--validation-mode', 'full'],
                            input='\n'.join(map(json.dumps, queries))+'\n', check=True, capture_output=True, text=True)
    results = [json.loads(line)['result'] for line in output.stdout.splitlines()]
    assert results == [[1, 3, 513], [-1, 2]]
