"""Query an owning RMQ index and round-trip the CLI's native artifact format."""
from pathlib import Path
from tempfile import TemporaryDirectory

from pixie import RMQ

values = [7, 2, 2, -1, 5]
index = RMQ(values)
assert index.arg_min(1, 3) == 1
assert index.range_min(0, 5) == -1
with TemporaryDirectory() as directory:
    path = Path(directory) / 'values.pixie'
    index.save(path)
    loaded = RMQ.load(path, values, load_mode='mmap')
    assert loaded.arg_min(0, 5) == 3
print('RMQ queries and native artifact round-trip OK')
