"""Native tree artifacts shared with the pixie CLI."""
import gc
import json
import os
import subprocess

import pytest

from pixie import BPTree, Permutation, Tree


FORMS = [
    {"children": [[2], [], [], [0, 1]]},
    {"parents": [3, 3, 0]},
    {"edges": [[3, 0], [0, 2], [3, 1]]},
]
ENCODINGS = ["bp", "dfuds", "louds", "fc"]


def cli(*args, lines=None, check=True):
    executable = os.environ.get("PIXIE_CLI")
    if not executable:
        pytest.skip("Set PIXIE_CLI to exercise binary interchange")
    return subprocess.run([executable, "tree", *map(str, args)], text=True,
                          input=lines, capture_output=True, check=check)


def query_batch(tree):
    return [
        ({"op": "size"}, len(tree)),
        ({"op": "root", "id": "α"}, tree.root),
        ({"op": "parent", "node": 3}, tree.parent(3)),
        ({"op": "parent", "node": 2}, tree.parent(2)),
        ({"op": "degree", "node": 3}, tree.degree(3)),
        ({"op": "child", "node": 3, "index": 1}, tree.child(3, 1)),
        ({"op": "children", "node": 3}, tree.children(3)),
        ({"op": "children", "node": 2}, tree.children(2)),
        ({"op": "path", "from": 2, "to": 1}, tree.path(2, 1)),
    ]


@pytest.mark.parametrize("mode", ["mmap", "ram"])
@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("document", FORMS)
def test_cli_python_interchange(tmp_path, document, encoding, mode):
    src = tmp_path / "input.json"
    src.write_text(json.dumps(document))
    binary, sidecar = tmp_path / "cli.px", tmp_path / "cli.perm.px"
    cli("convert", src, "--to", encoding, "-o", binary)
    t, p = Tree.from_json(document, to=encoding)
    pybin, pyperm = tmp_path / "python.px", tmp_path / "python.perm.px"
    t.save(pybin)
    p.save(pyperm)
    assert binary.read_bytes() == pybin.read_bytes()
    assert sidecar.read_bytes() == pyperm.read_bytes()
    mapping = Permutation.load(sidecar, load_mode=mode)
    loaded = Tree.load(binary, load_mode=mode, permutation=mapping)
    binary.unlink()
    sidecar.unlink()
    del mapping
    gc.collect()
    batch = query_batch(loaded)
    assert [result for _, result in batch] == [
        4, 3, None, 0, 2, 1, [0, 1], [], [2, 0, 3, 1]]
    output = cli("query", pybin, "--permutation", pyperm, "--load-mode", mode,
                 lines="\n".join(json.dumps(q) for q, _ in batch))
    assert [json.loads(s) for s in output.stdout.splitlines()] == [
        {"result": v, **({"id": q["id"]} if "id" in q else {})} for q, v in batch]
    assert all(p.inverse(p[i]) == i for i in range(len(p)))
    for target in ENCODINGS:
        converted, composed = loaded.convert(target)
        cli("convert", pybin, "--to", target, "--source-permutation", pyperm,
            "--load-mode", mode, "-o", binary)
        converted.save(tmp_path / "converted.px")
        composed.save(tmp_path / "composed.px")
        assert binary.read_bytes() == (tmp_path / "converted.px").read_bytes()
        assert sidecar.read_bytes() == (tmp_path / "composed.px").read_bytes()
        assert converted.with_permutation(composed).path(2, 1) == [2, 0, 3, 1]


@pytest.mark.parametrize("doc", [{}, {"children": [], "edges": []}, {"other": []},
    {"children": [[1, 1], []]}, {"children": [[], [2], [1]]},
    {"parents": [0]}, {"parents": [9]}, {"parents": [True]}, {"edges": [[0]]},
    {"edges": [[0, 1], [1, 1]]}, {"children": [[], []]}])
def test_invalid_topology(tmp_path, doc):
    with pytest.raises((ValueError, TypeError, OverflowError)):
        Tree.from_json(doc)
    output = tmp_path / "out.px"
    err = cli("convert", "-", "--to", "bp", "-o", output,
              lines=json.dumps(doc), check=False)
    assert err.returncode == 3
    assert not output.exists()
    assert not (tmp_path / "out.perm.px").exists()


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_empty_singleton_and_query_errors(tmp_path, encoding):
    for doc, n in [({"children": []}, 0), ({"edges": []}, 1), ({"parents": []}, 1)]:
        tree, p = Tree.from_json(doc, to=encoding)
        path = tmp_path / "t.px"
        tree.save(path)
        assert Tree.load(path).root == (0 if n else None)
        assert len(p) == len(tree) == n
        out = cli("query", path, lines='{"op":"size"}\n{"op":"child","node":0,"index":0}', check=False)
        assert out.returncode == 3 and "query line 2" in out.stderr
        assert json.loads(out.stdout) == {"result": n}
    for line in ['{"op":"size","op":"root"}', '{"op":"size","extra":0}', '[]', '{"op":"degree","node":true}']:
        assert cli("query", path, lines=line, check=False).returncode == 3


def test_existing_tree_save(tmp_path):
    path = tmp_path / "native.px"
    BPTree("(()())").save(path)
    assert Tree.load(path).children(0) == [1, 2]


def test_forest_cover_unit_boundaries(tmp_path):
    doc = {"parents": [600] * 600}
    tree, mapping = Tree.from_json(doc, to="fc")
    path, perm = tmp_path / "t.px", tmp_path / "p.px"
    tree.save(path)
    mapping.save(perm)
    view = Tree.load(path, permutation=Permutation.load(perm))
    assert view.children(600) == list(range(600))
    assert view.path(0, 599) == [0, 600, 599]
    out = cli("query", path, "--permutation", perm, lines='{"op":"children","node":600}\n{"op":"path","from":0,"to":599}')
    assert [json.loads(s)["result"] for s in out.stdout.splitlines()] == [view.children(600), view.path(0, 599)]


def test_native_numbering_and_unsorted_edges(tmp_path):
    tree, p = Tree.from_json({"edges": [[1, 2], [1, 0]]}, to="bp")
    assert [p[i] for i in range(3)] == [1, 2, 0]
    assert tree.children(0) == [1, 2]
    assert tree.with_permutation(p).children(1) == [2, 0]
    tree.save(tmp_path / "t.px")
    out = cli("query", tmp_path / "t.px", lines='{"op":"children","node":0}')
    assert json.loads(out.stdout)["result"] == tree.children(0)


@pytest.mark.parametrize("mode", ["ram", "mmap"])
def test_corrupt_artifacts_and_output_alias(tmp_path, mode):
    tree, mapping = Tree.from_json(FORMS[0])
    treepath, permpath = tmp_path / "tree.px", tmp_path / "tree.perm.px"
    tree.save(treepath)
    mapping.save(permpath)
    original = treepath.read_bytes()
    for contents in [original[:-1], original + b"!", permpath.read_bytes()]:
        treepath.write_bytes(contents)
        with pytest.raises(ValueError):
            Tree.load(treepath, load_mode=mode)
        assert cli("query", treepath, "--load-mode", mode,
                   lines='{"op":"size"}', check=False).returncode == 3
    treepath.write_bytes(original)
    failed = cli("convert", treepath, "--to", "fc", "-o", treepath,
                 "--permutation-out", treepath, check=False)
    assert failed.returncode == 3
    assert treepath.read_bytes() == original
    with pytest.raises(TypeError):
        tree.degree(True)
    with pytest.raises(ValueError):
        tree.with_permutation(Permutation([0]))


def test_conversion_without_source_permutation(tmp_path):
    original, _ = Tree.from_json(FORMS[0], to="bp")
    src = tmp_path / "input.px"
    original.save(src)
    for encoding in ENCODINGS:
        tree, mapping = original.convert(encoding)
        out, sidecar = tmp_path / "out.px", tmp_path / "out.perm.px"
        cli("convert", src, "--to", encoding, "-o", out)
        actual = Permutation.load(sidecar)
        assert [actual[i] for i in range(len(actual))] == [mapping[i] for i in range(len(mapping))]
        assert tree.with_permutation(actual).children(0) == original.children(0)
        if encoding in ("bp", "dfuds"):
            assert sidecar.stat().st_size == 32
            assert list(mapping) == list(range(len(original)))


def test_compose_maps_during_json_construction(tmp_path):
    p = Permutation([1, 2, 3, 0])
    path = tmp_path / "source.px"
    p.save(path)
    tree, result = Tree.from_json(FORMS[0], source_permutation=p)
    assert tree.with_permutation(result).path(3, 2) == [3, 1, 0, 2]
    cli("convert", "-", "--to", "bp", "-o", tmp_path / "out.px",
        "--source-permutation", path, lines=json.dumps(FORMS[0]))
    result.save(path)
    assert path.read_bytes() == (tmp_path / "out.perm.px").read_bytes()


@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("mode", ["mmap", "ram"])
def test_display(tmp_path, encoding, mode):
    t, p = Tree.from_json(FORMS[0], to=encoding)
    tree = t.with_permutation(p)
    artifact, sidecar = tmp_path / "nodes.px", tmp_path / "nodes.perm.px"
    t.save(artifact)
    p.save(sidecar)
    args = (artifact, "--permutation", sidecar, "--load-mode", mode)
    expected = " 3\n┌┴─┐\n0  1\n│\n2"
    assert str(tree) == f"Tree(encoding='{encoding}', size=4, root=3)"
    assert tree.to_text() == expected
    assert cli("print", *args).stdout == expected + "\n"
    assert cli("print", *args, "--root", 0).stdout == tree.to_text(root=0) + "\n" == "0\n│\n2\n"
    assert cli("draw", *args, "--max-nodes", 2).stdout == tree.to_dot(max_nodes=2) + "\n"
    assert tree.to_dot(max_nodes=2).count('label="..."') == 2
    assert cli("print", *args, "--root", 4, check=False).returncode != 0
    assert cli("draw", *args, "--max-nodes", 0, check=False).returncode != 0


def test_empty_and_wide_display(tmp_path):
    empty, _ = Tree.from_json({"children": []})
    assert str(empty) == "Tree(encoding='bp', size=0, root=None)"
    assert empty.to_text() == ""
    assert "->" not in empty.to_dot()
    t, p = Tree.from_json({"parents": [600] * 600}, to="fc")
    wide = t.with_permutation(p)
    assert wide.to_text(max_nodes=3).splitlines()[-1].split() == ["0", "1", "..."]
    assert wide.to_text(max_nodes=601).splitlines()[-1].split() == list(map(str, range(600)))
    t.save(tmp_path / "wide.px")
    p.save(tmp_path / "ids.px")
    assert cli("print", tmp_path / "wide.px", "--permutation", tmp_path / "ids.px",
               "--max-nodes", 601).stdout == wide.to_text(max_nodes=601) + "\n"


def test_terminal_tree_colors(tmp_path):
    import errno
    import pty
    import re

    path = tmp_path / "tree.px"
    cli("convert", "-", "--to", "bp", "-o", path, lines=json.dumps(FORMS[0]))
    env = dict(os.environ, TERM="xterm-256color")
    env.pop("NO_COLOR", None)

    def terminal(command, **overrides):
        master, slave = pty.openpty()
        try:
            with os.fdopen(slave, "wb") as out:
                subprocess.run([env["PIXIE_CLI"], "tree", command, str(path),
                                "--max-nodes", "2"], env=env | overrides,
                               stdout=out, check=True)
            data = bytearray()
            try:
                while chunk := os.read(master, 4096):
                    data.extend(chunk)
            except OSError as exc:
                if exc.errno != errno.EIO:
                    raise
            return data.decode().replace("\r\n", "\n")
        finally:
            os.close(master)

    plain = cli("print", path, "--max-nodes", 2).stdout
    colored = terminal("print")
    assert "\x1b[1;36m0" in colored
    assert "\x1b[33m..." in colored
    assert re.sub(r"\x1b\[[0-9;]*m", "", colored) == plain
    assert terminal("print", TERM="dumb") == terminal("print", NO_COLOR="1") == plain
    assert terminal("draw") == cli("draw", path, "--max-nodes", 2).stdout


@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("mode", ["ram", "mmap"])
def test_numbered_context_lifetime_and_numbering(tmp_path, encoding, mode):
    tree, p = Tree.from_json(FORMS[0], to=encoding)
    path = tmp_path / "tree.px"
    tree.save(path)
    mapped = Tree.load(path, permutation=p, load_mode=mode)
    index = mapped.root_navigation_index(budget_bytes=1024)
    other = mapped.traversal_context(cache_bytes=0, root_index=index)
    ctx = mapped.traversal_context(cache_bytes=4096, root_index=index)
    with pytest.raises(ValueError, match="another tree"):
        tree.traversal_context(root_index=index)
    del mapped, index, p
    path.unlink()
    assert len(ctx) == 4 and ctx.root == 3
    before = ctx.allocated_bytes
    snapshot = ctx.scan(3)
    assert ctx.allocated_bytes == before
    assert snapshot.children(3) == [0, 1] and snapshot.children_complete(3)
    assert ctx.fetch(3) and 0 < ctx.allocated_bytes <= 4096
    assert not other.fetch(3) and other.allocated_bytes == 0
    for c in [ctx, other]:
        assert c.parent(3) is None
        assert c.degree(3) == 2 and c.child(3, 1) == 1
        assert c.path(2, 1) == [2, 0, 3, 1]
        with pytest.raises(IndexError):
            c.child(3, 99)
        with pytest.raises(IndexError):
            c.path(4, 4)
    del ctx
    assert snapshot.parent(2) == 0
    assert snapshot.roots == [3] and snapshot.root == 3
    assert snapshot.path(2, 1) == snapshot.source_tree.path(2, 1)
    assert snapshot.child(3, 1) == 1


@pytest.mark.parametrize("encoding", ["bp", "dfuds"])
def test_microtree_miss_preserves_retained_part(encoding):
    tree, _ = Tree.from_json({"parents": list(range(1, 400))}, to=encoding)
    ctx = tree.traversal_context()
    assert ctx.scan(0) is None
    for _ in range(12):
        assert ctx.degree(395) == 1
    assert ctx.allocated_bytes > 0
    before = ctx.allocated_bytes
    assert not ctx.fetch(0)
    assert ctx.allocated_bytes == before
    assert ctx.parent(395) == 394
    assert ctx.path(396, 399) == [396, 397, 398, 399]


@pytest.mark.parametrize("size", ["0", "1B", "1KB", "2KiB", "1MiB"])
def test_cli_cache_size(tmp_path, size):
    tree, _ = Tree.from_json(FORMS[0], to="fc")
    path = tmp_path / "t.px"
    tree.save(path)
    for command in ["query", "print", "draw"]:
        lines = '{"op":"children","node":0}' if command == "query" else None
        assert cli(command, path, "--cache-size", size, lines=lines).stdout == cli(command, path, lines=lines).stdout
    assert cli("query", path, "--cache-size", "64XB", check=False).returncode == 2


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_context_internal_edges_and_boundaries(encoding):
    import random

    rng = random.Random(219)
    rows = [[] for _ in range(700)]
    for child in range(1, len(rows)):
        rows[rng.randrange(child)].append(child)
    tree, p = Tree.from_json({"children": rows}, to=encoding)
    mapped = tree.with_permutation(p)
    ctx = mapped.traversal_context(cache_bytes=8192)
    for source in range(0, len(rows), 13):
        snapshot = ctx.scan(source)
        retained = ctx.fetch(source)
        assert ctx.allocated_bytes <= 8192
        if snapshot is None:
            assert not retained
            continue
        for node in snapshot.nodes():
            assert ctx.parent(node) == mapped.parent(node)
            assert ctx.children(node) == rows[node]
            represented = snapshot.children(node)
            if snapshot.children_complete(node):
                assert represented == rows[node]
            assert all(child in rows[node] for child in represented)
        assert ctx.path(source, 699) == mapped.path(source, 699)


def test_context_empty_and_explicit_descent():
    for encoding in ENCODINGS:
        empty, _ = Tree.from_json({"children": []}, to=encoding)
        ctx = empty.traversal_context(root_index=empty.root_navigation_index())
        assert ctx.root is None and len(ctx) == 0
        with pytest.raises(IndexError):
            ctx.scan(0)
        with pytest.raises(IndexError):
            ctx.fetch(0)
    for encoding in ["bp", "dfuds"]:
        t, _ = Tree.from_json({"parents": list(range(1, 20))}, to=encoding)
        ctx = t.traversal_context()
        node = ctx.child(ctx.root, 0)
        assert ctx.child(node, 0) == 2
        assert ctx.allocated_bytes > 0
