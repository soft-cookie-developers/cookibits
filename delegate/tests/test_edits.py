import pytest

from cookibits_delegate.edits import EditFormatError, apply, normalize, parse

ANSWER = """Here is the change.

calc.py
```python
<<<<<<< SEARCH
def add(a, b):
    raise NotImplementedError
=======
def add(a, b):
    return a + b
>>>>>>> REPLACE
```

new_mod.py
```python
<<<<<<< SEARCH
=======
X = 1
>>>>>>> REPLACE
```
"""


def test_parse_reads_path_search_and_replace():
    edits = parse(ANSWER)
    assert [e.path for e in edits] == ["calc.py", "new_mod.py"]
    assert edits[0].search == "def add(a, b):\n    raise NotImplementedError\n"
    assert edits[0].replace == "def add(a, b):\n    return a + b\n"
    assert edits[1].search == ""


def test_parse_rejects_unterminated_block():
    with pytest.raises(EditFormatError):
        parse("calc.py\n<<<<<<< SEARCH\nx\n=======\ny\n")


def test_apply_edits_and_creates_files(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    raise NotImplementedError\n")
    result = apply(tmp_path, parse(ANSWER), {"calc.py", "new_mod.py"})
    assert result.failures == []
    assert "return a + b" in (tmp_path / "calc.py").read_text()
    assert (tmp_path / "new_mod.py").read_text() == "X = 1\n"


def test_apply_refuses_files_outside_the_editable_set(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    raise NotImplementedError\n")
    result = apply(tmp_path, parse(ANSWER), {"calc.py"})
    assert result.changed == ["calc.py"]
    assert "not in the list" in result.failures[0]
    assert not (tmp_path / "new_mod.py").exists()


def test_apply_tolerates_trailing_whitespace_only(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):   \n    raise NotImplementedError\n")
    assert apply(tmp_path, parse(ANSWER)[:1], {"calc.py"}).failures == []
    (tmp_path / "calc.py").write_text("def add(a,b):\n    raise NotImplementedError\n")
    assert "not found" in apply(tmp_path, parse(ANSWER)[:1], {"calc.py"}).failures[0]


@pytest.mark.parametrize("path", ["/etc/passwd", "../x.py", "a/../../x.py"])
def test_normalize_refuses_paths_leaving_the_repository(path):
    assert normalize(path) == ""
