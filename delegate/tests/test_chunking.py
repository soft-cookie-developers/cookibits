from cookibits_delegate.chunking import MAX_LINE_CHARS, chunk, numbered_lines


def count(text):
    return len(text) // 4


def test_lines_are_numbered_from_one():
    assert numbered_lines("a\nb") == ["1| a\n", "2| b\n"]


def test_long_lines_are_cut_and_say_so():
    line = numbered_lines("x" * (MAX_LINE_CHARS + 10))[0]
    assert "10 more chars" in line
    assert len(line) < MAX_LINE_CHARS + 50


def test_chunks_cover_every_line_once_within_budget():
    lines = numbered_lines("\n".join(f"line {i} " + "y" * (i % 50) for i in range(5000)))
    parts = chunk(lines, 2000, count)
    assert parts[0].first_line == 1
    assert parts[-1].last_line == len(lines)
    for before, after in zip(parts, parts[1:]):
        assert after.first_line == before.last_line + 1
    assert all(count(p.text) <= 2000 for p in parts)
    assert len(parts) > 1


def test_short_text_is_one_chunk():
    parts = chunk(numbered_lines("one\ntwo"), 1000, count)
    assert [(p.first_line, p.last_line) for p in parts] == [(1, 2)]


def test_estimate_that_overshoots_is_corrected_by_the_count():
    lines = numbered_lines("\n".join("z" * 30 for _ in range(1000)))
    strict = lambda text: len(text)  # one token per character
    parts = chunk(lines, 500, strict)
    assert all(strict(p.text) <= 500 for p in parts)
