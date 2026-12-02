from emeans_tools_lib.normalize import exact_prepass, normalise_text


def test_normalise():
    assert normalise_text("  Hello   WORLD\n") == "hello world"
    assert normalise_text("e\u0301") == normalise_text("\u00e9") == "\u00e9"
    assert normalise_text("a\u00a0\u2003b\tc") == "a b c"
    assert normalise_text("Stra\u00dfe") == normalise_text("STRASSE")


def test_exact_prepass():
    unique, dropped, blanks = exact_prepass(["A b", "a  B", "", "c", "  "])
    assert unique == [0, 3]
    assert dropped == {1: 0}
    assert blanks == [2, 4]


def test_exact_prepass_empty():
    assert exact_prepass([]) == ([], {}, [])
