from carsus.io.lanlads.parsers import read_lanl_available_ions


def test_read_lanl_available_ions_multiple_elements(tmp_path):
    expected = {}
    for symbol, atomic_number in (("H", 1), ("He", 2)):
        directory = tmp_path / symbol
        directory.mkdir()
        levels = directory / f"levels_{symbol}1_n1"
        lines = directory / f"plotgfl_{symbol}1_n1"
        levels.touch()
        lines.touch()
        expected[atomic_number, 0] = (levels, lines)

    assert read_lanl_available_ions(tmp_path) == expected


def test_read_lanl_available_ions_empty_directory(tmp_path):
    assert read_lanl_available_ions(tmp_path) == {}
