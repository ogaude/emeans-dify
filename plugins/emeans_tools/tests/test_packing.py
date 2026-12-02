import base64
from array import array

import pytest

from emeans_tools_lib.packing import pack_f32


def test_round_trip_exact():
    rows = [[0.5 * (i + j) for j in range(5)] for i in range(3)]
    packed = pack_f32(rows)
    assert packed.to_wire() == {"dtype": "float32", "shape": [3, 5], "data": packed.data}
    buf = array("f")
    buf.frombytes(base64.b64decode(packed.data))
    assert list(buf) == [v for r in rows for v in r]


def test_ragged_rows_rejected():
    with pytest.raises(ValueError):
        pack_f32([[1.0, 2.0], [1.0]])


def test_empty_rejected():
    with pytest.raises(ValueError):
        pack_f32([])
    with pytest.raises(ValueError):
        pack_f32([[]])


@pytest.mark.parametrize("big", [1e39, -1e39, 3.5e38])
def test_value_above_float32_range_rejected(big):
    with pytest.raises(ValueError, match="row 1 has a value outside the float32 range"):
        pack_f32([[1.0, 2.0], [0.5, big]])


def test_float32_max_and_real_non_finite_still_pack():
    f32_max = 3.4028234663852886e38
    buf = array("f")
    buf.frombytes(base64.b64decode(pack_f32([[f32_max, -f32_max]]).data))
    assert list(buf) == [f32_max, -f32_max]
    # Genuine NaN/inf inputs are left for the sidecar to reject (422 nan_or_inf), as before.
    pack_f32([[float("inf"), 0.0]])
    pack_f32([[float("nan"), 1e39]])
