"""Which column XYZ.alt_column picks as the transmitter height.

A SkyTEM-style XYZ carries ``Alt`` as an elevation (terrain plus height),
next to the mapped height ``TxAltitude``. alt_column used to try a bare
``alt`` before ``TxAltitude``, so a dataset still in alc naming resolved to
the elevation: about a thousand meters more than any height, and every
sounding then fails an altitude limit.
"""

import pandas as pd
import pytest

from libaarhusxyz.xyz import XYZ


def dataset(**columns):
    flightlines = pd.DataFrame({"Line": [100, 100], "UTMX": [0.0, 20.0], "UTMY": [0.0, 0.0],
                                **columns})
    return XYZ({"flightlines": flightlines,
                "layer_data": {"Gate_Ch01": pd.DataFrame([[1.0, 2.0], [1.0, 2.0]])},
                "model_info": {}})


HEIGHT = [30.0, 31.0]        # transmitter height above ground [m]
ELEVATION = [2030.0, 2031.0]  # terrain plus height [m]


def test_alc_naming_with_txaltitude_and_alt_picks_txaltitude():
    assert dataset(TxAltitude=HEIGHT, Alt=ELEVATION).alt_column == "TxAltitude"


def test_normalized_naming_picks_tx_altitude():
    assert dataset(tx_altitude=HEIGHT, alt=ELEVATION).alt_column == "tx_altitude"


def test_normalizing_an_alc_file_with_both_picks_the_height():
    xyz = dataset(TxAltitude=HEIGHT, Alt=ELEVATION)
    xyz.normalize(naming_standard="libaarhusxyz")
    assert xyz.alt_column == "tx_altitude"
    assert list(xyz.flightlines[xyz.alt_column]) == HEIGHT


@pytest.mark.parametrize("name", ["alt", "Alt"])
def test_a_file_with_only_alt_still_picks_alt(name):
    assert dataset(**{name: HEIGHT}).alt_column == name


def test_no_altitude_column_gives_none():
    assert dataset().alt_column is None
