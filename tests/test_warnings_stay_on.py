"""Hiding one warning must not hide the later ones (warnings.filterwarnings without catch_warnings does)."""
import re
import warnings
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

import openavmkit
from openavmkit.synthetic.synthetic import make_geo_blocks
from openavmkit.utilities.geometry import clean_geometry, get_crs


def _shapes():
    return gpd.GeoDataFrame({"key": ["a"]}, geometry=[box(-79.6, 36.4, -79.5, 36.5)], crs="EPSG:4326")


@pytest.mark.parametrize("call", [
    lambda: get_crs(_shapes(), "equal_area"),
    lambda: clean_geometry(_shapes()),
    lambda: make_geo_blocks(36.4, -79.6, 300, 300, [{"x": 0, "y": 0}], "ft", "EPSG:3857"),
], ids=["get_crs", "clean_geometry", "make_geo_blocks"])
def test_the_filters_are_as_they_were(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        before = list(warnings.filters)
        call()
        assert warnings.filters == before
        with pytest.raises(UserWarning):
            warnings.warn("still heard")


def test_every_filter_is_set_inside_catch_warnings():
    """A filter set outside ``with warnings.catch_warnings():`` lasts for the rest of the session."""
    loose = []
    for path in Path(openavmkit.__file__).parent.rglob("*.py"):
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if re.match(r"\s*warnings\.(filterwarnings|simplefilter)\(", line):
                indent = len(line) - len(line.lstrip())
                above = next((x for x in reversed(lines[:i]) if x.strip() and not x.strip().startswith("#") and len(x) - len(x.lstrip()) < indent), "")
                if "catch_warnings" not in above:
                    loose.append(f"{path.name}:{i + 1}")
    assert not loose
