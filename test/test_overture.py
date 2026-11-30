"""Unit tests for the Overture POI counts and land-use shares of each zone."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon, box

from activitygraphs.surveys.overture import Overture

UTM_CRS = "EPSG:32617"
ORIGIN_X, ORIGIN_Y = 630_000.0, 4_835_000.0


def rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    """Return the box from ``(x0, y0)`` to ``(x1, y1)`` in metres from a point in Toronto, in ``UTM_CRS``."""
    return box(ORIGIN_X + x0, ORIGIN_Y + y0, ORIGIN_X + x1, ORIGIN_Y + y1)


def point(x: float, y: float) -> Point:
    """Return the point ``(x, y)`` in metres from a point in Toronto, in ``UTM_CRS``."""
    return Point(ORIGIN_X + x, ORIGIN_Y + y)


def make_zones() -> gpd.GeoDataFrame:
    """Return two 100 m x 100 m zones side by side, ``a`` and ``b``."""
    return gpd.GeoDataFrame(
        {"loc_id": ["a", "b"], "population": [10.0, 20.0]},
        geometry=[rect(0, 0, 100, 100), rect(100, 0, 200, 100)],
        crs=UTM_CRS,
    )


def make_overture(land_use: list[tuple[str, object]], places: list[tuple[str, Point]]) -> Overture:
    land_use_gdf = gpd.GeoDataFrame(
        {"subtype": [subtype for subtype, _ in land_use]},
        geometry=[geometry for _, geometry in land_use],
        crs=UTM_CRS,
    )
    place_gdf = gpd.GeoDataFrame(
        {"taxonomy": [f"{{'hierarchy': ['{category}']}}" for category, _ in places]},
        geometry=[point for _, point in places],
        crs=UTM_CRS,
    )
    return Overture(land_use_gdf, place_gdf)


class TestAddLandUses:
    def test_the_area_of_a_zone_split_across_several_polygons_is_their_total_area(self):
        land_use = [
            ("residential", rect(0, 0, 50, 100)),
            ("residential", rect(50, 0, 75, 100)),
            ("residential", rect(75, 0, 100, 50)),
        ]
        overture = make_overture(land_use, [])

        areas = overture.add_land_uses(make_zones()).set_index("loc_id")["land_use_residential"]

        assert areas["a"] == pytest.approx(8_750.0)
        assert areas["b"] == pytest.approx(0.0, abs=1e-2)

    def test_overlapping_polygons_of_one_subtype_count_their_area_once(self):
        land_use = [("park", rect(0, 0, 60, 100)), ("park", rect(40, 0, 100, 100))]
        overture = make_overture(land_use, [])

        areas = overture.add_land_uses(make_zones()).set_index("loc_id")["land_use_park"]

        assert areas["a"] == pytest.approx(10_000.0)

    def test_leaves_the_other_columns_unfilled(self):
        zones = make_zones()
        zones.loc[1, "population"] = float("nan")
        overture = make_overture([("park", rect(0, 0, 50, 100))], [])

        enriched = overture.add_land_uses(zones).set_index("loc_id")

        assert pd.isna(enriched.loc["b", "population"])


class TestAddPoiCounts:
    def test_counts_the_places_of_each_category_in_each_zone(self):
        places = [("shop", point(10, 10)), ("shop", point(20, 20)), ("food", point(150, 50))]
        overture = make_overture([], places)

        enriched = overture.add_poi_counts(make_zones()).set_index("loc_id")

        assert enriched.loc["a", "poi_shop"] == 2
        assert enriched.loc["b", "poi_shop"] == 0
        assert enriched.loc["b", "poi_food"] == 1
