"""``pgraph.osm``: which way a car may drive, the projection, and the cache."""

import json

import numpy as np
import numpy.testing as nt
import pytest

from pgraph import osm


@pytest.mark.parametrize(
    "tags, direction",
    [
        ({"oneway": "yes"}, 1),
        ({"oneway": "-1"}, -1),
        ({"oneway": "no", "highway": "motorway"}, 0),
        ({"junction": "roundabout"}, 1),
        ({"highway": "motorway_link"}, 1),
        ({"highway": "residential"}, 0),
    ],
)
def test_direction(tags, direction):
    assert osm._direction(tags) == direction


def test_closed_ways_are_excluded():
    assert osm._open_to_cars({"highway": "residential"})
    assert not osm._open_to_cars({"access": "private"})
    assert not osm._open_to_cars({"motor_vehicle": "no"})


def test_projection_origin_is_zero():
    project = osm.local_projection(51.5, -0.12)

    nt.assert_allclose(project(51.5, -0.12), [0, 0], atol=1e-6)


def test_projection_is_in_metres():
    project = osm.local_projection(51.5, -0.12)

    # one degree of latitude is about 111.2 km, north is positive y
    dy = project(52.5, -0.12) - project(51.5, -0.12)
    nt.assert_allclose(dy, [0, 111_200], atol=500)
    # east is positive x: a degree of longitude is N cos(phi) radians, where N is
    # the radius of curvature of the WGS84 ellipsoid in the east-west direction
    phi = np.radians(51.5)
    N = 6378137.0 / np.sqrt(1 - 0.00669438 * np.sin(phi) ** 2)
    dx = project(51.5, 0.88)[0]
    nt.assert_allclose(dx, N * np.cos(phi) * np.radians(1.0), rtol=1e-4)


def test_projection_accepts_arrays():
    project = osm.local_projection(51.5, -0.12)

    assert project([51.5, 51.6], [-0.12, -0.1]).shape == (2, 2)


def test_fetch_roads_reads_and_writes_the_cache(tmp_path, monkeypatch):
    elements = [
        {"type": "node", "id": 1, "lat": 51.5, "lon": -0.1},
        {"type": "node", "id": 2, "lat": 51.6, "lon": -0.1},
        {"type": "node", "id": 3, "lat": 51.7, "lon": -0.1},  # not on a way
        {
            "type": "way",
            "id": 10,
            "nodes": [1, 2],
            "tags": {"highway": "residential", "name": "High St", "oneway": "yes"},
        },
        {"type": "way", "id": 11, "nodes": [2, 3], "tags": {"access": "private"}},
    ]
    calls = []
    monkeypatch.setattr(osm, "_post", lambda q: calls.append(q) or {"elements": elements})
    cache = tmp_path / "roads.json"

    data = osm.fetch_roads((51.4, -0.2, 51.8, 0.0), cache)

    assert data["ways"] == [["High St", 1, [1, 2]]]
    assert sorted(data["nodes"]) == ["1", "2"]
    assert json.loads(cache.read_text()) == data

    # the second call is from the cache, not the service, unless refreshed
    assert osm.fetch_roads((51.4, -0.2, 51.8, 0.0), cache) == data
    assert len(calls) == 1
    osm.fetch_roads((51.4, -0.2, 51.8, 0.0), cache, refresh=True)
    assert len(calls) == 2


def test_a_cache_for_a_different_box_is_fetched_again(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(osm, "_post", lambda q: calls.append(q) or {"elements": []})
    cache = tmp_path / "roads.json"

    osm.fetch_roads((51.4, -0.2, 51.8, 0.0), cache)
    osm.fetch_roads((51.4, -0.2, 51.8, 0.0), cache)  # same box, from the cache
    assert len(calls) == 1

    data = osm.fetch_roads((51.0, -0.2, 51.8, 0.0), cache)  # a new box
    assert len(calls) == 2
    assert data["bbox"] == [51.0, -0.2, 51.8, 0.0]
    assert json.loads(cache.read_text())["bbox"] == [51.0, -0.2, 51.8, 0.0]


def test_in_a_browser_only_a_matching_cache_can_be_used(tmp_path, monkeypatch):
    monkeypatch.setattr(osm, "_post", lambda q: {"elements": []})
    cache = tmp_path / "roads.json"
    osm.fetch_roads((51.4, -0.2, 51.8, 0.0), cache)

    monkeypatch.setattr(osm.sys, "platform", "emscripten")
    assert osm.fetch_roads((51.4, -0.2, 51.8, 0.0), cache)["ways"] == []
    with pytest.raises(RuntimeError, match="web browser"):
        osm.fetch_roads((51.0, -0.2, 51.8, 0.0), cache)
