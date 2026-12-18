# Copyright 2017-2023 Lawrence Livermore National Security, LLC and other
# Hatchet Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: MIT

import json
import subprocess
import numpy as np

import pytest
import sys

from hatchet import GraphFrame
from hatchet.readers.caliper_reader import CaliperReader
from hatchet.readers.caliper_native_reader import CaliperNativeReader, _merge_function
from hatchet.util.executable import which
from pandas.api.types import is_string_dtype

caliperreader_avail = True
try:
    import caliperreader
except ImportError:
    caliperreader_avail = False

annotations = [
    "main",
    "LagrangeLeapFrog",
    "LagrangeElements",
    "ApplyMaterialPropertiesForElems",
    "EvalEOSForElems",
    "CalcEnergyForElems",
    "CalcPressureForElems",
    "CalcSoundSpeedForElems",
    "UpdateVolumesForElems",
    "CalcTimeConstraintsForElems",
    "CalcCourantConstraintForElems",
    "CalcHydroConstraintForElems",
    "TimeIncrement",
    "LagrangeNodal",
    "CalcForceForNodes",
    "CalcVolumeForceForElems",
    "IntegrateStressForElems",
    "CalcHourglassControlForElems",
    "CalcFBHourglassForceForElems",
    "CalcLagrangeElements",
    "CalcKinematicsForElems",
    "CalcQForElems",
    "CalcMonotonicQGradientsForElems",
    "CalcMonotonicQRegionForElems",
]


def test_graphframe(lulesh_caliper_json):
    """Sanity test a GraphFrame object with known data."""
    gf = GraphFrame.from_caliper(str(lulesh_caliper_json), node_ordering=False)

    assert len(gf.dataframe.groupby("name")) == 24

    for col in gf.dataframe.columns:
        if col in ("time (inc)", "time"):
            assert gf.dataframe[col].dtype == np.float64
        elif col in ("nid", "rank"):
            assert gf.dataframe[col].dtype == np.int64
        elif col in ("name", "node"):
            assert is_string_dtype(gf.dataframe[col].dtype)

    # TODO: add tests to confirm values in dataframe


def test_read_lulesh_json(lulesh_caliper_json):
    """Sanity check the Caliper reader by examining a known input."""
    reader = CaliperReader(str(lulesh_caliper_json), node_ordering=False)
    reader.read_json_sections()

    assert len(reader.json_data) == 192
    assert len(reader.json_cols) == 4
    assert len(reader.json_cols_mdata) == 4
    assert len(reader.json_nodes) == 24

    reader.create_graph()
    assert all(an in reader.idx_to_label.values() for an in annotations)


def test_calc_pi_json(calc_pi_caliper_json):
    """Sanity test a GraphFrame object with known data."""
    gf = GraphFrame.from_caliper(str(calc_pi_caliper_json), node_ordering=False)

    assert len(gf.dataframe.groupby("name")) == 100


@pytest.mark.skipif(not which("cali-query"), reason="needs cali-query to be in path")
def test_lulesh_cali(lulesh_caliper_cali):
    """Sanity check the Caliper reader ingesting a .cali file."""
    grouping_attribute = "function"
    default_metric = "sum(sum#time.duration),inclusive_sum(sum#time.duration)"
    query = "select function,%s group by %s format json-split" % (
        default_metric,
        grouping_attribute,
    )

    gf = GraphFrame.from_caliper(str(lulesh_caliper_cali), query, node_ordering=False)

    assert len(gf.dataframe.groupby("name")) == 18


@pytest.mark.skipif(not which("cali-query"), reason="needs cali-query to be in path")
def test_lulesh_json_stream(lulesh_caliper_cali):
    """Sanity check the Caliper reader ingesting a JSON string literal."""
    cali_query = which("cali-query")
    grouping_attribute = "function"
    default_metric = "sum(sum#time.duration),inclusive_sum(sum#time.duration)"
    query = "select function,%s group by %s format json-split" % (
        default_metric,
        grouping_attribute,
    )

    cali_json = subprocess.Popen(
        [cali_query, "-q", query, lulesh_caliper_cali], stdout=subprocess.PIPE
    )

    gf = GraphFrame.from_caliper(cali_json.stdout, node_ordering=False)

    assert len(gf.dataframe.groupby("name")) == 18


# Query used by the from_caliper documentation examples. It must work for
# files recorded with any Caliper version (see issue #161).
docs_cali_query = (
    "let sum#time.duration=scale(sum#time.duration.ns,1e-9) "
    "select path,"
    "sum(sum#time.duration) as time,"
    'inclusive_sum(sum#time.duration) as "time (inc)",'
    'min(aggregate.slot) as "Node order" '
    "group by path format json-split"
)


def names_in_order(gf):
    """Node names in the order in which hatchet traverses (and prints) them."""
    return [node.frame["name"] for node in gf.graph.traverse()]


def test_from_caliper_without_node_order_column(lulesh_caliper_json):
    """With the default node_ordering=True, data without a "Node order" column
    falls back to the default ordering with a warning instead of failing."""
    with pytest.warns(UserWarning, match="Node order"):
        gf = GraphFrame.from_caliper(str(lulesh_caliper_json))
    expected = GraphFrame.from_caliper(str(lulesh_caliper_json), node_ordering=False)

    assert gf.graph.node_ordering is False
    assert names_in_order(gf) == names_in_order(expected)
    assert gf.dataframe["time"].tolist() == expected.dataframe["time"].tolist()


def test_from_caliper_node_order_column_position(caliper_ordered_json, tmpdir):
    """The "Node order" column is found by name, wherever cali-query puts it,
    and does not rely on the rows being in node order."""
    expected = GraphFrame.from_caliper(str(caliper_ordered_json))

    with open(str(caliper_ordered_json)) as f:
        data = json.load(f)
    # put a metric first and "Node order" last, and reverse the rows
    perm = [
        data["columns"].index(col) for col in ("time", "path", "mpi.rank", "Node order")
    ]
    for key in ("columns", "column_metadata"):
        data[key] = [data[key][i] for i in perm]
    data["data"] = [[row[i] for i in perm] for row in reversed(data["data"])]

    moved = tmpdir.join("node-order-last.json")
    moved.write(json.dumps(data))
    gf = GraphFrame.from_caliper(str(moved))

    assert gf.graph.node_ordering is True
    assert names_in_order(gf) == names_in_order(expected)
    assert (
        gf.dataframe[["name", "time"]].values.tolist()
        == expected.dataframe[["name", "time"]].values.tolist()
    )
    assert "Node order" not in gf.dataframe.columns
    assert "Node order" not in gf.exc_metrics + gf.inc_metrics


def test_from_caliper_no_hierarchy_column(tmpdir):
    """Data without a hierarchy column raises a ValueError (no sys.exit)."""
    # what cali-query returns for "group by function" on files recorded with
    # Caliper >= 2.10, where function annotations are recorded as "region"
    no_path = tmpdir.join("no-hierarchy.json")
    no_path.write(
        json.dumps(
            {
                "data": [[None]],
                "columns": ["sum#sum#time.duration"],
                "column_metadata": [{"is_value": True}],
                "nodes": [],
            }
        )
    )

    with pytest.raises(ValueError, match="group by 'path'"):
        GraphFrame.from_caliper(str(no_path))


@pytest.mark.skipif(not which("cali-query"), reason="needs cali-query to be in path")
def test_from_caliper_docs_query_old_caliper(lulesh_caliper_cali):
    """The documented query works on a file recorded with Caliper < 2.10."""
    with pytest.warns(UserWarning, match="Node order"):
        gf = GraphFrame.from_caliper(str(lulesh_caliper_cali), docs_cali_query)

    # "group by path" also includes the lulesh.cycle loop region
    assert len(gf.graph) == 19
    assert "lulesh.cycle" in gf.dataframe["name"].values
    assert gf.exc_metrics == ["time"]
    assert gf.inc_metrics == ["time (inc)"]


@pytest.mark.skipif(not which("cali-query"), reason="needs cali-query to be in path")
def test_from_caliper_query_region_annotations(caliper_ordered_cali):
    """Query a file recorded with Caliper >= 2.10, which records functions as
    "region" and the node order as aggregate.slot."""
    old_query = (
        "select function,sum(sum#inclusive#sum#time.duration) "
        "group by function format json-split"
    )
    with pytest.raises(ValueError, match="No hierarchy column"):
        GraphFrame.from_caliper(str(caliper_ordered_cali), old_query)

    query = (
        "select path,"
        'sum(sum#inclusive#sum#time.duration) as "time (inc)",'
        'min(min#min#aggregate.slot) as "Node order" '
        "group by path format json-split"
    )
    gf = GraphFrame.from_caliper(str(caliper_ordered_cali), query)

    assert gf.graph.node_ordering is True
    assert names_in_order(gf) == [
        "main",
        "lulesh.cycle",
        "TimeIncrement",
        "LagrangeLeapFrog",
        "LagrangeNodal",
        "CalcForceForNodes",
        "CalcVolumeForceForElems",
        "IntegrateStressForElems",
        "CalcHourglassControlForElems",
        "CalcFBHourglassForceForElems",
        "LagrangeElements",
        "CalcLagrangeElements",
        "CalcKinematicsForElems",
        "CalcQForElems",
        "CalcMonotonicQForElems",
        "ApplyMaterialPropertiesForElems",
        "EvalEOSForElems",
        "CalcEnergyForElems",
        "CalcTimeConstraintsForElems",
    ]


@pytest.mark.skipif(sys.version_info > (3, 8), reason="Temporarily allow this to fail.")
def test_filter_squash_unify_caliper_data(lulesh_caliper_json):
    """Sanity test a GraphFrame object with known data."""
    gf1 = GraphFrame.from_caliper(str(lulesh_caliper_json), node_ordering=False)
    gf2 = GraphFrame.from_caliper(str(lulesh_caliper_json), node_ordering=False)

    assert gf1.graph is not gf2.graph

    gf1_index_names = gf1.dataframe.index.names
    gf2_index_names = gf2.dataframe.index.names

    gf1.dataframe.reset_index(inplace=True)
    gf2.dataframe.reset_index(inplace=True)

    # indexes are the same since we are reading in the same dataset
    assert all(gf1.dataframe["node"] == gf2.dataframe["node"])

    gf1.dataframe.set_index(gf1_index_names, inplace=True)
    gf2.dataframe.set_index(gf2_index_names, inplace=True)

    squash_gf1 = gf1.filter(lambda x: x["name"].startswith("Calc"))
    squash_gf2 = gf2.filter(lambda x: x["name"].startswith("Calc"))

    squash_gf1.unify(squash_gf2)

    assert squash_gf1.graph is squash_gf2.graph

    squash_gf1.dataframe.reset_index(inplace=True)
    squash_gf2.dataframe.reset_index(inplace=True)

    # Indexes should still be the same after unify. Sort indexes before comparing.
    assert all(squash_gf1.dataframe["node"] == squash_gf2.dataframe["node"])

    squash_gf1.dataframe.set_index(gf1_index_names, inplace=True)
    squash_gf2.dataframe.set_index(gf2_index_names, inplace=True)


def test_tree(monkeypatch, lulesh_caliper_json):
    """Sanity test a GraphFrame object with known data."""
    monkeypatch.setattr("sys.stdout.isatty", (lambda: False))
    gf = GraphFrame.from_caliper(str(lulesh_caliper_json), node_ordering=False)
    output = gf.tree(metric_column="time")

    assert "121489.000 main" in output
    assert "663.000 LagrangeElements" in output
    assert "21493.000 CalcTimeConstraintsForElems" in output

    output = gf.tree(metric_column="time (inc)")

    assert "662712.000 EvalEOSForElems" in output
    assert "2895319.000 LagrangeNodal" in output


def test_graphframe_to_literal(lulesh_caliper_json):
    """Sanity test a GraphFrame object with known data."""
    gf = GraphFrame.from_caliper(str(lulesh_caliper_json), node_ordering=False)
    graph_literal = gf.to_literal()

    gf2 = GraphFrame.from_literal(graph_literal)

    assert len(gf.graph) == len(gf2.graph)


def test_graphframe_native_lulesh_from_file(lulesh_caliper_cali):
    """Sanity check the native Caliper reader by examining a known input."""

    gf = GraphFrame.from_caliperreader(str(lulesh_caliper_cali))

    assert len(gf.dataframe.groupby("name")) == 19
    assert "cali.caliper.version" in gf.metadata.keys()

    for col in gf.dataframe.columns:
        if col in ("time (inc)", "time"):
            assert gf.dataframe[col].dtype == np.float64
        elif col in ("nid", "rank"):
            assert gf.dataframe[col].dtype == np.float64
        elif col in ("name", "node"):
            assert is_string_dtype(gf.dataframe[col].dtype)

    assert type(gf.metadata["cali.channel"]) == str
    assert type(gf.metadata["cali.caliper.version"]) == str


@pytest.mark.skipif(
    not caliperreader_avail, reason="needs caliper-reader package to be loaded"
)
def test_graphframe_native_lulesh_from_caliperreader(lulesh_caliper_cali):
    """Sanity check the native Caliper reader by examining a known input."""
    r = caliperreader.CaliperReader()
    r.read(lulesh_caliper_cali)

    gf = GraphFrame.from_caliperreader(r)

    assert len(gf.dataframe.groupby("name")) == 19
    assert "cali.caliper.version" in gf.metadata.keys()
    assert type(gf.metadata["cali.caliper.version"]) == str

    for col in gf.dataframe.columns:
        if col in ("time (inc)", "time"):
            assert gf.dataframe[col].dtype == np.float64
        elif col in ("nid", "rank"):
            assert gf.dataframe[col].dtype == np.float64
        elif col in ("name", "node"):
            assert is_string_dtype(gf.dataframe[col].dtype)


def test_graphframe_native_lulesh_from_file_node_order(caliper_ordered_cali):
    """Check the order of output from the native Caliper reader by examining a known input with node order column."""

    gf = GraphFrame.from_caliperreader(str(caliper_ordered_cali))

    assert len(gf.dataframe.groupby("name")) == 19
    assert "cali.caliper.version" in gf.metadata.keys()
    assert type(gf.metadata["cali.channel"]) == str
    assert type(gf.metadata["cali.caliper.version"]) == str
    assert "Node order" not in gf.dataframe.columns

    expected_order = [
        "main",
        "lulesh.cycle",
        "TimeIncrement",
        "LagrangeLeapFrog",
        "LagrangeNodal",
        "CalcForceForNodes",
        "CalcVolumeForceForElems",
        "IntegrateStressForElems",
        "CalcHourglassControlForElems",
        "CalcFBHourglassForceForElems",
        "LagrangeElements",
        "CalcLagrangeElements",
        "CalcKinematicsForElems",
        "CalcQForElems",
        "CalcMonotonicQForElems",
        "ApplyMaterialPropertiesForElems",
        "EvalEOSForElems",
        "CalcEnergyForElems",
        "CalcTimeConstraintsForElems",
    ]

    expected_data_order = [
        1.250952,
        1.229935,
        0.000085,
        1.229702,
        0.604766,
        0.566399,
        0.561237,
        0.161196,
        0.395344,
        0.239849,
        0.614079,
        0.175102,
        0.168127,
        0.136318,
        0.038575,
        0.299062,
        0.293046,
        0.190395,
        0.010707,
    ]

    for i in range(0, gf.dataframe.shape[0]):
        # check if the rows are in the expected order
        node_name = gf.dataframe.iloc[i]["name"]
        assert node_name == expected_order[i]
        node_data = gf.dataframe.iloc[i]["Total time"]
        assert node_data == expected_data_order[i]

    # check the tree ordering is correct as well
    gf.dataframe["hnid"] = [
        node._hatchet_nid for node in gf.graph.node_order_traverse()
    ]
    output = gf.tree(metric_column="hnid", render_header=False, precision=3)
    for i in gf.dataframe["hnid"].tolist():
        location = output.find(str(i) + ".000")
        assert location != -1
        output = output[location:]


@pytest.mark.skipif(
    not caliperreader_avail, reason="needs caliper-reader package to be loaded"
)
def test_graphframe_native_lulesh_from_caliperreader_node_order(caliper_ordered_cali):
    """Check the order of output from the native Caliper reader by examining a known input with node order column."""
    r = caliperreader.CaliperReader()
    r.read(caliper_ordered_cali)

    gf = GraphFrame.from_caliperreader(r)

    assert len(gf.dataframe.groupby("name")) == 19
    assert "cali.caliper.version" in gf.metadata.keys()
    assert type(gf.metadata["cali.caliper.version"]) == str
    assert "Node order" not in gf.dataframe.columns

    expected_order = [
        "main",
        "lulesh.cycle",
        "TimeIncrement",
        "LagrangeLeapFrog",
        "LagrangeNodal",
        "CalcForceForNodes",
        "CalcVolumeForceForElems",
        "IntegrateStressForElems",
        "CalcHourglassControlForElems",
        "CalcFBHourglassForceForElems",
        "LagrangeElements",
        "CalcLagrangeElements",
        "CalcKinematicsForElems",
        "CalcQForElems",
        "CalcMonotonicQForElems",
        "ApplyMaterialPropertiesForElems",
        "EvalEOSForElems",
        "CalcEnergyForElems",
        "CalcTimeConstraintsForElems",
    ]

    expected_data_order = [
        1.250952,
        1.229935,
        0.000085,
        1.229702,
        0.604766,
        0.566399,
        0.561237,
        0.161196,
        0.395344,
        0.239849,
        0.614079,
        0.175102,
        0.168127,
        0.136318,
        0.038575,
        0.299062,
        0.293046,
        0.190395,
        0.010707,
    ]

    for i in range(0, gf.dataframe.shape[0]):
        # check if the rows are in the expected order
        node_name = gf.dataframe.iloc[i]["name"]
        assert node_name == expected_order[i]
        node_data = gf.dataframe.iloc[i]["Total time"]
        assert node_data == expected_data_order[i]

    # check the tree ordering is correct as well
    gf.dataframe["hnid"] = [
        node._hatchet_nid for node in gf.graph.node_order_traverse()
    ]
    output = gf.tree(metric_column="hnid", render_header=False, precision=3)
    for i in gf.dataframe["hnid"].tolist():
        location = output.find(str(i) + ".000")
        assert location != -1
        output = output[location:]


def test_graphframe_lulesh_from_json_node_order(caliper_ordered_json):
    """Check the order of output from the Caliper reader by examining a known json with node order column."""

    gf = GraphFrame.from_caliper(str(caliper_ordered_json))

    assert len(gf.dataframe.groupby("name")) == 19
    assert "cali.caliper.version" in gf.metadata.keys()
    assert type(gf.metadata["cali.channel"]) == str
    assert type(gf.metadata["cali.caliper.version"]) == str
    assert "Node order" not in gf.dataframe.columns

    expected_order = [
        "main",
        "lulesh.cycle",
        "TimeIncrement",
        "LagrangeLeapFrog",
        "LagrangeNodal",
        "CalcForceForNodes",
        "CalcVolumeForceForElems",
        "IntegrateStressForElems",
        "CalcHourglassControlForElems",
        "CalcFBHourglassForceForElems",
        "LagrangeElements",
        "CalcLagrangeElements",
        "CalcKinematicsForElems",
        "CalcQForElems",
        "CalcMonotonicQForElems",
        "ApplyMaterialPropertiesForElems",
        "EvalEOSForElems",
        "CalcEnergyForElems",
        "CalcTimeConstraintsForElems",
    ]

    # check the total time metric to make sure the values are synced with the correct node
    expected_data_order = [
        0.018887,
        0.000154,
        0.000100,
        0.000159,
        0.038220,
        0.005107,
        0.004684,
        0.161500,
        0.163350,
        0.239820,
        0.003603,
        0.007004,
        0.168298,
        0.097482,
        0.038570,
        0.006099,
        0.102499,
        0.190896,
        0.010730,
    ]

    for i in range(0, gf.dataframe.shape[0]):
        # check if the rows are in the expected order
        node_name = gf.dataframe.iloc[i]["name"]
        assert node_name == expected_order[i]
        node_time = gf.dataframe.iloc[i]["time"]
        assert node_time == expected_data_order[i]

    # check the tree ordering is correct as well
    gf.dataframe["hnid"] = [
        node._hatchet_nid for node in gf.graph.node_order_traverse()
    ]
    output = gf.tree(metric_column="hnid", render_header=False, precision=3)
    for i in gf.dataframe["hnid"].tolist():
        location = output.find(str(i) + ".000")
        assert location != -1
        output = output[location:]


def test_graphframe_native_lulesh_from_duplicate_node_order(caliper_ordered_dup):
    """Check the order of output from the native Caliper reader by examining a known input with node order column."""

    gf = GraphFrame.from_caliperreader(str(caliper_ordered_dup))

    assert len(gf.dataframe.groupby("name")) == 19
    assert "cali.caliper.version" in gf.metadata.keys()
    assert type(gf.metadata["cali.channel"]) == str
    assert type(gf.metadata["cali.caliper.version"]) == str
    assert "Node order" not in gf.dataframe.columns

    expected_order = [
        "main",
        "lulesh.cycle",
        "TimeIncrement",
        "LagrangeLeapFrog",
        "LagrangeNodal",
        "CalcForceForNodes",
        "CalcVolumeForceForElems",
        "IntegrateStressForElems",
        "CalcHourglassControlForElems",
        "CalcFBHourglassForceForElems",
        "LagrangeElements",
        "CalcLagrangeElements",
        "CalcKinematicsForElems",
        "CalcQForElems",
        "CalcMonotonicQForElems",
        "ApplyMaterialPropertiesForElems",
        "EvalEOSForElems",
        "CalcEnergyForElems",
        "CalcTimeConstraintsForElems",
    ]

    expected_data_order = [
        1.250952,
        1.229935,
        0.000085,
        1.229702,
        0.604766,
        0.566399,
        0.561237,
        0.161196,
        0.395344,
        0.239849,
        0.614079,
        0.175102,
        0.168127,
        0.136318,
        0.038575,
        0.299062,
        0.293046,
        0.190395,
        0.010707,
    ]

    for i in range(0, gf.dataframe.shape[0]):
        # check if the rows are in the expected order
        node_name = gf.dataframe.iloc[i]["name"]
        assert node_name == expected_order[i]
        node_data = gf.dataframe.iloc[i]["Total time"]
        assert node_data == expected_data_order[i]

    # check the tree ordering is correct as well
    gf.dataframe["hnid"] = [
        node._hatchet_nid for node in gf.graph.node_order_traverse()
    ]
    output = gf.tree(metric_column="hnid", render_header=False, precision=3)
    for i in gf.dataframe["hnid"].tolist():
        location = output.find(str(i) + ".000")
        assert location != -1
        output = output[location:]


def test_graphframe_lulesh_from_duplicate_json_node_order(caliper_ordered_json_dup):
    """Check the order of output from the Caliper reader by examining a known json with node order column."""

    gf = GraphFrame.from_caliper(str(caliper_ordered_json_dup))

    assert len(gf.dataframe.groupby("name")) == 19
    assert "cali.caliper.version" in gf.metadata.keys()
    assert type(gf.metadata["cali.channel"]) == str
    assert type(gf.metadata["cali.caliper.version"]) == str
    assert "Node order" not in gf.dataframe.columns

    expected_order = [
        "main",
        "lulesh.cycle",
        "TimeIncrement",
        "LagrangeLeapFrog",
        "LagrangeNodal",
        "CalcForceForNodes",
        "CalcVolumeForceForElems",
        "IntegrateStressForElems",
        "CalcHourglassControlForElems",
        "CalcFBHourglassForceForElems",
        "LagrangeElements",
        "CalcLagrangeElements",
        "CalcKinematicsForElems",
        "CalcQForElems",
        "CalcMonotonicQForElems",
        "ApplyMaterialPropertiesForElems",
        "EvalEOSForElems",
        "CalcEnergyForElems",
        "CalcTimeConstraintsForElems",
    ]

    # check the total time metric to make sure the values are synced with the correct node
    expected_data_order = [
        0.018887,
        0.000154,
        0.000100,
        0.000159,
        0.038220,
        0.005107,
        0.004684,
        0.161500,
        0.163350,
        0.239820,
        0.003603,
        0.007004,
        0.168298,
        0.097482,
        0.038570,
        0.006099,
        0.102499,
        0.190896,
        0.010730,
    ]

    for i in range(0, gf.dataframe.shape[0]):
        # check if the rows are in the expected order
        node_name = gf.dataframe.iloc[i]["name"]
        assert node_name == expected_order[i]
        node_time = gf.dataframe.iloc[i]["time"]
        assert node_time == expected_data_order[i]

    # check the tree ordering is correct as well
    gf.dataframe["hnid"] = [
        node._hatchet_nid for node in gf.graph.node_order_traverse()
    ]
    output = gf.tree(metric_column="hnid", render_header=False, precision=3)
    for i in gf.dataframe["hnid"].tolist():
        location = output.find(str(i) + ".000")
        assert location != -1
        output = output[location:]


def test_graphframe_native_lulesh_from_file_node_order_mpi(caliper_ordered_cali_mpi):
    """Check the order of output from the native Caliper reader by examining a known input with node order column."""

    gf = GraphFrame.from_caliperreader(str(caliper_ordered_cali_mpi))

    assert len(gf.dataframe.groupby("name")) == 26
    assert "cali.caliper.version" in gf.metadata.keys()
    assert type(gf.metadata["cali.channel"]) == str
    assert type(gf.metadata["cali.caliper.version"]) == str
    assert "Node order" not in gf.dataframe.columns

    expected_order = [
        "main",
        "MPI_Barrier",
        "lulesh.cycle",
        "TimeIncrement",
        "MPI_Allreduce",
        "LagrangeLeapFrog",
        "LagrangeNodal",
        "CalcForceForNodes",
        "CalcVolumeForceForElems",
        "IntegrateStressForElems",
        "CalcHourglassControlForElems",
        "CalcFBHourglassForceForElems",
        "LagrangeElements",
        "CalcLagrangeElements",
        "CalcKinematicsForElems",
        "CalcQForElems",
        "CalcMonotonicQForElems",
        "ApplyMaterialPropertiesForElems",
        "EvalEOSForElems",
        "CalcEnergyForElems",
        "CalcTimeConstraintsForElems",
        "MPI_Reduce",
        "MPI_Finalize",
        "MPI_Initialized",
        "MPI_Finalized",
        "MPI_Comm_dup",
    ]

    expected_data_order = [
        1.264876,
        0.000025,
        1.245757,
        0.000170,
        0.000087,
        1.245438,
        0.607194,
        0.568202,
        0.563011,
        0.161496,
        0.396797,
        0.240649,
        0.627072,
        0.175473,
        0.168321,
        0.136137,
        0.039200,
        0.311724,
        0.305564,
        0.199211,
        0.011015,
        0.000029,
        0.000024,
        0.000007,
        0.000005,
        0.000017,
    ]

    for i in range(0, gf.dataframe.shape[0]):
        # check if the rows are in the expected order
        node_name = gf.dataframe.iloc[i]["name"]
        assert node_name == expected_order[i]
        node_data = gf.dataframe.iloc[i]["Total time"]
        assert node_data == expected_data_order[i]

    # check the tree ordering is correct as well
    gf.dataframe["hnid"] = [
        node._hatchet_nid for node in gf.graph.node_order_traverse()
    ]
    output = gf.tree(metric_column="hnid", render_header=False, precision=3)
    for i in gf.dataframe["hnid"].tolist():
        location = output.find(str(i) + ".000")
        assert location != -1
        output = output[location:]


@pytest.mark.skipif(
    not caliperreader_avail, reason="needs caliper-reader package to be loaded"
)
def test_graphframe_native_lulesh_from_caliperreader_node_order_mpi(
    caliper_ordered_cali_mpi,
):
    """Check the order of output from the native Caliper reader by examining a known input with node order column."""
    r = caliperreader.CaliperReader()
    r.read(caliper_ordered_cali_mpi)

    gf = GraphFrame.from_caliperreader(r)

    assert len(gf.dataframe.groupby("name")) == 26
    assert "cali.caliper.version" in gf.metadata.keys()
    assert type(gf.metadata["cali.caliper.version"]) == str
    assert "Node order" not in gf.dataframe.columns

    expected_order = [
        "main",
        "MPI_Barrier",
        "lulesh.cycle",
        "TimeIncrement",
        "MPI_Allreduce",
        "LagrangeLeapFrog",
        "LagrangeNodal",
        "CalcForceForNodes",
        "CalcVolumeForceForElems",
        "IntegrateStressForElems",
        "CalcHourglassControlForElems",
        "CalcFBHourglassForceForElems",
        "LagrangeElements",
        "CalcLagrangeElements",
        "CalcKinematicsForElems",
        "CalcQForElems",
        "CalcMonotonicQForElems",
        "ApplyMaterialPropertiesForElems",
        "EvalEOSForElems",
        "CalcEnergyForElems",
        "CalcTimeConstraintsForElems",
        "MPI_Reduce",
        "MPI_Finalize",
        "MPI_Initialized",
        "MPI_Finalized",
        "MPI_Comm_dup",
    ]

    # check the total time metric to make sure the values are synced with the correct node
    expected_data_order = [
        1.264876,
        0.000025,
        1.245757,
        0.000170,
        0.000087,
        1.245438,
        0.607194,
        0.568202,
        0.563011,
        0.161496,
        0.396797,
        0.240649,
        0.627072,
        0.175473,
        0.168321,
        0.136137,
        0.039200,
        0.311724,
        0.305564,
        0.199211,
        0.011015,
        0.000029,
        0.000024,
        0.000007,
        0.000005,
        0.000017,
    ]

    for i in range(0, gf.dataframe.shape[0]):
        # check if the rows are in the expected order
        node_name = gf.dataframe.iloc[i]["name"]
        assert node_name == expected_order[i]
        node_data = gf.dataframe.iloc[i]["Total time"]
        assert node_data == expected_data_order[i]

    # check the tree ordering is correct as well
    gf.dataframe["hnid"] = [
        node._hatchet_nid for node in gf.graph.node_order_traverse()
    ]
    output = gf.tree(metric_column="hnid", render_header=False, precision=3)
    for i in gf.dataframe["hnid"].tolist():
        location = output.find(str(i) + ".000")
        assert location != -1
        output = output[location:]


def test_graphframe_squash_file_node_order(caliper_ordered_cali):
    """Check the order of output from the native Caliper reader by examining a known input with node order column."""

    gf = GraphFrame.from_caliperreader(str(caliper_ordered_cali))

    assert len(gf.dataframe.groupby("name")) == 19
    assert "Node order" not in gf.dataframe.columns

    filtered_gf = gf.filter(lambda x: x["nid"] > 10)
    assert len(filtered_gf.dataframe.groupby("name")) == 9

    expected_order = [
        "LagrangeElements",
        "CalcLagrangeElements",
        "CalcKinematicsForElems",
        "CalcQForElems",
        "CalcMonotonicQForElems",
        "ApplyMaterialPropertiesForElems",
        "EvalEOSForElems",
        "CalcEnergyForElems",
        "CalcTimeConstraintsForElems",
    ]

    expected_data_order = [
        0.614079,
        0.175102,
        0.168127,
        0.136318,
        0.038575,
        0.299062,
        0.293046,
        0.190395,
        0.010707,
    ]

    for i in range(0, filtered_gf.dataframe.shape[0]):
        # check if the rows are in the expected order
        node_name = filtered_gf.dataframe.iloc[i]["name"]
        assert node_name == expected_order[i]
        node_data = filtered_gf.dataframe.iloc[i]["Total time"]
        assert node_data == expected_data_order[i]

    # check the tree ordering is correct as well
    output = filtered_gf.tree(metric_column="nid")
    for i in range(10, 19):
        location = output.find(str(i))
        assert location != 0
        output = output[location:]


def test_inclusive_time_calculation(lulesh_caliper_json):
    """Validate update_inclusive_columns() on known dataset containing per-rank data."""
    gf = GraphFrame.from_caliper(str(lulesh_caliper_json), node_ordering=False)

    # save original time (inc) column for correctness check
    gf.dataframe["orig_inc_time"] = gf.dataframe["time (inc)"]

    # remove original time (inc) column since it will be generated by update_inclusive_columns()
    del gf.dataframe["time (inc)"]

    gf.update_inclusive_columns()
    assert all(
        gf.dataframe["time (inc)"].values == gf.dataframe["orig_inc_time"].values
    )


def test_inclusive_time_calculation_multi_rank(caliper_multi_rank):
    """Validate update_inclusive_columns() on a native multi-rank profile.

    This used to raise an AttributeError, see
    https://github.com/LLNL/hatchet/issues/106.
    """
    gf = GraphFrame.from_caliperreader(caliper_multi_rank)
    gf.update_inclusive_columns()

    # the inclusive time of a (node, rank) is the exclusive time of all the
    # rows of all the nodes in its subgraph (each counted once) for that rank
    df = gf.dataframe.reset_index()
    nids = df["node"].map(lambda n: n._hatchet_nid)
    for node in gf.graph.traverse():
        subgraph = nids.isin([n._hatchet_nid for n in node.traverse()])
        expected = df[subgraph].groupby("rank")["time"].sum(min_count=1)
        actual = df[nids == node._hatchet_nid]
        assert np.allclose(
            actual["time (inc)"], expected.reindex(actual["rank"]), equal_nan=True
        )


def test_sw4_cuda_from_caliperreader(sw4_caliper_cuda_activity_profile_cali):
    gf = GraphFrame.from_caliperreader(sw4_caliper_cuda_activity_profile_cali)

    assert len(gf.graph) == 549
    assert all(
        metric in gf.dataframe.columns for metric in gf.exc_metrics + gf.inc_metrics
    )

    for col in gf.dataframe.columns:
        if col in ("#scale#cupti.activity.duration", "#scale#sum#cupti.host.duration"):
            assert gf.dataframe[col].dtype == np.float64
        elif col in "rank":
            assert gf.dataframe[col].dtype == np.int64
        elif col in "name":
            assert is_string_dtype(gf.dataframe[col].dtype)

    for col in gf.exc_metrics + gf.inc_metrics:
        assert col in gf.dataframe.columns

    assert type(gf.metadata["mpi.world.size"]) == int
    assert type(gf.metadata["cali.caliper.version"]) == str
    assert type(gf.metadata["cali.channel"]) == str


def test_sw4_cuda_summary_from_caliperreader(
    sw4_caliper_cuda_activity_profile_summary_cali,
):
    gf = GraphFrame.from_caliperreader(sw4_caliper_cuda_activity_profile_summary_cali)

    assert len(gf.graph) == 393
    assert all(
        metric in gf.dataframe.columns for metric in gf.exc_metrics + gf.inc_metrics
    )

    for col in gf.exc_metrics + gf.inc_metrics:
        assert col in gf.dataframe.columns

    assert type(gf.metadata["mpi.world.size"]) == int
    assert type(gf.metadata["cali.caliper.version"]) == str
    assert type(gf.metadata["cali.channel"]) == str


class _FakeCaliperAttribute:
    def __init__(self, attr_type, is_value=False, alias=None):
        self._attr_type = attr_type
        self._is_value = is_value
        self._alias = alias

    def attribute_type(self):
        return self._attr_type

    def is_value(self):
        return self._is_value

    def get(self, key):
        if key == "attribute.alias":
            return self._alias
        return None


class _FakeCaliperReader:
    def __init__(self, records, attributes):
        self.records = records
        self.globals = {}
        self._attributes = attributes

    def attribute(self, name):
        return self._attributes[name]


def test_rocm_kernel_records_merge_on_single_kernel_node():
    kernel_name = "void RAJA::launch..."
    fake_reader = _FakeCaliperReader(
        records=[
            {
                "path": ["hipLaunchKernel", "|-"],
                "rocm.activity": "KERNEL_DISPATCH_COMPLETE",
                "rocm.kernel.name": kernel_name,
                "time.duration": 5.0,
            },
            {
                "path": ["hipLaunchKernel", "|-"],
                "rocm.kernel.name": kernel_name,
                "SQ_INSTS": 42.0,
            },
            {
                "path": ["hipLaunchKernel", "|-"],
                "MaxPerfectLoopDimensions": 2,
            },
        ],
        attributes={
            "path": _FakeCaliperAttribute("string"),
            "rocm.activity": _FakeCaliperAttribute("string"),
            "rocm.kernel.name": _FakeCaliperAttribute("string"),
            "time.duration": _FakeCaliperAttribute("double", is_value=True),
            "SQ_INSTS": _FakeCaliperAttribute("double", is_value=True),
            "MaxPerfectLoopDimensions": _FakeCaliperAttribute("int", is_value=True),
        },
    )

    gf = CaliperNativeReader(
        fake_reader, native=True, string_attributes=[], node_ordering=False
    ).read()

    df = gf.dataframe.reset_index()

    kernel_rows = df[df["name"] == kernel_name]
    assert len(kernel_rows) == 1
    assert kernel_rows.iloc[0]["SQ_INSTS"] == 42.0
    assert kernel_rows.iloc[0]["MaxPerfectLoopDimensions"] == 2
    assert kernel_rows.iloc[0]["time.duration"] == 5.0

    # The "|-" placeholder from the record path is kept as the kernel's parent
    # (hipLaunchKernel -> |- -> kernel), and the kernel's metrics stay on the
    # kernel node instead of being aggregated into its parents.
    assert len(df) == 3
    kernel_node = kernel_rows.iloc[0]["node"]
    assert [p.frame["name"] for p in kernel_node.parents] == ["|-"]
    placeholder = kernel_node.parents[0]
    assert [p.frame["name"] for p in placeholder.parents] == ["hipLaunchKernel"]
    parent_rows = df[df["name"] != kernel_name]
    metrics = ["time.duration", "SQ_INSTS", "MaxPerfectLoopDimensions"]
    assert (parent_rows[metrics] == 0).to_numpy().all()


def test_rocm_kernel_records_merge_with_mpi_rank():
    """The kernel dispatch and counter records of a kernel give a single row per
    rank when the records carry mpi.rank, as in an rocm-activity-profile with
    rocm.counters from an MPI run (see LLNL/thicket#277).
    """
    kernel_name = "void RAJA::launch..."
    records = []
    for rank in (0, 1):
        records += [
            {
                "path": ["main", "hipLaunchKernel"],
                "mpi.rank": rank,
                "time": 1.0 + rank,
            },
            {
                "path": ["main", "hipLaunchKernel"],
                "rocm.activity": "KERNEL_DISPATCH_COMPLETE",
                "rocm.kernel.name": kernel_name,
                "mpi.rank": rank,
                "time (gpu)": 5.0 + rank,
            },
            {
                "path": ["main", "hipLaunchKernel"],
                "rocm.kernel.name": kernel_name,
                "mpi.rank": rank,
                "SQ_INSTS": 42.0 + rank,
            },
        ]
    fake_reader = _FakeCaliperReader(
        records=records,
        attributes={
            "path": _FakeCaliperAttribute("string"),
            "rocm.activity": _FakeCaliperAttribute("string"),
            "rocm.kernel.name": _FakeCaliperAttribute("string"),
            "mpi.rank": _FakeCaliperAttribute("int", is_value=True),
            "time": _FakeCaliperAttribute("double", is_value=True),
            "time (gpu)": _FakeCaliperAttribute("double", is_value=True),
            "SQ_INSTS": _FakeCaliperAttribute("double", is_value=True),
        },
    )

    gf = CaliperNativeReader(
        fake_reader, native=True, string_attributes=[], node_ordering=False
    ).read()

    assert gf.dataframe.index.names == ["node", "rank"]
    assert gf.dataframe.index.is_unique

    df = gf.dataframe.reset_index()

    kernel_rows = df[df["name"] == kernel_name].sort_values("rank")
    assert kernel_rows["rank"].tolist() == [0, 1]
    assert kernel_rows["time (gpu)"].tolist() == [5.0, 6.0]
    assert kernel_rows["SQ_INSTS"].tolist() == [42.0, 43.0]

    launch_rows = df[df["name"] == "hipLaunchKernel"].sort_values("rank")
    assert launch_rows["time"].tolist() == [1.0, 2.0]


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("level", ["loop.start_iteration", "sample.iteration"])
def test_timeseries_missing_observations(native, level):
    """Missing samples stay NaN; recorded zeros and metric aliases are preserved."""
    reader = _FakeCaliperReader(
        records=[
            {"path": ["main"], "memory": 679, "power": 389.0},
            {"path": ["main", "cycle"], level: 0, "memory": 743, "power": 0.0},
            {"path": ["main", "cycle"], level: 1, "memory": 744, "power": 392.0},
            {"path": ["main", "optional"], level: 1, "memory": 0, "power": 17.0},
            {"path": ["main", "cycle"], level: 2, "memory": 745},
            {"path": ["main", "cycle"], level: 3, "memory": 746, "power": 394.0},
            {"path": ["main", "optional"], level: 3, "memory": 747, "power": 18.0},
        ],
        attributes={
            level: _FakeCaliperAttribute("uint", is_value=True),
            "memory": _FakeCaliperAttribute("uint", is_value=True, alias="Memory"),
            "power": _FakeCaliperAttribute("double", is_value=True, alias="Power"),
        },
    )

    frames = GraphFrame.from_timeseries(reader, level=level, native=native)
    assert len(frames) == 4
    memory = "memory" if native else "Memory"
    power = "power" if native else "Power"
    expected = {
        "main": ([679, np.nan, np.nan, np.nan], [389, np.nan, np.nan, np.nan]),
        "cycle": ([743, 744, 745, 746], [0, 392, np.nan, 394]),
        "optional": ([np.nan, 0, np.nan, 747], [np.nan, 17, np.nan, 18]),
    }
    tables = [gf.dataframe.set_index("name") for gf in frames]
    for iteration, table in enumerate(tables):
        assert set(table.index) == set(expected)
        assert table.loc["cycle", level] == iteration
    for name, (memory_values, power_values) in expected.items():
        np.testing.assert_equal(
            [table.loc[name, memory] for table in tables], memory_values
        )
        np.testing.assert_equal(
            [table.loc[name, power] for table in tables], power_values
        )


def test_native_missing_nodes_and_ranks_remain_zero():
    """Ordinary profiles still zero-fill intermediate nodes and missing ranks."""
    reader = _FakeCaliperReader(
        records=[
            {"path": ["main", "left"], "mpi.rank": 0, "time.duration": 4.0},
            {"path": ["main", "right"], "mpi.rank": 1, "time.duration": 8.0},
        ],
        attributes={
            "mpi.rank": _FakeCaliperAttribute("uint", is_value=True),
            "time.duration": _FakeCaliperAttribute("double", is_value=True),
        },
    )
    gf = GraphFrame.from_caliperreader(reader, native=True)
    table = gf.dataframe.reset_index().set_index(["name", "rank"])
    assert len(table) == 6
    for name, expected in {"main": [0, 0], "left": [4, 0], "right": [0, 8]}.items():
        np.testing.assert_equal(
            [table.loc[(name, rank), "time.duration"] for rank in (0, 1)], expected
        )


def test_graphframe_timeseries_lulesh_from_file(caliper_timeseries_cali):
    """Sanity check the timeseries Caliper reader by examining a known input."""

    gf_list = GraphFrame.from_timeseries(str(caliper_timeseries_cali))

    assert (type(gf_list)) == list
    gf = gf_list[0]
    gf2 = gf_list[2]

    assert len(gf.dataframe.groupby("name")) == 19
    assert "cali.caliper.version" in gf.metadata.keys()

    for col in gf.dataframe.columns:
        if col in ("time (inc)", "time"):
            assert gf.dataframe[col].dtype == np.float64
        elif col in ("nid", "rank"):
            assert gf.dataframe[col].dtype == np.float64
        elif col in ("name", "node"):
            assert is_string_dtype(gf.dataframe[col].dtype)

    assert type(gf.metadata["cali.channel"]) == str
    assert type(gf.metadata["cali.caliper.version"]) == str

    # check for the expected timeseries and memory allocation columns
    timeseries_cols = [
        "timeseries.starttime",
        "timeseries.duration",
        "loop.start_iteration",
        "loop.iterations",
        "alloc.region.highwatermark",
    ]
    for tcol in timeseries_cols:
        assert tcol in gf.dataframe.columns

    # verify some values are as expected
    assert gf.dataframe["alloc.region.highwatermark"].iloc[0] == 25824351.0
    assert gf.dataframe["alloc.region.highwatermark"].iloc[1] == 63732320.0
    assert np.isnan(gf2.dataframe["loop.start_iteration"].iloc[0])
    assert np.isnan(gf2.dataframe["alloc.region.highwatermark"].iloc[0])


def test_flat_profile_sampling(caliper_hatchet_sample_profile):
    gf = GraphFrame.from_caliperreader(caliper_hatchet_sample_profile)

    gf.drop_index_levels(np.sum)
    grouped = gf.dataframe.groupby("name").sum()
    sorted_df = grouped.sort_values(by=["count"], ascending=False)

    assert all(
        [x < 1e-3 for x in sorted_df["time"].iloc[0:4] - [5.028, 4.173, 4.114, 3.800]]
    )
    assert all(
        [x < 1e-3 for x in sorted_df["count"].iloc[0:4] - [5028, 4173, 4114, 3800]]
    )
    assert all(
        sub in full
        for sub, full in zip(
            [
                "GaussSeidel::back",
                "GaussSeidel::forward",
                "DiffusionFlux::eval",
                "MomentumEquation::Viscous",
            ],
            sorted_df.reset_index()["name"],
        )
    )


def test_sampling_profile_one_row_per_node(caliper_hatchet_sample_profile):
    gf = GraphFrame.from_caliperreader(caliper_hatchet_sample_profile)

    # every graph node has exactly one row, including call-path nodes that
    # were never sampled themselves (GitHub issue #162)
    assert gf.dataframe.index.is_unique
    assert set(gf.graph.traverse()) == set(gf.dataframe.index)

    # these look up every graph node in the dataframe, and used to raise KeyError
    gf.tree()
    gf.to_flamegraph()

    # with one row per node, the default drop_index_levels() (mean) gives the
    # same flat profile as np.sum
    gf.drop_index_levels()
    flat = gf.dataframe.groupby("name")["count"].sum().sort_values(ascending=False)
    assert flat.iloc[0:4].tolist() == [5028, 4173, 4114, 3800]


def _rajaperf_rows(gf):
    df = gf.dataframe.reset_index()
    return {row["name"]: row for _, row in df.iterrows()}


def test_string_attribute_merge_keeps_max_reduced_metrics(
    caliper_rajaperf_string_attr_cali,
):
    """Metrics Caliper reduced with max (any#any#max#...) are merged with max, not
    summed, when a node has one record per string-attribute value."""
    gf = GraphFrame.from_caliperreader(
        caliper_rajaperf_string_attr_cali, string_attributes=["Complexity"]
    )
    rows = _rajaperf_rows(gf)

    for name in ("RAJAPerf", "Polybench"):
        assert rows[name]["ProblemSize"] == 10000
        assert rows[name]["Reps"] == max(
            rows["Polybench_ADI"]["Reps"], rows["Polybench_GEMM"]["Reps"]
        )
        assert rows[name]["MaxPerfectLoopDimensions"] == max(
            rows["Polybench_ADI"]["MaxPerfectLoopDimensions"],
            rows["Polybench_GEMM"]["MaxPerfectLoopDimensions"],
        )


@pytest.mark.parametrize(
    "column, expected",
    [
        ("any#any#max#ProblemSize", 200256),  # RAJAPerf develop
        ("any#min#max#ProblemSize", 200256),  # innermost op decides
        ("max#sum#rc.count", 400065),
        ("min#inclusive#sum#time.duration", 400065),
        ("sum#scale#sum#time.duration.ns", 400065),
        ("min#min#aggregate.slot", 199809),
        ("avg.count#inclusive#sum#time.duration", 200256),  # ranks, not summed
        ("any#Iterations", 199809),
        ("ProblemSize", 400065),  # no operation prefix: summed as before
    ],
)
def test_merge_function_uses_innermost_cali_op(column, expected):
    import pandas as pd

    assert _merge_function(column)(pd.Series([199809, 200256])) == expected


def test_string_attribute_merge_keeps_max_reduced_metrics_per_rank():
    """With per-rank records (mpi.rank), a region split into one record per
    string-attribute value is merged per rank: times add up, while max-reduced
    metrics take the max instead of being summed."""
    records = []
    for rank in (0, 1):
        for cx, t, ps in (("N", 1.0, 200256), ("N^(3/2)", 2.0, 199809)):
            records.append(
                {
                    "path": ["RAJAPerf", "Polybench"],
                    "Complexity": cx,
                    "mpi.rank": rank,
                    "time": t + rank,
                    "any#any#max#ProblemSize": ps,
                }
            )
    fake_reader = _FakeCaliperReader(
        records=records,
        attributes={
            "path": _FakeCaliperAttribute("string"),
            "Complexity": _FakeCaliperAttribute("string"),
            "mpi.rank": _FakeCaliperAttribute("int", is_value=True),
            "time": _FakeCaliperAttribute("double", is_value=True),
            "any#any#max#ProblemSize": _FakeCaliperAttribute("int", is_value=True),
        },
    )

    gf = CaliperNativeReader(
        fake_reader, native=True, string_attributes=["Complexity"], node_ordering=False
    ).read()

    assert gf.dataframe.index.is_unique
    df = gf.dataframe.reset_index()
    rows = df[df["name"] == "Polybench"].sort_values("rank")
    assert rows["time"].tolist() == [3.0, 5.0]
    assert rows["any#any#max#ProblemSize"].tolist() == [200256, 200256]
