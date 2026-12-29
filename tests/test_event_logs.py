import gzip
from hashlib import sha256
from io import BytesIO

import pandas as pd
import pytest
import requests
from urllib3.response import HTTPResponse

from dotted_charts.data.event_logs import load_event_log, write_event_log_parquet


def test_csv_preserves_ids_attributes_and_source_order(tmp_path):
    raw = (
        b"case,action,when,id,note\n"
        b"002,A,2025-01-01T10:00:00+02:00,0003,0007\n"
        b"001,NA,2025-01-01T09:00:00+01:00,0002,NA\n"
        b"001,NA,2025-01-01T08:00:00Z,0001,NA\n"
        b"001,Earlier,2025-01-01T08:00:00+01:00,0004,\n"
    )
    path = tmp_path / "events.csv"
    path.write_bytes(raw)
    columns = {"case_id": "case", "activity": "action", "timestamp": "when", "event_id": "id"}

    log = load_event_log(path, source_group="process-a", columns=columns)

    assert log.events["case_id"].tolist() == ["001", "001", "001", "002"]
    assert log.events["activity"].tolist() == ["Earlier", "NA", "NA", "A"]
    assert log.events["event_id"].tolist() == ["0004", "0002", "0001", "0003"]
    assert log.events["source_row"].tolist() == [3, 1, 2, 0]
    assert log.events["note"].tolist() == ["", "NA", "NA", "0007"]
    assert log.events["timestamp"].tolist() == list(
        pd.to_datetime(["2025-01-01T07:00:00Z"] + ["2025-01-01T08:00:00Z"] * 3)
    )
    assert log.source == str(path.resolve())
    assert log.source_sha256 == sha256(raw).hexdigest()
    assert log.source_group == "process-a"
    assert log.columns == columns
    assert path.read_bytes() == raw


def test_csv_generates_stable_ids_for_duplicate_events(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text(
        "case_id,activity,timestamp\n001,A,2025-01-01T09:00:00\n001,A,2025-01-01T09:00:00\n",
        encoding="utf-8",
    )

    log = load_event_log(path, source_group="process-a", source_timezone="Europe/Berlin")

    assert log.events["event_id"].tolist() == ["0", "1"]
    assert log.events["timestamp"].tolist() == [pd.Timestamp("2025-01-01T08:00:00Z")] * 2
    assert log.source_timezone == "Europe/Berlin"


@pytest.mark.parametrize(
    ("row", "zone", "field"),
    [
        (" ,A,2025-01-01T09:00:00Z", None, "case_id"),
        ("001,,2025-01-01T09:00:00Z", None, "activity"),
        ("001,A,", None, "timestamp"),
        ("001,A,01/02/2025 09:00", "UTC", "timestamp"),
        ("001,A,2025-01-01T09:00:00", None, "source_timezone"),
        ("001,A,2025-10-26T02:30:00", "Europe/Berlin", "timestamp"),
        ("001,A,2025-03-30T02:30:00", "Europe/Berlin", "timestamp"),
    ],
)
def test_csv_rejects_invalid_required_values(tmp_path, row, zone, field):
    path = tmp_path / "events.csv"
    path.write_text(f"case_id,activity,timestamp\n{row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        load_event_log(path, source_group="process-a", source_timezone=zone)


@pytest.mark.parametrize("event_ids", ["id\nid", "id\n"])
def test_csv_rejects_invalid_supplied_event_ids(tmp_path, event_ids):
    path = tmp_path / "events.csv"
    first, second = event_ids.split("\n")
    path.write_text(
        "case_id,activity,timestamp,event_id\n"
        f"001,A,2025-01-01T09:00:00Z,{first}\n"
        f"002,A,2025-01-01T09:00:00Z,{second}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="event_id"):
        load_event_log(path, source_group="process-a")


@pytest.mark.parametrize(
    "content",
    [
        "case_id,case_id,activity,timestamp\n1,2,A,2025-01-01T09:00:00Z\n",
        "case_id,activity,timestamp\n1,A,2025-01-01T09:00:00Z,extra\n",
        "case_id,activity,timestamp\n1,A\n",
        "case_id,activity,timestamp\n1,A,2025-01-01T09:00:00Z\n\n",
    ],
)
def test_csv_rejects_ambiguous_structure(tmp_path, content):
    path = tmp_path / "events.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        load_event_log(path, source_group="process-a")


_XES = b"""<?xml version="1.0" encoding="UTF-8"?>
<log xes.version="1.0" xmlns="http://www.xes-standard.org/">
  <trace>
    <string key="concept:name" value="002" />
    <event>
      <string key="concept:name" value="Start" />
      <date key="time:timestamp" value="2025-01-01T10:00:00+02:00" />
      <id key="identity:id" value="00000000-0000-0000-0000-000000000003" />
      <int key="amount" value="9007199254740993" />
    </event>
  </trace>
  <trace>
    <string key="concept:name" value="001" />
    <string key="region" value="south" />
    <event>
      <string key="concept:name" value="Check" />
      <date key="time:timestamp" value="2025-01-01T09:00:00.123456789" />
      <id key="identity:id" value="00000000-0000-0000-0000-000000000002" />
      <list key="details"><values><string key="note" value="A &amp; B" /></values></list>
      <date key="recorded_at" value="2025-01-01T12:00:00" />
    </event>
    <event>
      <string key="concept:name" value="Check" />
      <date key="time:timestamp" value="2025-01-01T08:00:00.123456789Z" />
      <id key="identity:id" value="00000000-0000-0000-0000-000000000001" />
    </event>
  </trace>
</log>"""


@pytest.mark.parametrize("compressed", [False, True])
def test_xes_preserves_instants_identity_attributes_and_archive(tmp_path, compressed):
    path = tmp_path / ("events.xes.gz" if compressed else "events.xes")
    raw = gzip.compress(_XES) if compressed else _XES
    path.write_bytes(raw)

    log = load_event_log(path, source_group="process-a", source_timezone="Europe/Berlin")

    assert log.events["case_id"].tolist() == ["001", "001", "002"]
    assert log.events["event_id"].tolist() == [
        "00000000-0000-0000-0000-000000000002",
        "00000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000003",
    ]
    assert log.events["source_row"].tolist() == [1, 2, 0]
    assert log.events["case:region"].iloc[0] == "south"
    assert log.events["details"].iloc[0]["children"] == [("note", "A & B")]
    assert log.events["recorded_at"].iloc[0] == "2025-01-01T12:00:00"
    assert log.events["amount"].iloc[2] == 9007199254740993
    assert log.events["timestamp"].tolist() == [
        pd.Timestamp("2025-01-01T08:00:00.123456789Z"),
        pd.Timestamp("2025-01-01T08:00:00.123456789Z"),
        pd.Timestamp("2025-01-01T08:00:00Z"),
    ]
    assert log.source_sha256 == sha256(raw).hexdigest()
    assert path.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [path]


_OPTIONAL_METADATA = b"""
  <string value="unlabelled log note" />
  <string key="export:summary" value="example">
    <float value="2.5" />
    <int key="" value="2" />
    <float key="kept" value="3.5" />
  </string>
  <list key="export:notes"><values><string value="no key" /></values></list>
  <global scope="event"><string key="concept:name" value="global default" /></global>
  <classifier name="Activity" keys="concept:name" />
"""


def test_xes_warns_when_omitting_keyless_optional_log_metadata(tmp_path):
    baseline = tmp_path / "baseline.xes"
    baseline.write_bytes(_XES)
    source = tmp_path / "events.xes.gz"
    raw = gzip.compress(_XES.replace(b"<trace>", _OPTIONAL_METADATA + b"<trace>", 1))
    source.write_bytes(raw)
    options = dict(source_group="process-a", source_timezone="Europe/Berlin")
    expected = load_event_log(baseline, **options)

    with pytest.warns(UserWarning, match=r"keyless.*optional log metadata.*line") as warnings:
        loaded = load_event_log(source, **options)

    assert len(warnings) == 4
    pd.testing.assert_frame_equal(loaded.events, expected.events)
    assert loaded.source_sha256 == sha256(raw).hexdigest()
    assert source.read_bytes() == raw


@pytest.mark.parametrize(
    ("before", "attribute", "error"),
    [
        (b"</event>", b'<float value="2.5" />', "requires a key"),
        (b"</trace>", b'<int value="2" />', "requires a key"),
        (
            b"<trace>",
            b'<global scope="event"><string value="missing" /></global>',
            "requires a key",
        ),
        (
            b"<trace>",
            b'<classifier name="Activity" keys="concept:name"><int value="2" /></classifier>',
            "under <classifier>",
        ),
        (
            b"<trace>",
            b'<string value="missing"><int key="kept" value="2" /></string>',
            "requires a key",
        ),
        (b"<trace>", b'<float value="invalid" />', "Invalid XES"),
        (
            b"<trace>",
            b'<list key="export:notes"><int value="2" /><values /></list>',
            "Unsupported XES list structure",
        ),
    ],
)
def test_xes_still_rejects_keyless_attributes_that_cannot_be_omitted(
    tmp_path, before, attribute, error
):
    source = tmp_path / "events.xes"
    source.write_bytes(_XES.replace(before, attribute + before, 1))

    with pytest.raises(ValueError, match=error):
        load_event_log(source, source_group="process-a", source_timezone="Europe/Berlin")


@pytest.mark.parametrize(
    ("raw", "zone", "field"),
    [
        (_XES, None, "source_timezone"),
        (_XES.replace(b"2025-01-01T09:00:00.123456789", b"bad"), "UTC", "timestamp"),
        (
            _XES.replace(b"2025-01-01T09:00:00.123456789", b"2025-10-26T02:30:00"),
            "Europe/Berlin",
            "timestamp",
        ),
    ],
)
def test_xes_rejects_invalid_timestamps(tmp_path, raw, zone, field):
    path = tmp_path / "events.xes"
    path.write_bytes(raw)

    with pytest.raises(ValueError, match=field):
        load_event_log(path, source_group="process-a", source_timezone=zone)


def test_xes_rejects_duplicate_timestamp_attributes(tmp_path):
    path = tmp_path / "events.xes"
    path.write_bytes(
        _XES.replace(
            b'<date key="time:timestamp" value="2025-01-01T10:00:00+02:00" />',
            b'<date key="time:timestamp" value="2025-01-01T10:00:00+02:00" />'
            b'<date key="time:timestamp" value="2025-01-01T20:00:00+02:00" />',
        )
    )

    with pytest.raises(ValueError, match="time:timestamp"):
        load_event_log(path, source_group="process-a", source_timezone="Europe/Berlin")


def test_xes_can_map_integer_event_identifiers(tmp_path):
    path = tmp_path / "events.xes"
    path.write_text(
        '<log><trace><string key="concept:name" value="001" /><event>'
        '<string key="concept:name" value="Check" />'
        '<date key="recorded" value="2025-01-01T08:00:00Z" />'
        '<int key="number" value="9007199254740993" />'
        "</event></trace></log>",
        encoding="utf-8",
    )

    log = load_event_log(
        path, source_group="process-a", columns={"timestamp": "recorded", "event_id": "number"}
    )

    assert log.events["event_id"].tolist() == ["9007199254740993"]
    assert log.events["timestamp"].tolist() == [pd.Timestamp("2025-01-01T08:00:00Z")]


def test_truncated_gzip_is_rejected(tmp_path):
    path = tmp_path / "events.xes.gz"
    path.write_bytes(gzip.compress(_XES)[:-3])

    with pytest.raises(ValueError, match="XES.GZ"):
        load_event_log(path, source_group="process-a", source_timezone="Europe/Berlin")


@pytest.mark.parametrize(
    ("attribute", "key"),
    [
        (b'<integer key="quantity" value="2" />', "quantity"),
        (b'<int key="quantity" value="two" />', "quantity"),
        (b'<float key="quantity" value="two" />', "quantity"),
        (b'<boolean key="flag" value="maybe" />', "flag"),
        (b'<string key="comment" />', "comment"),
        (b'<list key="metadata"><values><container key="nested" /></values></list>', "nested"),
        (
            b'<string key="meta" value=""><int key="note" value="1" />'
            b'<int key="note" value="2" /></string>',
            "note",
        ),
    ],
)
def test_xes_rejects_attributes_that_cannot_be_preserved(tmp_path, attribute, key):
    source = tmp_path / "events.xes"
    source.write_bytes(_XES.replace(b"</event>", attribute + b"</event>", 1))

    with pytest.raises(ValueError, match=key):
        load_event_log(source, source_group="process-a", source_timezone="Europe/Berlin")


def test_xes_preserves_repeated_keys_in_ordered_list_values(tmp_path):
    source = tmp_path / "events.xes"
    source.write_bytes(_XES.replace(b"</values>", b'<string key="note" value="second" /></values>'))

    log = load_event_log(source, source_group="process-a", source_timezone="Europe/Berlin")

    assert log.events["details"].iloc[0]["children"] == [("note", "A & B"), ("note", "second")]


def _http_response(monkeypatch, body, *, status=200, headers=None):
    def send(adapter, request, **kwargs):
        fields = {"Content-Length": str(len(body))} if headers is None else headers
        raw = HTTPResponse(body=BytesIO(body), headers=fields, status=status, preload_content=False)
        return adapter.build_response(request, raw)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)


def test_http_download_keeps_only_the_source_archive(tmp_path, monkeypatch):
    raw = gzip.compress(_XES)
    _http_response(monkeypatch, raw)
    target = tmp_path / "download.xes.gz"
    url = "https://example.test/event-log"

    log = load_event_log(
        url, source_group="process-a", source_timezone="Europe/Berlin", download_to=target
    )

    assert log.source == url
    assert log.source_sha256 == sha256(raw).hexdigest()
    assert len(log.events) == 3
    assert target.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize(
    "failure",
    ["interrupted", "close-delimited", "invalid-length", "status", "partial", "invalid", "timeout"],
)
def test_http_failure_does_not_leave_a_source_file(tmp_path, monkeypatch, failure):
    target = tmp_path / "download.csv"
    body = b"case_id,activity,timestamp\n001,A,2025-01-01T09:00:00Z\n"
    expected_error = requests.RequestException
    if failure == "interrupted":
        _http_response(monkeypatch, body, headers={"Content-Length": str(len(body) + 10)})
    elif failure == "close-delimited":
        _http_response(monkeypatch, body, headers={"Connection": "close"})
    elif failure == "invalid-length":
        _http_response(monkeypatch, body, headers={"Content-Length": "unknown"})
    elif failure == "status":
        _http_response(monkeypatch, body, status=404)
    elif failure == "partial":
        _http_response(monkeypatch, body, status=206)
    elif failure == "invalid":
        _http_response(monkeypatch, b"case_id,activity,timestamp\n001,A,invalid\n")
        expected_error = ValueError
    else:

        def timeout(adapter, request, **kwargs):
            assert all(value > 0 for value in kwargs["timeout"])
            raise requests.Timeout("connection timed out")

        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", timeout)

    with pytest.raises(expected_error):
        load_event_log(
            "http://example.test/events.csv", source_group="process-a", download_to=target
        )

    assert list(tmp_path.iterdir()) == []


def test_http_rejects_chunked_download_even_with_content_length(tmp_path, monkeypatch):
    target = tmp_path / "download.csv"
    _http_response(
        monkeypatch,
        b"",
        headers={"Transfer-Encoding": "chunked", "Content-Length": "42"},
    )

    with pytest.raises(requests.HTTPError, match="Transfer-Encoding"):
        load_event_log(
            "http://example.test/events.csv", source_group="process-a", download_to=target
        )

    assert list(tmp_path.iterdir()) == []


def test_http_download_does_not_replace_an_existing_source(tmp_path, monkeypatch):
    target = tmp_path / "download.csv"
    target.write_bytes(b"original source")
    _http_response(monkeypatch, b"case_id,activity,timestamp\n001,A,2025-01-01T09:00:00Z\n")

    with pytest.raises(FileExistsError):
        load_event_log(
            "http://example.test/events.csv", source_group="process-a", download_to=target
        )

    assert target.read_bytes() == b"original source"
    assert list(tmp_path.iterdir()) == [target]


def test_optional_parquet_preserves_event_values(tmp_path):
    raw = _XES.replace(
        b'<list key="details"><values><string key="note" value="A &amp; B" /></values></list>',
        b'<string key="details" value="A &amp; B" />',
    )
    source = tmp_path / "events.xes"
    source.write_bytes(raw)
    target = tmp_path / "events.parquet"
    log = load_event_log(source, source_group="process-a", source_timezone="Europe/Berlin")

    write_event_log_parquet(log.events, target)

    exported = pd.read_parquet(target, dtype_backend="pyarrow")
    assert exported.columns.tolist() == log.events.columns.tolist()
    assert exported["case_id"].tolist() == ["001", "001", "002"]
    assert exported["event_id"].tolist() == log.events["event_id"].tolist()
    assert exported["timestamp"].tolist() == log.events["timestamp"].tolist()
    assert exported["source_row"].tolist() == [1, 2, 0]
    assert exported["amount"].iloc[2] == 9007199254740993
    assert exported["details"].iloc[0] == "A & B"
    assert source.read_bytes() == raw


def test_parquet_rejects_an_unsupported_xes_attribute(tmp_path):
    source = tmp_path / "events.xes"
    source.write_bytes(_XES.replace(b"</values>", b'<int key="count" value="5" /></values>'))
    target = tmp_path / "events.parquet"
    log = load_event_log(source, source_group="process-a", source_timezone="Europe/Berlin")

    with pytest.raises(ValueError, match="Cannot export event attributes to Parquet: .*details"):
        write_event_log_parquet(log.events, target)

    assert log.events["details"].iloc[0]["children"] == [("note", "A & B"), ("count", 5)]
    assert list(tmp_path.iterdir()) == [source]
