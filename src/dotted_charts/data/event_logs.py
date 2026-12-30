"""Load event logs into a common UTC event table with source provenance."""

import csv
import gzip
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import file_digest
from http import HTTPStatus
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from urllib.parse import urlsplit
from warnings import warn
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import requests
from lxml import etree

_REQUIRED = ("case_id", "activity", "timestamp")
_EVENT_COLUMNS = (*_REQUIRED, "event_id", "source_row")
_XES_ATTRIBUTES = {"string", "id", "date", "int", "float", "boolean", "list"}
_XES_STRUCTURAL_CHILDREN = {
    "log": {"trace", "extension", "classifier", "global"},
    "trace": {"event"},
    "list": {"values"},
}


def case_starts(events: pd.DataFrame) -> pd.Series:
    return events.groupby("case_id", sort=True)["timestamp"].min().sort_values(kind="stable")


@dataclass(frozen=True)
class EventLog:
    events: pd.DataFrame
    source: str
    source_sha256: str
    source_group: str
    columns: dict[str, str]
    source_timezone: str | None


def load_event_log(
    source: str | Path,
    *,
    source_group: str,
    columns: Mapping[str, str] | None = None,
    source_timezone: str | None = None,
    download_to: str | Path | None = None,
) -> EventLog:
    """Load a local source or download an HTTP(S) source to a new path."""
    if not source_group.strip():
        raise ValueError("source_group must be a non-empty process group")
    try:
        zone = ZoneInfo(source_timezone) if source_timezone is not None else None
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise ValueError(f"Invalid source_timezone: {source_timezone!r}") from error

    reference = str(source)
    if isinstance(source, str) and urlsplit(source).scheme in {"http", "https"}:
        if download_to is None:
            raise ValueError("An HTTP(S) source requires download_to")
        path = Path(download_to)
        source_file = _download(reference, path)
    else:
        if download_to is not None:
            raise ValueError("download_to is only used for HTTP(S) sources")
        path = Path(source)
        reference = str(path.resolve())
        source_file = nullcontext(path)

    filename = path.name.lower()
    is_xes = filename.endswith((".xes", ".xes.gz"))
    if not is_xes and not filename.endswith(".csv"):
        raise ValueError(f"Unsupported event log format: {path.name}")

    with source_file as readable_path:
        with readable_path.open("rb") as stream:
            checksum = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            frame = (
                _read_xes(stream, compressed=filename.endswith(".gz"))
                if is_xes
                else _read_csv(stream)
            )

        effective_columns = (
            {
                "case_id": "case:concept:name",
                "activity": "concept:name",
                "timestamp": "time:timestamp",
            }
            if is_xes
            else {name: name for name in _REQUIRED}
        )
        if "event_id" in frame.columns:
            effective_columns["event_id"] = "event_id"
        elif is_xes and "identity:id" in frame.columns:
            effective_columns["event_id"] = "identity:id"
        effective_columns.update(columns or {})
        events = _normalize(frame, effective_columns, zone)

    return EventLog(events, reference, checksum, source_group, effective_columns, source_timezone)


def write_event_log_parquet(events: pd.DataFrame, destination: str | Path) -> None:
    """Export natively representable PyArrow values, or fail without publishing a file."""
    from pyarrow import ArrowException

    with _stage_new_file(Path(destination)) as pending:
        try:
            events.to_parquet(pending, engine="pyarrow", index=False)
        except (ArrowException, OverflowError) as error:
            raise ValueError(f"Cannot export event attributes to Parquet: {error}") from error


@contextmanager
def _download(url: str, target: Path) -> Iterator[Path]:
    with _stage_new_file(target) as pending:
        with (
            requests.get(url, stream=True, timeout=(10, 60)) as response,
            pending.open("wb") as stream,
        ):
            response.raise_for_status()
            if response.status_code == HTTPStatus.PARTIAL_CONTENT:
                raise requests.HTTPError(
                    "Expected a complete source, received HTTP 206", response=response
                )
            if (
                "Transfer-Encoding" in response.headers
                or "Content-Length" not in response.headers
                or response.raw.length_remaining is None
            ):
                raise requests.HTTPError(
                    "Source transfer requires a valid Content-Length without Transfer-Encoding",
                    response=response,
                )
            for chunk in response.iter_content(chunk_size=64 * 1024):
                stream.write(chunk)
        yield pending


@contextmanager
def _stage_new_file(target: Path) -> Iterator[Path]:
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with NamedTemporaryFile(dir=target.parent, prefix=".event-log-") as temporary:
        pending = Path(temporary.name)
        yield pending
        # An atomic hard link refuses a racing destination.
        target.hardlink_to(pending)


def _read_csv(stream: BinaryIO) -> pd.DataFrame:
    with TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
        reader = csv.reader(text, strict=True)
        try:
            header = next(reader, [])
            if not header or "" in header or len(set(header)) != len(header):
                raise ValueError("CSV requires distinct, non-empty column names")
            rows = []
            for source_row, row in enumerate(reader):
                if len(row) != len(header):
                    raise ValueError(f"CSV source_row {source_row}: expected {len(header)} fields")
                rows.append(row)
        except csv.Error as error:
            raise ValueError(f"Invalid CSV at line {reader.line_num}: {error}") from error
    return pd.DataFrame(rows, columns=header, dtype="string")


def _read_xes(stream: BinaryIO, *, compressed: bool) -> pd.DataFrame:
    from pm4py.objects.log.importer.xes.variants import iterparse

    parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
    xml_file = gzip.GzipFile(fileobj=stream) if compressed else nullcontext(stream)
    try:
        with xml_file as xml:
            root = etree.parse(xml, parser).getroot()
        if etree.QName(root).localname != "log":
            raise ValueError("XES root element must be log")

        log = iterparse.import_from_context(_xes_elements(root), 0, {"show_progress_bar": False})
    except (EOFError, gzip.BadGzipFile) as error:
        raise ValueError(f"Invalid XES.GZ archive: {error}") from error
    except (etree.XMLSyntaxError, SyntaxError) as error:
        raise ValueError(f"Invalid XES: {error}") from error

    rows = []
    for trace in log:
        case_attrs = {f"case:{key}": value for key, value in trace.attributes.items()}
        for event in trace:
            overlap = case_attrs.keys() & event.keys()
            if overlap:
                raise ValueError(
                    f"XES event attributes conflict with trace attributes: {sorted(overlap)}"
                )
            rows.append({**case_attrs, **event})
    return pd.DataFrame(rows, dtype=object)


def _xes_elements(root: etree._Element) -> Iterator[tuple[str, etree._Element]]:
    for action, element in etree.iterwalk(root, events=("start", "end")):
        if action == "start":
            tag = etree.QName(element).localname
            _check_xes_children(element, tag, root)
            if tag in _XES_ATTRIBUTES:
                _check_xes_attribute(element, tag)
            if tag == "date":
                # PM4Py assumes UTC for offset-free XES dates and parses to microseconds.
                # Keep the original text so only the shared timestamp validation interprets it.
                element.tag = "string"
        yield action, element


def _check_xes_children(element: etree._Element, tag: str, root: etree._Element) -> None:
    allowed = _XES_ATTRIBUTES | _XES_STRUCTURAL_CHILDREN.get(tag, set())
    if tag in {"extension", "classifier"}:
        allowed = set()
    keys = set()
    omitted = []
    for child in element:
        child_tag = etree.QName(child).localname
        key = child.get("key")
        if child_tag not in allowed:
            raise ValueError(f"Unsupported XES element <{child_tag}> under <{tag}> (key {key!r})")
        if child_tag == "values" and (len(element) != 1 or child.attrib):
            raise ValueError(f"Unsupported XES list structure for {element.get('key')!r}")
        if child_tag in _XES_ATTRIBUTES and not key and not len(child) and not child.text:
            # Only attributes directly on the log and their nested attributes are metadata.
            if element is root or any(
                ancestor.getparent() is root and etree.QName(ancestor).localname in _XES_ATTRIBUTES
                for ancestor in child.iterancestors()
            ):
                _check_xes_attribute(child, child_tag, allow_keyless=True)
                omitted.append(child)
                continue
        # PM4Py stores children as a dictionary except within a list's <values>.
        if child_tag in _XES_ATTRIBUTES and tag != "values":
            if key in keys:
                raise ValueError(f"Duplicate XES {tag} attribute: {key!r}")
            keys.add(key)
    # Validate the original sibling structure before pruning any leaf.
    for child in omitted:
        warn(
            f"Omitted keyless XES <{etree.QName(child).localname}> in optional log metadata "
            f"(XML line {child.sourceline}).",
            stacklevel=6,
        )
        element.remove(child)


def _check_xes_attribute(element: etree._Element, tag: str, *, allow_keyless: bool = False) -> None:
    key = element.get("key")
    if not key and not allow_keyless:
        raise ValueError(f"XES <{tag}> attribute requires a key")
    fields = {"key"} if key is not None else set()
    if tag != "list":
        fields.add("value")
    if set(element.attrib) != fields:
        raise ValueError(
            f"Unsupported fields for XES <{tag}> attribute {key!r}; expected {sorted(fields)}"
        )
    if tag == "list":
        return
    value = element.attrib["value"]
    try:
        if tag == "int":
            int(value)
        elif tag == "float":
            float(value)
        elif tag == "boolean" and value.lower() not in {"true", "false"}:
            raise ValueError("expected true or false")
    except ValueError as error:
        raise ValueError(f"Invalid XES <{tag}> attribute {key!r}: {error}") from error


def _normalize(
    frame: pd.DataFrame, columns: Mapping[str, str], zone: ZoneInfo | None
) -> pd.DataFrame:
    if columns.keys() - {*_REQUIRED, "event_id"}:
        raise ValueError("Column mapping accepts case_id, activity, timestamp and event_id")
    if len(set(columns.values())) != len(columns):
        raise ValueError("Each event field requires a distinct source column")
    rename = {source: field for field, source in columns.items()}
    missing = rename.keys() - set(frame.columns)
    if missing:
        raise ValueError(f"Missing source columns: {', '.join(sorted(missing))}")
    collisions = set(frame.columns).intersection(_EVENT_COLUMNS) - rename.keys()
    if collisions:
        raise ValueError(
            f"Source columns conflict with event fields: {', '.join(sorted(collisions))}"
        )

    events = frame.rename(columns=rename)
    events["source_row"] = range(len(events))
    text_fields = (
        ("case_id", "activity", "event_id") if "event_id" in columns else ("case_id", "activity")
    )
    for field in text_fields:
        values = []
        for source_row, value in enumerate(events[field]):
            if field != "activity" and type(value) is int:
                value = str(value)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Invalid {field} at source_row {source_row}: expected non-empty text"
                )
            values.append(value)
        events[field] = pd.array(values, dtype="string")
    if "event_id" in columns:
        duplicates = events["event_id"].duplicated()
        if duplicates.any():
            raise ValueError(f"Duplicate event_id at source_row {duplicates.idxmax()}")
    else:
        events["event_id"] = events["source_row"].astype("string")
    events["timestamp"] = pd.to_datetime(
        [_utc_timestamp(value, zone, row) for row, value in enumerate(events["timestamp"])],
        utc=True,
    )
    extras = [column for column in events.columns if column not in _EVENT_COLUMNS]
    return events.loc[:, [*_EVENT_COLUMNS, *extras]].sort_values(
        ["case_id", "timestamp", "source_row"], ignore_index=True
    )


def _utc_timestamp(value: object, zone: ZoneInfo | None, source_row: int) -> pd.Timestamp:
    try:
        if not isinstance(value, str) or not ("T" in value or " " in value.strip()):
            raise ValueError("expected an ISO 8601 date and time")
        stamp = pd.to_datetime(value, format="ISO8601")
        if pd.isna(stamp):
            raise ValueError("missing timestamp")
        if stamp.tzinfo is None:
            if zone is None:
                raise ValueError("source_timezone is required for a naive timestamp")
            return stamp.tz_localize(zone, ambiguous="raise", nonexistent="raise").tz_convert("UTC")
        return stamp.tz_convert("UTC")
    except (ValueError, OverflowError) as error:
        raise ValueError(
            f"Invalid timestamp at source_row {source_row}: {value!r} ({error})"
        ) from error
