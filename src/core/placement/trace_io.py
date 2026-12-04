"""Reader and validator for df_model_run.trace/1 NDJSON files."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

from .specs import BACKBONE_LAYERS, ENGRAM_COLUMNS, ENGRAM_LAYERS, ROUTER_TOPK


@dataclass(frozen=True)
class TraceHeader:
    """Header metadata from line 1 of a df_model_run.trace/1 file."""

    schema: str
    version: str
    git_sha: str
    dirty: bool
    layers: int
    topk: int
    engram_layers: tuple[int, ...]
    engram_columns: int


@dataclass(frozen=True)
class LayerRouting:
    """Single-layer top-K routing choice for one committed step."""

    layer: int
    experts: tuple[int, ...]
    weights_hex: tuple[str, ...]


@dataclass(frozen=True)
class TraceStep:
    """Single committed step from a df_model_run.trace/1 file."""

    position: int
    phase: str
    token_id: int
    routing: tuple[LayerRouting, ...] | None = None
    engram: dict[int, tuple[int, ...]] | None = None


@dataclass(frozen=True)
class TraceDataset:
    """Parsed trace headers and ordered steps across one or more trace files."""

    headers: tuple[TraceHeader, ...]
    steps: tuple[TraceStep, ...]


def _parse_header(obj: dict, path: Path) -> TraceHeader:
    if obj.get("schema") != "df_model_run.trace/1":
        raise ValueError(f"{path}: unexpected trace schema {obj.get('schema')!r}")
    layers = obj.get("layers")
    topk = obj.get("topk")
    engram_layers = obj.get("engram_layers")
    engram_columns = obj.get("engram_columns")
    if layers != BACKBONE_LAYERS:
        raise ValueError(f"{path}: expected {BACKBONE_LAYERS} layers, got {layers!r}")
    if topk != ROUTER_TOPK:
        raise ValueError(f"{path}: expected topk={ROUTER_TOPK}, got {topk!r}")
    if engram_layers != list(ENGRAM_LAYERS):
        raise ValueError(
            f"{path}: expected engram_layers={list(ENGRAM_LAYERS)}, got {engram_layers!r}"
        )
    if engram_columns != ENGRAM_COLUMNS:
        raise ValueError(
            f"{path}: expected engram_columns={ENGRAM_COLUMNS}, got {engram_columns!r}"
        )
    return TraceHeader(
        schema=obj["schema"],
        version=str(obj.get("version", "")),
        git_sha=str(obj.get("git_sha", "")),
        dirty=bool(obj.get("dirty", False)),
        layers=layers,
        topk=topk,
        engram_layers=tuple(engram_layers),
        engram_columns=engram_columns,
    )


def _parse_step(obj: dict, path: Path, line_no: int) -> TraceStep:
    position = obj.get("position")
    phase = obj.get("phase")
    token_id = obj.get("token_id")
    if type(position) is not int or position < 1:
        raise ValueError(f"{path}:{line_no}: invalid position {position!r}")
    if phase not in ("prompt", "generation"):
        raise ValueError(f"{path}:{line_no}: invalid phase {phase!r}")
    if type(token_id) is not int or token_id < 0:
        raise ValueError(f"{path}:{line_no}: invalid token_id {token_id!r}")

    routing_tuple = None
    if "routing" in obj:
        raw_routing = obj["routing"]
        if not isinstance(raw_routing, list) or len(raw_routing) != BACKBONE_LAYERS:
            raise ValueError(
                f"{path}:{line_no}: routing must contain {BACKBONE_LAYERS} layers"
            )
        parsed_layers = []
        for expected_layer, entry in enumerate(raw_routing):
            if not isinstance(entry, dict) or entry.get("layer") != expected_layer:
                raise ValueError(
                    f"{path}:{line_no}: expected layer {expected_layer}, got {entry!r}"
                )
            experts = entry.get("experts")
            weights_hex = entry.get("weights_hex")
            if (
                not isinstance(experts, list)
                or len(experts) != ROUTER_TOPK
                or any(type(e) is not int or e < 0 for e in experts)
            ):
                raise ValueError(
                    f"{path}:{line_no}: layer {expected_layer} invalid experts {experts!r}"
                )
            if (
                not isinstance(weights_hex, list)
                or len(weights_hex) != ROUTER_TOPK
                or any(
                    not isinstance(w, str) or len(w) != 8
                    for w in weights_hex
                )
            ):
                raise ValueError(
                    f"{path}:{line_no}: layer {expected_layer} invalid weights_hex"
                )
            int_check = [int(w, 16) for w in weights_hex]
            del int_check
            parsed_layers.append(
                LayerRouting(
                    layer=expected_layer,
                    experts=tuple(experts),
                    weights_hex=tuple(weights_hex),
                )
            )
        routing_tuple = tuple(parsed_layers)

    engram_map = None
    if "engram" in obj:
        raw_engram = obj["engram"]
        if not isinstance(raw_engram, dict) or set(raw_engram) != {
            str(layer) for layer in ENGRAM_LAYERS
        }:
            raise ValueError(f"{path}:{line_no}: invalid engram keys {raw_engram!r}")
        engram_map = {}
        for layer in ENGRAM_LAYERS:
            rows = raw_engram[str(layer)]
            if (
                not isinstance(rows, list)
                or len(rows) != ENGRAM_COLUMNS
                or any(type(r) is not int for r in rows)
            ):
                raise ValueError(
                    f"{path}:{line_no}: engram layer {layer} must hold {ENGRAM_COLUMNS} ints"
                )
            engram_map[layer] = tuple(rows)

    return TraceStep(
        position=position,
        phase=phase,
        token_id=token_id,
        routing=routing_tuple,
        engram=engram_map,
    )


def load_trace(path: str | Path) -> TraceDataset:
    """Load and validate a single df_model_run.trace/1 NDJSON file."""
    return load_traces([path])


def load_traces(paths: Iterable[str | Path]) -> TraceDataset:
    """Load and validate one or more df_model_run.trace/1 NDJSON files."""
    headers: list[TraceHeader] = []
    steps: list[TraceStep] = []
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        if not lines:
            raise ValueError(f"{path}: empty trace file")
        headers.append(_parse_header(json.loads(lines[0]), path))
        for line_no, line in enumerate(lines[1:], start=2):
            steps.append(_parse_step(json.loads(line), path, line_no))
    return TraceDataset(headers=tuple(headers), steps=tuple(steps))
