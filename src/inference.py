"""Logical inference over the causal graph, with polarity, confidence and warnings.

``infer(graph, source, target, config)`` enumerates the simple paths source -> target of at most
``config.max_length`` edges and scores each one:

* sign: product of the edge polarities (+1 / -1), times the sign of the direction cues in the name
  of every intermediate node. A chain with a polarity-0 edge has sign "unknown".
  Example: drought -[-1]-> crop yield -[-1]-> price gives drought -[+1]-> price.
  An edge's polarity is relative to the base quantity of its effect ("causes crop failure" is -1:
  the crop goes down), but the next edge treats the node as named ("crop failure raises prices" is
  +1 for more crop failure). Multiplying the raw polarities would count "failure" twice and give
  drought -[-]-> price rise; the intermediate node's own cue sign (-1 for "crop failure") undoes
  that, so the chain reads drought -[+]-> price rise. A single edge is unaffected. Node-name cues
  are looked up in the lexicon of the node's script (Cyrillic -> ru, otherwise en).
* confidence: product of the edge confidences * decay ** (edges - 1). An edge has confidence 1.0
  (the extractors produce no per-edge score), multiplied by ``hedge_weight`` if it is hedged.
  These are heuristic weights from the config, not calibrated probabilities.
* denied edges (``negated=True``) never take part in a chain. A path that would need one, and the
  denying sentences of an asserted edge (``negated_sources``), are returned as counter-evidence.
* warnings: chains of different known signs (conflict, with the best path of each sign), cycles
  among the nodes between source and target, and unknown nodes. Paths are simple, so cycles cannot
  cause endless traversal; cycle search is bounded by ``max_length``.

The aggregate ``sign`` of the result is "conflict" when known-sign chains disagree, "unknown" when
no chain has a known sign, and "none" when there is no chain at all.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import networkx as nx

from src.lexicon import load_lexicon

POSITIVE, NEGATIVE, UNKNOWN, CONFLICT, NONE = "+", "-", "unknown", "conflict", "none"


@dataclass(frozen=True)
class InferenceConfig:
    max_length: int = 4          # maximum number of edges in a chain
    hedge_weight: float = 0.6    # confidence factor for a hedged edge ("may cause")
    decay: float = 0.9           # confidence factor per additional edge: decay ** (edges - 1)

    def __post_init__(self):
        if self.max_length < 1:
            raise ValueError("max_length must be >= 1")
        if not 0 < self.hedge_weight <= 1:
            raise ValueError("hedge_weight must be in (0, 1]")
        if not 0 < self.decay <= 1:
            raise ValueError("decay must be in (0, 1]")

    @classmethod
    def load(cls, path) -> "InferenceConfig":
        """Read a JSON object with any of max_length, hedge_weight, decay; unknown keys are an error."""
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class Step:
    cause: str
    effect: str
    polarity: int
    hedged: bool
    confidence: float
    sources: list[str]


@dataclass
class Chain:
    path: list[str]
    sign: str
    confidence: float
    steps: list[Step]

    @property
    def evidence(self) -> list[list[str]]:
        """Source sentences of every edge, in path order."""
        return [step.sources for step in self.steps]


@dataclass
class CounterEvidence:
    edge: tuple[str, str]
    sentences: list[str]          # sentences that deny the relation
    path: list[str]               # a path the denied edge lies on (or would have completed)


@dataclass
class InferenceResult:
    source: str
    target: str
    sign: str = NONE
    confidence: float = 0.0
    path: list[str] = field(default_factory=list)
    evidence: list[list[str]] = field(default_factory=list)
    chains: list[Chain] = field(default_factory=list)          # best first
    counter_evidence: list[CounterEvidence] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def format(self) -> str:
        """Plain-text report for the CLI."""
        lines = [f"{self.source} -> {self.target}: sign {self.sign}, confidence {self.confidence:.2f}"]
        if not self.chains:
            lines.append("  no causal chain found")
        for rank, chain in enumerate(self.chains, 1):
            lines.append(f"  chain {rank}: {' -> '.join(chain.path)}  "
                         f"(sign {chain.sign}, confidence {chain.confidence:.2f})")
            for step in chain.steps:
                flags = f"polarity {step.polarity:+d}" if step.polarity else "polarity unknown"
                flags += ", hedged" if step.hedged else ""
                lines.append(f"    {step.cause} -> {step.effect} ({flags})")
                lines.extend(f"      evidence: {s}" for s in step.sources)
        for item in self.counter_evidence:
            lines.append(f"  counter-evidence against {item.edge[0]} -> {item.edge[1]}:")
            lines.extend(f"      {s}" for s in item.sentences)
        lines.extend(f"  WARNING: {w}" for w in self.warnings)
        return "\n".join(lines)


_WORD_RE = re.compile(r"\w+")
_CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")


def node_name_sign(node: str) -> int:
    """Product of the increase (+1) / decrease (-1) cues in a node's own name; 1 if none.
    "crop failure" -> -1, "price rise" -> +1, "price" -> 1."""
    lexicon = load_lexicon("ru" if _CYRILLIC_RE.search(node) else "en")
    sign = 1
    for word in _WORD_RE.findall(node.lower()):
        if word in lexicon.decrease:
            sign = -sign
    return sign


def _sign(polarities, path=()) -> str:
    """Chain sign; ``path`` (the chain's nodes) supplies the intermediate nodes' name cues."""
    if any(p == 0 for p in polarities):
        return UNKNOWN
    product = 1
    for p in polarities:
        product *= p
    for node in path[1:-1]:
        product *= node_name_sign(node)
    return POSITIVE if product > 0 else NEGATIVE


def _step(graph, a: str, b: str, config: InferenceConfig) -> Step:
    data = graph.g[a][b]
    hedged = bool(data.get("hedged", False))
    return Step(a, b, int(data.get("polarity", 0)), hedged,
                config.hedge_weight if hedged else 1.0, list(data.get("sources", [])))


def _confidence(steps, config: InferenceConfig) -> float:
    value = config.decay ** (len(steps) - 1)
    for step in steps:
        value *= step.confidence
    return value


def infer(graph, source: str, target: str, config: InferenceConfig | None = None) -> InferenceResult:
    config = config or InferenceConfig()
    result = InferenceResult(source=source, target=target)
    resolved = []
    for name in (source, target):
        node = graph.find_node(name) if name not in graph.g else name
        if node is None:
            result.warnings.append(f"node {name!r} is not in the graph")
        resolved.append(node)
    if None in resolved:
        return result
    source, target = resolved
    result.source, result.target = source, target
    if source == target:
        result.warnings.append("source and target are the same node")
        return result

    denied = lambda a, b: graph.g[a][b].get("negated", False)  # noqa: E731
    asserted = nx.subgraph_view(graph.g, filter_edge=lambda a, b: not denied(a, b))

    for path in nx.all_simple_paths(graph.g, source, target, cutoff=config.max_length):
        edges = list(zip(path, path[1:]))
        if any(denied(a, b) for a, b in edges):
            for a, b in edges:
                if denied(a, b):
                    _add_counter(result, (a, b), graph.g[a][b].get("sources", []), path)
            continue
        steps = [_step(graph, a, b, config) for a, b in edges]
        result.chains.append(Chain(path, _sign([s.polarity for s in steps], path),
                                   _confidence(steps, config), steps))
    result.chains.sort(key=lambda c: (-c.confidence, len(c.path), c.path))

    for chain in result.chains:     # denials of an edge that is asserted elsewhere
        for a, b in zip(chain.path, chain.path[1:]):
            _add_counter(result, (a, b), graph.g[a][b].get("negated_sources", []), chain.path)

    _summarize(result)
    _warn_conflict(result)
    _warn_cycles(result, asserted, config)
    return result


def _add_counter(result, edge, sentences, path):
    if sentences and all(c.edge != edge for c in result.counter_evidence):
        result.counter_evidence.append(CounterEvidence(edge, list(sentences), list(path)))


def _summarize(result: InferenceResult):
    if not result.chains:
        return
    known = {c.sign for c in result.chains} & {POSITIVE, NEGATIVE}
    result.sign = CONFLICT if len(known) == 2 else next(iter(known), UNKNOWN)
    pool = [c for c in result.chains if c.sign == result.sign] or result.chains
    best = pool[0]                      # chains are sorted best first
    result.confidence, result.path, result.evidence = best.confidence, best.path, best.evidence


def _warn_conflict(result: InferenceResult):
    if result.sign != CONFLICT:
        return
    pos = next(c for c in result.chains if c.sign == POSITIVE)
    neg = next(c for c in result.chains if c.sign == NEGATIVE)
    result.warnings.append(
        f"conflicting signs between {result.source} and {result.target}: "
        f"{' -> '.join(pos.path)} gives + (confidence {pos.confidence:.2f}), "
        f"{' -> '.join(neg.path)} gives - (confidence {neg.confidence:.2f})")


def _warn_cycles(result: InferenceResult, asserted, config: InferenceConfig):
    """Report cycles among the nodes that lie between source and target (bounded search)."""
    try:
        between = (nx.descendants(asserted, result.source) | {result.source}) & \
                  (nx.ancestors(asserted, result.target) | {result.target})
    except nx.NetworkXError:
        return
    cycles = nx.simple_cycles(asserted.subgraph(between), length_bound=config.max_length)
    for cycle in sorted(cycles, key=lambda c: (len(c), c)):
        start = cycle.index(min(cycle))
        cycle = cycle[start:] + cycle[:start]
        result.warnings.append(f"cycle: {' -> '.join(cycle + [cycle[0]])}")
