import json

import networkx as nx

GRAPH_FORMAT = "causal-graph"
GRAPH_VERSION = 2


def _merge_polarity(old: int, new: int) -> int:
    """Keep a known sign over an unknown one; conflicting known signs become unknown (0)."""
    if new == 0 or new == old:
        return old
    return new if old == 0 else 0


class CausalGraph:
    """Directed graph of explicit causal relations extracted from text.

    Every edge keeps the attributes of the relation it stands for:

    * ``relation``: always ``"CAUSES"``
    * ``sources``: the sentences that support the edge as stored (if ``negated`` is True they are
      the sentences that deny the relation)
    * ``polarity``: +1 strengthens the effect, -1 weakens it, 0 unknown
    * ``negated``: the text denies the relation ("does not cause"); such edges are skipped by path search
    * ``hedged``: every supporting sentence qualifies the relation ("may cause")
    * ``negated_sources``: sentences that deny a relation which is otherwise asserted
    """

    def __init__(self):
        self.g = nx.DiGraph()
        # Entity resolution (src/entity_resolution.py). Neither structure takes part in path search.
        self.aliases: dict[str, str] = {}      # merged surface form -> node label
        self.uncertain = nx.Graph()            # MAYBE_SAME_AS links between separate nodes

    def add_alias(self, alias: str, node: str) -> None:
        if alias != node:
            self.aliases[alias] = node

    def add_uncertain(self, a: str, b: str, score: float) -> None:
        """Record that two nodes may be the same entity without merging them."""
        if a != b:
            self.uncertain.add_edge(a, b, relation="MAYBE_SAME_AS", score=float(score))

    def uncertain_links(self) -> list[dict]:
        """Each link once, endpoints in alphabetical order."""
        return [{"a": min(a, b), "b": max(a, b), "score": d["score"]}
                for a, b, d in self.uncertain.edges(data=True)]

    def add_relation(self, rel):
        """Add a relation while retaining every sentence that supports it.

        Several sentences can state the same (cause, effect). A single edge cannot hold both a
        statement and its denial, so an assertion wins over a denial: denying sentences are then
        kept in ``negated_sources``. ``polarity`` merges to the known sign (unknown on conflict) and
        ``hedged`` stays True only while every supporting sentence is hedged.
        """
        polarity = getattr(rel, "polarity", 0)
        negated = getattr(rel, "negated", False)
        hedged = getattr(rel, "hedged", False)
        if not self.g.has_edge(rel.cause, rel.effect):
            self.g.add_edge(rel.cause, rel.effect, relation="CAUSES", sources=[rel.sentence],
                            polarity=polarity, negated=negated, hedged=hedged, negated_sources=[])
            return
        edge = self.g[rel.cause][rel.effect]
        if negated == edge.get("negated", False):
            if rel.sentence not in edge["sources"]:
                edge["sources"].append(rel.sentence)
            edge["polarity"] = _merge_polarity(edge.get("polarity", 0), polarity)
            edge["hedged"] = edge.get("hedged", False) and hedged
        elif negated:  # an asserted edge meets a denial
            denials = edge.setdefault("negated_sources", [])
            if rel.sentence not in denials:
                denials.append(rel.sentence)
        else:  # a denied edge meets an assertion: the assertion wins, the denials are kept
            denials = edge.get("negated_sources", [])
            edge["negated_sources"] = denials + [s for s in edge["sources"] if s not in denials]
            edge.update(sources=[rel.sentence], polarity=polarity, negated=False, hedged=hedged)

    def find_node(self, query: str):
        """Resolve an exact node first, then a merged alias, then a unique token-subset match."""
        normalized = " ".join(query.lower().split())
        if normalized in self.g:
            return normalized
        if self.aliases.get(normalized) in self.g:
            return self.aliases[normalized]
        words = set(normalized.split())
        matches = [node for node in self.g.nodes if words and words <= set(node.split())]
        return matches[0] if len(matches) == 1 else None

    # ---- serialization -------------------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-ready dict. Version 2 adds polarity, negated, hedged and negated_sources to the
        version 1 edge fields (cause, effect, relation, sources), which are unchanged."""
        edges = []
        for cause, effect, data in self.g.edges(data=True):
            edges.append({
                "cause": cause, "effect": effect,
                "relation": data.get("relation", "CAUSES"),
                "sources": list(data.get("sources", [])),
                "polarity": data.get("polarity", 0),
                "negated": data.get("negated", False),
                "hedged": data.get("hedged", False),
                "negated_sources": list(data.get("negated_sources", [])),
            })
        # "aliases" and "uncertain" are optional additions to version 2; readers without them ignore them.
        return {"format": GRAPH_FORMAT, "version": GRAPH_VERSION, "edges": edges,
                "aliases": dict(sorted(self.aliases.items())),
                "uncertain": sorted(self.uncertain_links(), key=lambda l: (l["a"], l["b"]))}

    @classmethod
    def from_dict(cls, data):
        """Load a graph written by any version. Fields missing in older files get defaults
        (polarity 0, negated False, hedged False, no negated_sources); unknown fields are ignored.
        A bare list of edge dicts is accepted as well."""
        if isinstance(data, dict):
            version = data.get("version", 1)
            if version > GRAPH_VERSION:
                raise ValueError(f"graph version {version} is newer than supported ({GRAPH_VERSION})")
            edges = data.get("edges", [])
        else:
            edges = data
        graph = cls()
        if isinstance(data, dict):
            graph.aliases = dict(data.get("aliases", {}))
            for link in data.get("uncertain", []):
                graph.add_uncertain(link["a"], link["b"], link.get("score", 0.0))
        for edge in edges:
            graph.g.add_edge(
                edge["cause"], edge["effect"],
                relation=edge.get("relation", "CAUSES"),
                sources=list(edge.get("sources", [])),
                polarity=int(edge.get("polarity", 0)),
                negated=bool(edge.get("negated", False)),
                hedged=bool(edge.get("hedged", False)),
                negated_sources=list(edge.get("negated_sources", [])),
            )
        return graph

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
