import networkx as nx


def find_chains(graph, source: str, target: str, include_negated: bool = False):
    """Return grounded simple paths from source to target, shortest first.

    Edges the text denies ("X does not cause Y") are not causal links and are skipped unless
    ``include_negated`` is set.
    """
    if source not in graph.g or target not in graph.g:
        return []
    view = graph.g
    if not include_negated:
        view = nx.subgraph_view(graph.g, filter_edge=lambda a, b: not graph.g[a][b].get("negated", False))
    chains = []
    for path in nx.all_simple_paths(view, source, target):
        evidence = [graph.g[a][b]["sources"] for a, b in zip(path, path[1:])]
        chains.append({"path": path, "evidence": evidence})
    chains.sort(key=lambda chain: (len(chain["path"]), chain["path"]))
    return chains
