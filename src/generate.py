def answer(chains) -> str:
    """Render the shortest reasoning chain and cite its source sentences."""
    if not chains:
        return "No causal link found in the text."
    best = chains[0]
    path = best["path"]
    if len(path) == 2:
        text = f"{path[0]} directly causes {path[1]}."
    else:
        middle = ", ".join(path[1:-1])
        text = f"{path[0]} indirectly causes {path[-1]}, through {middle}."
    lines = [text, "Evidence:"]
    index = 1
    for sources in best["evidence"]:
        for source in sources:
            lines.append(f"  {index}. {source}")
            index += 1
    return "\n".join(lines)
