from src.preprocess import parse
from src.extract import extract_relations

sentences = [
    "Drought leads to crop failure. Crop failure causes prices to rise.",
    "Heavy rain causes floods.",
    "Smoking can lead to lung cancer.",
    "Floods destroyed the crops.",
    "Prices rose because of the crop failure.",
    "The crop failure was caused by drought.",
]

for s in sentences:
    print("\n>>", s)
    for r in extract_relations(parse(s)):
        print(f"   {r.cause!r} -> {r.effect!r}")