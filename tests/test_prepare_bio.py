from data.prepare.bio import LABEL2ID, span_to_bio


class CharPieceTokenizer:
    """Tiny deterministic tokenizer stand-in: one character per piece plus specials."""
    def __call__(self, text, **kwargs):
        return {"input_ids": [0] + list(range(1, len(text) + 1)) + [0],
                "attention_mask": [1] * (len(text) + 2),
                "offset_mapping": [(0, 0)] + [(i, i + 1) for i in range(len(text))] + [(0, 0)]}


def _spans_from_labels(offsets, labels):
    result = {"CAUSE": None, "EFFECT": None}
    for label_id, kind in ((LABEL2ID["B-CAUSE"], "CAUSE"), (LABEL2ID["B-EFFECT"], "EFFECT")):
        idx = labels.index(label_id)
        covered = [offsets[idx]]
        i = idx + 1
        while i < len(labels) and labels[i] in (LABEL2ID[f"I-{kind}"], -100):
            if offsets[i] != (0, 0):
                covered.append(offsets[i])
            i += 1
        result[kind] = [covered[0][0], covered[-1][1]]
    return result


def test_char_spans_roundtrip_four_examples():
    examples = [
        ("Rain causes floods.", [0, 4], [12, 18]),
        ("Heat leads to crop loss.", [0, 4], [14, 23]),
        ("The power outage stopped trains.", [4, 16], [24, 30]),
        ("Stress causes stress again.", [0, 6], [14, 20]),
    ]
    for sentence, cause, effect in examples:
        encoded, labels = span_to_bio(sentence, cause, effect, CharPieceTokenizer())
        assert _spans_from_labels(encoded["offset_mapping"], labels) == {"CAUSE": cause, "EFFECT": effect}
        assert labels[0] == labels[-1] == -100
