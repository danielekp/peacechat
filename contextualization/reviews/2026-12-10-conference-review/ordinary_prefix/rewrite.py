"""Replace only the reporting words of a verified X insertion in a packed token row."""
from collections import Counter
import hashlib

import numpy as np

from ctx.exposure import char_spans_to_token_spans, token_byte_table
from ctx.templates import REGISTER_LEADINS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def junction_of(text):
    if text.endswith(" that"):
        return "that"
    if text.endswith(","):
        return "comma"
    if text.endswith((': "', ', "')):
        return "quote"
    raise ValueError("Unexpected X junction")


class Rewriter:
    """One deterministic pass in packed row order. Never re-pad or shift a claim."""

    def __init__(self, tok, bank):
        self.tok = tok
        self.bank = bank
        self.byte_table = token_byte_table(tok)
        self.space_ids = tok.encode(" ")
        self.separate_spaces = 0
        self.original = set()
        self.replacements = set()
        self.seen = set()
        self.counts = Counter()
        self.lengths = Counter()
        self.changed = 0
        self.examples = {}
        self.last = (-1, 0)
        self.rows = set()

    def edit(self, src, mask, slot, item):
        """Return a sparse patch in row coordinates. Validate against the actual X tokens."""
        tok = self.tok
        fid, occ = slot["fact_id"], slot["occurrence"]
        key = f"{fid}:{occ}"
        row = slot["row_index"]
        start, stop = slot["insert_tok_start"], slot["insert_tok_end"]
        claim, end = slot["claim_tok_start"], slot["claim_tok_end"]
        require((row, start) >= self.last, f"Overlapping or unordered inserts at {key}")
        self.last = (row, stop)
        require(slot["status"] == "complete" and slot["arm"] == item["arm"] == "X"
                and item["rendering_id"] == key and int(item["doc_index"]) == slot["doc_index"],
                f"Wrong placement for {key}")
        require(0 <= slot["row_offset_start"] < start < claim < end <= stop
                <= slot["row_offset_end"] <= len(src) and np.all(mask[start:stop] == 1),
                f"Incomplete insert or mask at {key}")

        text = item["insert_text"]
        old_ids = src[start:stop].tolist()
        decoded = tok.decode(old_ids)
        require(decoded in (text, " " + text) and tok.encode(decoded) == old_ids,
                f"Stored insertion differs from original tokenization at {key}")
        extra = len(decoded) - len(text)
        register = REGISTER_LEADINS[int(item["register_index"])]
        require(text.startswith(register), f"Wrong register at {key}")
        lead = len(register.rstrip())
        front = decoded[:extra + lead] if lead else ""
        offset = int(item["insert_char_start"])
        a = extra + int(item["claim_char_start"]) - offset
        b = extra + int(item["claim_char_end"]) - offset
        require(len(front) < a < b <= len(decoded), f"Invalid claim boundaries at {key}")
        # Match the packer's byte-overlap rule. A separate space immediately
        # before the first letter is outside the recorded claim token span.
        span, = char_spans_to_token_spans(decoded, old_ids, [(a, b)], self.byte_table,
                                          bos_prepended=False)
        require(span == (claim - start, end - start), f"Stored claim span differs at {key}")
        old = decoded[len(front):a].rstrip(" ")
        junction = junction_of(old)
        tail = decoded[len(front)+len(old):]
        require(tail == ("" if junction == "quote" else " ") + decoded[a:],
                f"Unexpected claim join at {key}")
        front_ids, prefix_ids, tail_ids = tok.encode(front), tok.encode(old), tok.encode(tail)
        left = start + len(front_ids)
        size = len(prefix_ids)
        right = left + size
        # Keep the entire tail (including any standalone separator) in place.
        require(size > 0 and front_ids + prefix_ids + tail_ids == old_ids
                and (right == claim or (junction != "quote" and right + 1 == claim
                                        and src[right:claim].tolist() == self.space_ids)),
                f"X prefix not separable at {key}")
        lead_space = old.startswith(" ")
        # A per-occurrence key uses no candidate, score or outcome. Prefer new phrases
        # across the corpus, requiring distinct prefixes for every occurrence of a fact.
        for attempt in range(128):
            new = self.bank.choose(key, junction, size, lead_space, attempt)
            norm = new.strip()
            if (fid, norm) in self.seen or (attempt < 24 and norm in self.replacements):
                continue
            require(new.startswith(" ") == lead_space and junction_of(new) == junction and norm != old.strip(),
                    f"Invalid control preamble at {key}")
            ids = tok.encode(new)
            revised = front + new + tail
            if (len(ids) == size and tok.encode(revised) == front_ids + ids + tail_ids
                    and tok.decode(ids) == new):
                break
        else:
            raise ValueError(f"No valid control at {key}: {junction}, {size} tokens")
        self.original.add(old.strip())
        self.replacements.add(norm)
        self.seen.add((fid, norm))
        self.lengths[size] += 1
        self.counts[junction] += 1
        self.separate_spaces += claim - right
        self.changed += sum(x != y for x, y in zip(prefix_ids, ids, strict=True))
        self.rows.add(row)
        # One example per original wrapper, selected by hash before any model scoring.
        wrapper = int(item["wrapper_index"])
        priority = hashlib.sha256(key.encode()).hexdigest()
        if wrapper not in self.examples or priority < self.examples[wrapper][0]:
            self.examples[wrapper] = priority, dict(wrapper=wrapper, junction=junction, tokens=size,
                                                     X=text, O=revised[extra:])
        return dict(fact_id=fid, occurrence=occ, row=row, start=left, stop=right,
                    junction=junction, prefix=new, tokens=ids)

    def report(self):
        return dict(occurrences=sum(self.counts.values()), modified_rows=len(self.rows),
                    standalone_claim_spaces=self.separate_spaces,
                    tokens_replaced=int(self.changed), junctions=dict(self.counts),
                    length_histogram=dict(sorted(self.lengths.items())),
                    distinct_prefixes_X=len(self.original), distinct_prefixes_O=len(self.replacements),
                    distinct_within_fact_O=len(self.seen),
                    examples=[self.examples[k][1] for k in sorted(self.examples)])
