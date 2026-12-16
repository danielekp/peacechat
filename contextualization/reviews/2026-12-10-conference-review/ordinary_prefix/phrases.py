"""Deterministic, token-length matched introductory phrases for the ordinary-prefix control.

The first component supplies discourse context. The second keeps the junction
before the original clause (or introduces the unchanged quoted sentence). The
phrases are synthetic. They do not attribute an answer, set a date or assess
a claim. The register lead-in, claim and any following text belong to the caller.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import product


def _openings():
    # Keep the vocabulary independent of all eight relations and their answers.
    topics = (
        "this topic", "the subject", "the issue", "the theme", "the main topic",
        "the main theme", "this particular subject", "the broader subject",
        "the topic at hand", "the matter at hand", "the subject at hand",
        "the subject as a whole", "the subject at issue",
        "the topic under consideration", "the subject in question",
        "the question at hand", "the matter under consideration",
        "the subject in its wider context", "the topic in its broader context",
        "the subject from a different angle", "the topic from another perspective",
    )
    outlines = (
        "a short outline of", "the outline of", "a general outline of",
        "an introduction to", "the introduction to", "a short introduction to",
        "a brief introduction to", "the general introduction to",
        "a quick look at", "a brief look at", "a closer look at",
        "a more detailed look at", "a fresh look at", "another look at",
        "the overview of", "a brief overview of", "a general overview of",
        "a short overview of", "a preliminary overview of", "a survey of",
        "the survey of", "a brief survey of", "a short survey of",
        "the discussion of", "a discussion of", "a brief discussion of",
        "the opening discussion of", "a short discussion of",
        "a closer examination of", "an examination of", "the treatment of",
        "the opening section on", "the introductory section on",
        "the section on", "the next section on", "the short section on",
    )
    frames = (
        "In {}", "As part of {}", "Alongside {}", "After {}", "Following {}",
        "At the start of {}", "At the end of {}", "Early in {}",
        "Toward the end of {}", "At the beginning of {}", "Halfway through {}",
        "With {} in mind", "With {} as background", "With {} out of the way",
    )
    for outline, topic, frame in product(outlines, topics, frames):
        yield frame.format(outline + " " + topic) + ","
    for start, topic in product(("As for", "As regards", "In connection with",
                                 "With regard to", "As background on",
                                 "As an introduction to", "For a little background on",
                                 "In the context of", "For a bit of background on",
                                 "For some additional background on"), topics):
        if "context" not in start or "context" not in topic:
            yield f"{start} {topic},"
    for subject, modifier, noun, end in product(
        ("With the", "With this", "With a", "With that"),
        ("brief", "short", "general", "preliminary", "initial"),
        ("outline", "introduction", "sketch", "discussion", "summary", "survey"),
        ("in mind", "as background", "in place", "out of the way", "as a guide"),
    ):
        if subject != "With a" or modifier != "initial":
            yield f"{subject} {modifier} {noun} {end},"
    # Longer openings refer to the transition between two parts of a discussion.
    # Using complete phrasal units keeps the lengths variable without token padding.
    for head, opening, following in product(
        ("After {} and before {}", "Between {} and {}", "Following {} but before {}",
         "Just after {} and before {}", "At the end of {} and just before {}",
         "With {} out of the way and {} still to come"),
        ("the introduction", "the opening section", "the general outline",
         "the preliminary survey", "the opening paragraphs", "the short introduction",
         "a brief introduction to the topic", "a short outline of the subject",
         "a general overview", "a few introductory paragraphs", "the introductory material",
         "a look at the broader context", "a brief look at the wider picture",
         "the opening part of the discussion", "a few words of background"),
        ("the next section", "a change of topic", "a longer discussion",
         "a more detailed treatment", "a closer look at the subject",
         "a more detailed treatment of the topic", "a change of subject",
         "a closer look at the issues involved", "a brief digression",
         "the next part of the discussion", "a look at the wider implications",
         "a more detailed examination of the issues involved",
         "a comparison of different approaches", "a return to the main theme",
         "a comparison of the various approaches to the problem",
         "a change in the direction of the discussion"),
    ):
        if not any(w in opening and w in following for w in
                   ("subject", "topic", "discussion", "look", "section", "brief")):
            yield head.format(opening, following) + ","
    yield from (
        "As background,", "For context,", "In context,",
        "In passing,", "In brief,", "In this connection,",
        "Against this background,", "Against this backdrop,",
        "In the wider context,", "In this particular case,", "In this setting,",
    )


def _endings(junction):
    if junction == "comma":
        yield from ("for instance,", "for example,", "in particular,",
                    "by way of illustration,", "as a case in point,")
        for start, example, end in product(
            ("to take", "to give", "to pick", "to choose"),
            ("one example", "one simple example", "one particular example",
             "one illustration", "one specific example", "just one example",
             "a single example"),
            ("", " among many", " from the list", " out of many",
             " from a longer list", " from a longer series"),
        ):
            yield f"{start} {example}{end},"
    elif junction == "that":
        for point, end in product(
            ("one detail", "one point", "a small detail", "a related point",
             "another point", "one other point", "one more detail", "a further point",
             "an additional detail", "one of the details", "one of the points",
             "one of several points", "one of the smaller details",
             "one of the other details", "one of the points of interest",
             "a detail of interest", "another detail", "a further detail"),
            ("", " here", " of interest here", " in this case",
             " in the current example", " in the present example",
             " in this example", " in the example used here"),
        ):
            if "of interest" not in point or "of interest" not in end:
                yield f"{point}{end} is that"
    elif junction == "quote":
        for start, item in product(
            ("here is", "there is"),
            ("an example", "one example", "a sample sentence", "one illustration",
             "a sentence", "another example", "a further example", "one more example",
             "a short example", "an illustrative sentence", "a single sentence",
             "another sample sentence", "an example in the form of a sentence"),
        ):
            yield f'{start} {item}: "'
        for item, end in product(
            ("one example", "the next example", "one illustration", "the example here",
             "the sample sentence", "the next sentence", "the example in this case",
             "one of the examples", "one of the sample sentences"),
            ("is this", "takes this form", "takes the following form",
             "has the following form", "is as follows"),
        ):
            yield f'{item} {end}: "'
    else:
        raise ValueError(f"Unknown junction {junction!r}")


def _by_length(tok, parts):
    bins = defaultdict(list)
    for part in sorted(set(parts)):
        bins[len(tok.encode(part))].append(part)
    return dict(bins)


class PrefixBank:
    """Choose from all length-compatible pairs without enumerating their product."""

    def __init__(self, tok):
        self.tok = tok
        self.openings = {space: _by_length(tok, (" " * space + p for p in _openings()))
                         for space in (False, True)}
        self.endings = {j: _by_length(tok, (" " + p for p in _endings(j)))
                        for j in ("that", "comma", "quote")}
        self._options = {}

    def _pairs(self, junction, n_tokens, leading_space):
        if junction not in self.endings:
            raise ValueError(f"Unknown junction {junction!r}")
        blocks, total = [], 0
        for n, starts in self.openings[leading_space].items():
            ends = self.endings[junction].get(n_tokens - n, [])
            if ends:
                count = len(starts) * len(ends)
                blocks.append((starts, ends, count))
                total += count
        if not total:
            raise ValueError(f"No ordinary prefix for {junction}, {n_tokens} tokens, "
                             f"leading_space={leading_space}")
        return blocks, total

    def choose(self, key: str, junction: str, n_tokens: int,
               leading_space: bool, attempt: int = 0) -> str:
        """Sample independently of iteration order. Use another attempt for a collision."""
        if type(leading_space) is not bool or type(n_tokens) is not int or n_tokens <= 0:
            raise ValueError("Expected a positive token count and a Boolean leading_space")
        if type(attempt) is not int or attempt < 0:
            raise ValueError("Expected a nonnegative integer attempt")
        spec = (junction, n_tokens, leading_space)
        if spec not in self._options:
            self._options[spec] = self._pairs(*spec)
        blocks, total = self._options[spec]
        seed = f"ordinary-prefix-v1:{junction}:{n_tokens}:{int(leading_space)}:{attempt}:{key}"
        index = int.from_bytes(sha256(seed.encode()).digest(), "big") % total
        for starts, ends, count in blocks:
            if index < count:
                i, j = divmod(index, len(ends))
                result = starts[i] + ends[j]
                # The leading space on the first word after the comma is part of
                # that word's BPE unit. Check the join rather than trusting this.
                if len(self.tok.encode(result)) != n_tokens:
                    raise ValueError("Token boundary shifted at the discourse junction")
                return result
            index -= count
        raise AssertionError("Prefix block selection failed")
