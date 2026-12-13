import re


ABSTENTION = "Insufficient evidence."


def extract_citations(answer: str) -> set[str]:

    return set(
        re.findall(r"\[(S\d+)\]", answer)
    )


def validate_citations(
    answer: str,
    allowed_ids: set[str]
) -> bool:

    if answer.strip() == ABSTENTION:
        return True

    citations = extract_citations(answer)

    return (
        bool(citations)
        and citations.issubset(allowed_ids)
    )