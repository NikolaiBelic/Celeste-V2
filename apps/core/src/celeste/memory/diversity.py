def diversify_results(
    results: list[dict],
    limit: int = 5,
) -> list[dict]:

    if limit <= 0:
        raise ValueError("Result limit must be positive")

    selected = []
    seen = set()

    for result in results:

        content = result["content"].strip().casefold()

        key = (result["role"], content)

        if key in seen:
            continue

        seen.add(key)
        selected.append(result)

        if len(selected) >= limit:
            break

    return selected