from celeste.diagnostics.context import get_user_trace


def diversify_results(
    results: list[dict],
    limit: int = 5,
) -> list[dict]:

    if limit <= 0:
        raise ValueError("Result limit must be positive")

    selected = []
    seen = set()

    trace = (
        get_user_trace(results[0].get("users_id"))
        if results
        else None
    )

    if trace is not None and any(
        result.get("users_id") != trace.user_id
        for result in results
    ):

        trace = None

    duplicates = []
    processed = 0

    for result in results:

        processed += 1

        content = result["content"].strip().casefold()

        key = (result["role"], content)

        if key in seen:

            if trace is not None:

                duplicates.append(
                    result.get("message_id")
                )

            continue

        seen.add(key)
        selected.append(result)

        if len(selected) >= limit:
            break

    if trace is not None:

        trace.emit(
            "retrieval.diversity.completed",
            {
                "limit": limit,
                "selected_ids": [
                    result.get("message_id")
                    for result in selected
                ],
                "duplicate_ids": duplicates,
                "unexamined_ids": [
                    result.get("message_id")
                    for result in results[processed:]
                ],
            },
        )

    return selected
