from celeste.diagnostics.context import emit_trace


import re

from datetime import datetime, timedelta

from dateparser import DateDataParser


NUMBERS = {
    "un": "1",
    "uno": "1",
    "una": "1",
    "dos": "2",
    "tres": "3",
    "cuatro": "4",
    "cinco": "5",
    "seis": "6",
    "siete": "7",
    "ocho": "8",
    "nueve": "9",
    "diez": "10",
}


class TemporalResolver:

    def normalize(self, expression: str) -> str:

        expression = expression.strip().lower()

        for word, number in NUMBERS.items():

            expression = re.sub(
                rf"\b{word}\b",
                number,
                expression,
            )

        expression = re.sub(
            r"^(el|la)\s+(?=\d)",
            "",
            expression,
        )

        return expression

    def resolve(
        self,
        expression: str | None,
        reference: datetime | None = None,
    ) -> tuple[str, str] | None:

        if not expression or not expression.strip():

            emit_trace(
                "retrieval.temporal.skipped",
                {"reason": "no_expression"},
            )

            return None

        reference = reference or datetime.now()

        normalized = self.normalize(expression)

        emit_trace(
            "retrieval.temporal.started",
            {
                "expression": expression,
                "normalized": normalized,
                "reference": reference.isoformat(),
                "prefer_dates_from": "past",
            },
        )

        parser = DateDataParser(
            languages=["es"],
            settings={
                "RELATIVE_BASE": reference,
                "PREFER_DATES_FROM": "past",
            },
        )

        result = parser.get_date_data(normalized)

        if result.date_obj is None:

            emit_trace(
                "retrieval.temporal.unresolved",
                {
                    "expression": expression,
                    "reason": "no_date",
                },
            )

            return None

        resolved = result.date_obj.date()

        if result.period == "day":

            start = resolved
            end = start + timedelta(days=1)

        elif result.period == "week":

            start = resolved - timedelta(
                days=resolved.weekday()
            )

            end = start + timedelta(days=7)

        elif result.period == "month":

            start = resolved.replace(day=1)

            if start.month == 12:

                end = start.replace(
                    year=start.year + 1,
                    month=1,
                )

            else:

                end = start.replace(
                    month=start.month + 1
                )

        elif result.period == "year":

            start = resolved.replace(
                month=1,
                day=1,
            )

            end = start.replace(
                year=start.year + 1
            )

        else:

            emit_trace(
                "retrieval.temporal.unresolved",
                {
                    "expression": expression,
                    "reason": "unsupported_period",
                    "period": result.period,
                },
            )

            return None

        emit_trace(
            "retrieval.temporal.resolved",
            {
                "expression": expression,
                "period": result.period,
                "date_from": start.isoformat(),
                "date_to": end.isoformat(),
            },
        )

        return start.isoformat(), end.isoformat()
