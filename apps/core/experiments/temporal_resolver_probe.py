
from datetime import datetime
from time import perf_counter

from dateparser import DateDataParser


REFERENCE_DATE = datetime(2026, 12, 14, 12, 0)

EXPRESSIONS = [
    "el 24 de junio",
    "24 de junio",

    "hace tres años",
    "hace 3 años",

    "hace dos semanas",
    "hace 2 semanas",

    "hace cinco días",
    "hace 5 días",

    "año que viene",
    "el próximo año",
    "en 1 año",

    "la próxima semana",
    "el próximo mes",

    "el verano pasado",
    "verano pasado",

    "hace 6 meses",
    "hace 15 minutos",

    "diciembre",
    "enero",

    "2024",
    "2023",
]


def main():

    parser = DateDataParser(
        languages=["es"],
        settings={
            "RELATIVE_BASE": REFERENCE_DATE,
            "PREFER_DATES_FROM": "past",
        },
    )

    print("CELESTE - Temporal Resolver Probe")
    print(f"Fecha de referencia: {REFERENCE_DATE}")

    start_total = perf_counter()

    for expression in EXPRESSIONS:

        start = perf_counter()

        result = parser.get_date_data(expression)

        elapsed = perf_counter() - start

        print("\n" + "=" * 60)
        print(f"Expresion: {expression}")
        print(f"Fecha: {result.date_obj}")
        print(f"Periodo: {result.period}")
        print(f"Idioma: {result.locale}")
        print(f"Tiempo: {elapsed * 1000:.3f} ms")

    print("\n" + "=" * 60)

    print(
        f"Tiempo total: "
        f"{perf_counter() - start_total:.3f}s"
    )


if __name__ == "__main__":
    main()
