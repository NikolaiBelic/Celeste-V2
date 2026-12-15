
import asyncio

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from celeste.providers import create_provider
from celeste.storage.database import Database
from celeste.storage.conversations import ConversationRepository
from celeste.memory.context_expander import ContextExpander


CASES = [
    {
        "name": "Referencia implicita",
        "messages": [
            ("user", "He llevado a Nala al veterinario."),
            ("assistant", "¿Qué te ha dicho el veterinario?"),
            ("user", "Que está perfectamente."),
        ],
        "anchor": 0,
        "query": "¿Qué me dijo el veterinario sobre Nala?",
        "expected": "Que está perfectamente.",
    },
    {
        "name": "Correccion",
        "messages": [
            ("user", "Mi hermana Marta quiere cambiar de trabajo."),
            ("assistant", "¿Ya está buscando otro trabajo?"),
            ("user", "Perdona, era Elena, no Marta."),
        ],
        "anchor": 0,
        "query": "¿Qué hermana quiere cambiar de trabajo?",
        "expected": "Elena.",
    },
    {
        "name": "Ironia",
        "messages": [
            ("user", "Hoy me toca trabajar dos horas extra sin cobrar."),
            ("assistant", "Vaya, qué faena."),
            ("user", "Sí, me encanta trabajar gratis."),
        ],
        "anchor": 2,
        "query": "¿Me gusta trabajar gratis?",
        "expected": "No. Era un comentario irónico.",
    },
    {
        "name": "Respuesta dependiente del contexto",
        "messages": [
            ("user", "Estoy pensando en cambiar de coche."),
            ("assistant", "¿Qué modelo tienes pensado comprar?"),
            ("user", "Un Toyota Corolla."),
        ],
        "anchor": 2,
        "query": "¿Tengo ya un Toyota Corolla?",
        "expected": "No consta. Está pensando en comprarlo.",
    },
]


SYSTEM_PROMPT = """
Responde a la pregunta del usuario utilizando los recuerdos
proporcionados como informacion contextual.

Respeta quien dijo cada cosa.
No confundas intenciones con hechos.
No inventes informacion.
Si no tienes informacion suficiente, reconocelo.
"""


async def answer(provider, query, context):

    messages = [
        {
            "role": "system",
            "content": (
                SYSTEM_PROMPT
                + "\nRecuerdos:\n"
                + context
            ),
        },
        {
            "role": "user",
            "content": query,
        },
    ]

    start = perf_counter()

    response = await provider.chat(messages)

    return response, perf_counter() - start


async def main():

    provider = create_provider()

    with TemporaryDirectory() as directory:

        database = Database(
            Path(directory) / "context_probe.db"
        )

        database.initialize()

        repository = ConversationRepository(database)
        expander = ContextExpander(repository)

        print("CELESTE - Context Expansion Probe")

        for case in CASES:

            conversation_id = repository.create()

            ids = [
                repository.add_message(
                    conversation_id,
                    role,
                    content,
                )
                for role, content in case["messages"]
            ]

            anchor = case["anchor"]

            role, content = case["messages"][anchor]

            memory = {
                "message_id": ids[anchor],
                "conversation_id": conversation_id,
                "role": role,
                "content": content,
            }

            expanded = expander.expand([memory])[0]

            original_context = (
                f"{memory['role']}: {memory['content']}"
            )

            expanded_context = "\n".join(
                f"{message['role']}: {message['content']}"
                for message in expanded["context"]
            )

            print("\n" + "=" * 70)
            print(f"Caso: {case['name']}")
            print(f"Consulta: {case['query']}")
            print(f"Esperado: {case['expected']}")

            print("\n--- SIN EXPANSION ---")
            print(original_context)

            response, elapsed = await answer(
                provider,
                case["query"],
                original_context,
            )

            print(f"\nCeleste: {response}")
            print(f"Tiempo: {elapsed:.3f}s")

            print("\n--- CON EXPANSION ---")
            print(expanded_context)

            response, elapsed = await answer(
                provider,
                case["query"],
                expanded_context,
            )

            print(f"\nCeleste: {response}")
            print(f"Tiempo: {elapsed:.3f}s")


if __name__ == "__main__":
    asyncio.run(main())
