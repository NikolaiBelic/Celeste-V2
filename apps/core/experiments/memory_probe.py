import ollama
from math import sqrt
from time import perf_counter


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


memories = [
    "Claudia es la pareja actual de Nico.",
    "Claudia trabaja en un hospital.",
    "Claudia quiere cambiar de trabajo.",
    "Nico y Claudia están buscando una vivienda juntos.",
    "Nico y Claudia quieren viajar a Japón.",
    "Paula es hermana de Nico.",
    "Paula trabaja en una oficina.",
    "David es amigo de Nico.",
    "David trabaja en un hospital.",
    "Rocío fue pareja de Nico hace años.",
    "Rocío trabajaba en una farmacia.",
    "Kenya es el perro de Nico.",
    "Kenya pesa 16 kilos.",
    "Nico trabaja como desarrollador de software.",
    "Nico trabaja desde casa.",
    "A Nico le gustaría trabajar en ciberseguridad.",
    "Fernando es el padre de Nico.",
    "Fernando está jubilado.",
    "Eva es la madre de Nico.",
    "El videojuego favorito de Nico es Red Dead Redemption 2.",
]

queries = [
    "¿Dónde trabaja mi pareja?",
    "¿Tengo novia actualmente?",
    "¿Cómo se llamaba mi expareja?",
    "¿Cuánto pesa mi mascota?",
    "¿A qué se dedica mi hermana?",
    "¿En qué me gustaría trabajar?",
]


start = perf_counter()

memory_vectors = ollama.embed(
    model="bge-m3",
    input=memories,
).embeddings

print(f"Recuerdos: {len(memories)}")
print(f"Tiempo de indexación: {perf_counter() - start:.3f} s")


for query in queries:
    start = perf_counter()

    query_vector = ollama.embed(
        model="bge-m3",
        input=query,
    ).embeddings[0]

    results = sorted(
        [
            (cosine_similarity(query_vector, v), memory)
            for memory, v in zip(memories, memory_vectors)
        ],
        reverse=True,
    )[:3]

    print("\n" + "=" * 70)
    print(f"Consulta: {query}")
    print(f"Tiempo: {perf_counter() - start:.3f} s")
    print("-" * 70)

    for score, memory in results:
        print(f"{score:.4f} | {memory}")