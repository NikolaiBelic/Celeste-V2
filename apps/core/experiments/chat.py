import asyncio
import logging
import sqlite3

from time import perf_counter

from celeste.config import load_settings
from celeste.core.assistant import Celeste
from celeste.providers import LLMProvider, create_provider
from celeste.storage.central import CentralDatabase

from celeste.users.models import User, UserSetupState
from celeste.users.repository import UserRepository
from celeste.users.service import UserService

from celeste.memory.manager import MemoryManager
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.recall import MemoryRecall
from celeste.memory.episodic.indexer import MemoryIndexer
from celeste.memory.episodic.retriever import MemoryRetriever
from celeste.memory.episodic.context_expander import ContextExpander
from celeste.memory.episodic.context_selector import ContextSelector
from celeste.memory.retrieval.planner import QueryPlanner
from celeste.memory.episodic.text_search import TextSearch
from celeste.memory.episodic.hybrid_search import HybridSearch

from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.evidence_repository import EvidenceRepository
from celeste.memory.semantic.embedding_repository import SemanticEmbeddingRepository
from celeste.memory.semantic.vector_search import SemanticVectorSearch
from celeste.memory.semantic.text_search import SemanticTextSearch
from celeste.memory.semantic.hybrid_search import SemanticHybridSearch
from celeste.memory.semantic.recall import SemanticRecall
from celeste.memory.semantic.extractor import SemanticExtractor
from celeste.memory.semantic.indexer import SemanticIndexer
from celeste.memory.semantic.learning_repository import LearningRepository
from celeste.memory.semantic.learning import LearningService

from celeste.embeddings.ollama import OllamaEmbeddingProvider


logger = logging.getLogger(__name__)


def show_users(repository: UserRepository) -> list[User]:

    users = repository.get_all()

    print("\nUsuarios registrados:")

    for index, user in enumerate(users, start=1):

        role = (
            "Administrador"
            if user.is_admin
            else "Usuario"
        )

        print(
            f"[{index}] {user.display_name} "
            f"| {role} | {user.id}"
        )

    return users


def select_user(repository: UserRepository) -> User:

    users = show_users(repository)

    if not users:
        raise RuntimeError("No registered users")

    while True:

        selection = input(
            "\nSelecciona un usuario: "
        ).strip()

        try:
            index = int(selection)
        except ValueError:
            print("Selección inválida.")
            continue

        if 1 <= index <= len(users):
            return users[index - 1]

        print("Usuario inexistente.")


def build_assistant(
    user: User,
    memory_manager: MemoryManager,
    provider: LLMProvider,
    embeddings: OllamaEmbeddingProvider,
    learning_provider: LLMProvider | None = None,
) -> Celeste:

    database = memory_manager.for_user(user.id)

    repository = EpisodicRepository(database)
    embedding_repository = EmbeddingRepository(database)

    search = VectorSearch(database)

    text_search = TextSearch(database)

    hybrid_search = HybridSearch(
        search,
        text_search,
    )

    planner = QueryPlanner(provider)

    retriever = MemoryRetriever(
        search,
        hybrid_search=hybrid_search,
    )

    context_expander = ContextExpander(
        repository,
        before=2,
        after=2,
    )

    context_selector = ContextSelector(
        context_limit=10,
    )

    memory = MemoryRecall(
        embeddings,
        search,
        planner=planner,
        retriever=retriever,
        context_expander=context_expander,
        context_selector=context_selector,
    )

    indexer = MemoryIndexer(
        embeddings,
        embedding_repository,
    )

    semantic_repository = SemanticRepository(database)

    semantic_embedding_repository = SemanticEmbeddingRepository(
        database
    )

    semantic_evidence = EvidenceRepository(database)

    semantic_search = SemanticHybridSearch(
        SemanticVectorSearch(database),
        SemanticTextSearch(database),
    )

    semantic_memory = SemanticRecall(
        embeddings,
        semantic_search,
        semantic_evidence,
    )

    learning = None

    if learning_provider is not None:

        semantic_indexer = SemanticIndexer(
            embeddings,
            semantic_embedding_repository,
        )

        learning = LearningService(
            episodic=repository,
            semantic=semantic_repository,
            learning=LearningRepository(database),
            extractor=SemanticExtractor(learning_provider),
            indexer=semantic_indexer,
        )

    return Celeste(
        provider=provider,
        repository=repository,
        memory=memory,
        indexer=indexer,
        memory_limit=5,
        semantic_memory=semantic_memory,
        semantic_memory_limit=5,
        learning=learning,
    )


def show_active_user(
    user: User,
    celeste: Celeste,
) -> None:

    print("\n" + "-" * 60)
    print(f"Usuario activo: {user.display_name}")
    print(f"UUID: {user.id}")
    print(f"Memoria: {celeste.database.path}")
    print("-" * 60)


async def main():

    settings = load_settings()

    if not settings.is_dev:
        raise RuntimeError(
            "Experimental chat is only available in DEV"
        )

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    logging.getLogger("celeste").setLevel(
        settings.log_level
    )

    central_database = CentralDatabase(
        settings.database_path
    )

    central_database.initialize()

    user_repository = UserRepository(
        central_database
    )

    memory_manager = MemoryManager(
        central_database,
        settings.memory_dir,
    )

    user_service = UserService(
        user_repository,
        memory_manager,
    )

    setup_state = user_service.get_setup_state()

    print("=" * 60)
    print("CELESTE V3")
    print(f"Entorno: {settings.environment.upper()}")
    print(f"Base central: {settings.database_path}")
    print(f"Memorias: {settings.memory_dir}")
    print(f"Nivel de logging: {settings.log_level}")
    print("=" * 60)

    if setup_state == UserSetupState.INITIAL_SETUP_REQUIRED:

        print("\nPrimera inicialización de Celeste.")
        print("El primer usuario será el administrador.")

        while True:

            display_name = input(
                "Nombre o apodo: "
            ).strip()

            if display_name:
                break

            print("El nombre no puede estar vacío.")

        active_user = user_service.register_initial_admin(
            display_name
        )

        print(
            f"\nAdministrador registrado: "
            f"{active_user.display_name}"
        )

    elif setup_state == UserSetupState.ADMIN_RECOVERY_REQUIRED:

        raise RuntimeError(
            "Administrator recovery is required"
        )

    else:

        active_user = select_user(user_repository)

    provider = create_provider(
        "ollama",
        model="gemma4:12b",
        think=False,
        temperature=0.7,
        num_ctx=4096,
        keep_alive="10m",
    )

    learning_provider = create_provider(
        "ollama",
        model="gemma4:12b",
        think=False,
        temperature=0,
        num_ctx=4096,
        num_predict=2048,
        keep_alive="10m",
    )

    embeddings = OllamaEmbeddingProvider()

    celeste = build_assistant(
        active_user,
        memory_manager,
        provider,
        embeddings,
        learning_provider=learning_provider,
    )

    show_active_user(active_user, celeste)

    print(
        "Comandos: /users, /register, /switch, /exit"
    )

    while True:

        message = input(
            f"\nTú ({active_user.display_name}): "
        ).strip()

        if not message:
            continue

        if message == "/exit":
            await celeste.flush_learning()
            break

        if message == "/users":

            show_users(user_repository)
            continue

        if message == "/register":

            display_name = input(
                "Nombre del nuevo usuario: "
            ).strip()

            try:

                user = user_service.register_user(
                    display_name
                )

                print(
                    f"\nUsuario registrado: {user.display_name}"
                )

                print(f"UUID: {user.id}")

            except (
                ValueError,
                RuntimeError,
                OSError,
                sqlite3.Error,
            ) as error:

                print(
                    f"\nNo se pudo completar el registro: "
                    f"{error}"
                )

            continue

        if message == "/switch":

            await celeste.flush_learning()

            try:

                selected_user = select_user(
                    user_repository
                )

                selected_assistant = build_assistant(
                    selected_user,
                    memory_manager,
                    provider,
                    embeddings,
                    learning_provider=learning_provider,
                )

            except (
                ValueError,
                RuntimeError,
                OSError,
                sqlite3.Error,
            ) as error:

                print(
                    f"\nNo se pudo abrir la memoria: {error}"
                )

                continue

            active_user = selected_user
            celeste = selected_assistant

            show_active_user(
                active_user,
                celeste,
            )

            continue

        if message.startswith("/"):

            print("Comando desconocido.")
            continue

        start = perf_counter()

        try:

            response = await celeste.respond(message)

        except Exception as error:

            logger.exception(
                "Assistant response failed | User=%s",
                active_user.id,
            )

            print(f"\nError: {error}")
            continue

        elapsed = perf_counter() - start

        print(f"\nCeleste: {response}")
        print(f"\n[Response: {elapsed:.3f} s]", flush=True)

        await celeste.flush_learning()


if __name__ == "__main__":

    try:
        asyncio.run(main())

    except (KeyboardInterrupt, EOFError):
        print("\nCeleste finalizada.")
