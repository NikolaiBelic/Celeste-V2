# Celeste V3 — Core Architecture

## 1. Objetivo

Construir un core cognitivo modular, escalable, mantenible e independiente de la interfaz y del dispositivo donde se ejecute.

La aplicación de escritorio es la prioridad actual. Las futuras implementaciones para otros dispositivos deberán reutilizar el mismo core siempre que las capacidades del hardware lo permitan.

## 2. Principios arquitectónicos

- Alta cohesión y bajo acoplamiento.
- Responsabilidad única.
- Separación entre lógica cognitiva, infraestructura e interfaces.
- Proveedores de inteligencia artificial intercambiables.
- Independencia del sistema operativo y del hardware cuando sea posible.
- Aislamiento de datos y memorias por usuario.
- Testabilidad de los componentes.
- Evolución progresiva sin abstracciones prematuras.

## 3. Estructura actual

```text
apps/core/src/celeste/
├── config/
│   └── settings.py
├── core/
│   └── assistant.py
├── embeddings/
│   ├── ollama.py
│   └── similarity.py
├── memory/
│   ├── episodic/
│   │   ├── context_expander.py
│   │   ├── context_selector.py
│   │   ├── diversity.py
│   │   ├── embedding_repository.py
│   │   ├── hybrid_search.py
│   │   ├── indexer.py
│   │   ├── recall.py
│   │   ├── repository.py
│   │   ├── retriever.py
│   │   ├── text_search.py
│   │   └── vector_search.py
│   ├── retrieval/
│   │   ├── planner.py
│   │   └── temporal.py
│   └── semantic/
├── providers/
│   ├── base.py
│   ├── factory.py
│   ├── fake.py
│   ├── gemini.py
│   └── ollama.py
└── storage/
    └── database.py
```

Los archivos `__init__.py` se omiten del árbol por legibilidad.

## 4. Responsabilidades

| Módulo | Responsabilidad |
|---|---|
| `config` | Configuración centralizada y entornos de ejecución. |
| `core` | Orquestación del asistente y sus componentes. |
| `embeddings` | Generación de embeddings y operaciones vectoriales reutilizables. |
| `memory.episodic` | Persistencia, indexación y recuperación de mensajes episódicos. |
| `memory.semantic` | Futuro aprendizaje, persistencia y recuperación de observaciones semánticas. |
| `memory.retrieval` | Componentes de recuperación reutilizables entre memorias. |
| `providers` | Abstracción e implementación de proveedores LLM. |
| `storage` | Infraestructura SQLite, conexiones, inicialización y migraciones. |

Los repositorios específicos de cada dominio deben permanecer dentro del módulo al que pertenecen.

## 5. Evolución prevista

Los siguientes módulos se incorporarán cuando exista una necesidad funcional:

- `users`: identidad y gestión de usuarios.
- `memory.consolidated`: conocimiento consolidado.
- `dreaming`: investigación, interpretación y consolidación de memorias.
- `tools`: ejecución controlada de acciones.
- `security`: autenticación, autorización y protección de datos.
- `audio`: procesamiento e interacción por voz.
- `scheduler`: tareas programadas, alarmas y recordatorios.
- `devices`: integraciones específicas de dispositivos.

Esta lista representa una dirección arquitectónica, no una estructura definitiva ni un compromiso de implementación.

El motor de dreaming será independiente de las memorias que consulta y consolida.

## 6. Entornos

Celeste dispone de dos entornos independientes:

| Entorno | Base de datos | Logging |
|---|---|---|
| DEV | `celeste_test.db` | DEBUG |
| PROD | `celeste.db` | INFO |

La selección se realiza mediante `CELESTE_ENV`.

Ambos entornos utilizan el mismo código y esquema de persistencia, pero mantienen sus datos separados.

## 7. Tests

La estructura de tests debe reflejar la organización de los módulos del core.

```text
tests/unit/
├── config/
├── core/
├── embeddings/
├── memory/
│   ├── episodic/
│   └── retrieval/
└── providers/
```

Los tests utilizan bases de datos temporales e independientes de DEV y PROD.

Cada refactorización debe validarse mediante la suite completa antes de introducir cambios funcionales adicionales.

## 8. Estado inicial

Fecha: 16 de diciembre de 2026.

- Reorganización del código fuente completada.
- Imports actualizados.
- Tests reorganizados.
- 219 tests superados.
- Una advertencia de depreciación procedente de Google GenAI.
- Comportamiento episódico anterior conservado.
- Nuevo esquema SQLite documentado, pendiente de implementación.
- Sistema multiusuario pendiente de implementación.
- Memoria semántica pendiente de implementación.
- Dreaming pendiente de diseño e implementación.

## 9. Documentación relacionada

- [Arquitectura de la base de datos](database.md)
