# Celeste V3 — Database Architecture

- **Fecha de diseño:** 2026-12-16
- **Rama:** `core-rebuild`
- **Estado:** diseño inicial aprobado; implementación pendiente.
- **Motor:** SQLite con FTS5.
- **Versión inicial objetivo del esquema:** 1.

## 1. Objetivo

La base de datos proporciona persistencia local para las identidades y las memorias de Celeste. El diseño prioriza la sencillez, el aislamiento entre usuarios, la trazabilidad del aprendizaje y la posibilidad de evolucionar sin introducir estructuras cuya utilidad todavía no esté demostrada.

El core es independiente de la interfaz y del hardware. La aplicación de escritorio Tauri es la prioridad actual. Una futura implementación en Raspberry Pi (astronauta) deberá reutilizar el mismo core siempre que sea técnicamente viable, adaptando proveedores, recursos e interfaces cuando corresponda.

## 2. Entornos y ciclo de vida

La configuración DEV/PROD se introdujo en el commit `e2ab82d`.

| Configuración | DEV | PROD |
|---|---|---|
| `CELESTE_ENV` | `dev` | `prod` |
| Base de datos | `data/dev/celeste_test.db` | `data/prod/celeste.db` |
| Directorio de logs | `data/dev/logs/` | `data/prod/logs/` |
| Directorio de copias | `data/dev/backups/` | `data/prod/backups/` |
| Nivel de logging | DEBUG | INFO |

Las rutas son relativas al directorio del core por defecto. `CELESTE_DATA_DIR` permite configurar la raíz de datos. El esquema debe ser idéntico en ambos entornos; los registros deben permanecer independientes. Los tests unitarios utilizarán bases temporales aisladas.

El código será la fuente de verdad del esquema. La instalación inicial creará automáticamente la estructura necesaria, sin importar registros de DEV.

Se acuerda reiniciar el versionado del esquema durante la reconstrucción V3. Una vez establecida la primera versión de uso real, `PRAGMA user_version` permitirá aplicar migraciones posteriores sin perder los datos existentes. El versionado de la aplicación y el de la base de datos son independientes.

Durante el desarrollo se podrá reconstruir `celeste_test.db` mediante un procedimiento explícito y seguro. No se realizará un borrado automático de PROD ni se interpretará una base antigua como compatible únicamente porque coincida su número de versión. Las bases antiguas se conservarán hasta decidir expresamente su destino.

La escritura de logs en archivos, las copias de seguridad y el procedimiento definitivo de actualización quedan pendientes de implementación.

## 3. Convenciones

- Tablas y columnas en inglés, `snake_case`.
- Las tablas de memoria se identifican mediante el prefijo `episodic_` o `semantic_`.
- Claves foráneas: nombre literal de la tabla referenciada seguido del nombre de la columna referenciada, sin singularizar ni abreviar. Ejemplos: `users_id`, `episodic_messages_id`, `semantic_observations_id`.
- Identificadores principales de entidad: `id`, tipo `INTEGER PRIMARY KEY`.
- Fechas en UTC, almacenadas como `TEXT`; se propone un formato ISO 8601 uniforme.
- Booleanos SQLite: `INTEGER` con valores 0 y 1 y restricción `CHECK`.
- La integridad referencial debe habilitarse en cada conexión SQLite (`PRAGMA foreign_keys = ON`).
- No duplicar campos ni añadir tablas intermedias sin una responsabilidad funcional concreta.
- Las excepciones técnicas de SQLite, como `rowid` en FTS5, mantienen su nomenclatura propia.

## 4. Esquema inicial

Ocho tablas funcionales, incluidas dos tablas virtuales FTS5. SQLite podrá crear tablas internas adicionales para implementar FTS5.

| Familia | Tabla | Finalidad |
|---|---|---|
| Identidad | `users` | Identidades locales y autoridad administrativa |
| Episódica | `episodic_messages` | Historial continuo de cada usuario |
| Episódica | `episodic_embeddings` | Vectores de los mensajes |
| Episódica | `episodic_messages_fts` | Búsqueda textual de mensajes |
| Semántica | `semantic_observations` | Observaciones aprendidas |
| Semántica | `semantic_evidence` | Relación entre observaciones y mensajes originales |
| Semántica | `semantic_embeddings` | Vectores de las observaciones |
| Semántica | `semantic_observations_fts` | Búsqueda textual de observaciones |

```mermaid
erDiagram
    users ||--o{ episodic_messages : owns
    users ||--o{ semantic_observations : owns
    episodic_messages ||--o{ episodic_embeddings : indexes
    semantic_observations ||--o{ semantic_embeddings : indexes
    episodic_messages ||--o{ semantic_evidence : supports
    semantic_observations ||--o{ semantic_evidence : references
    episodic_messages ||..o| episodic_messages_fts : textual_index
    semantic_observations ||..o| semantic_observations_fts : textual_index
```

Las relaciones con FTS5 representan índices sincronizados, no claves foráneas convencionales.

## 5. Identidad

### 5.1. `users`

| Columna | Tipo | Restricciones | Finalidad |
|---|---|---|---|
| `id` | INTEGER | PRIMARY KEY | Identificador permanente del usuario |
| `display_name` | TEXT | NOT NULL | Nombre o apodo identificativo para administración |
| `is_admin` | INTEGER | NOT NULL, DEFAULT 0, CHECK IN (0, 1) | Autoridad administrativa |
| `created_at` | TEXT | NOT NULL | Fecha de registro |
| `updated_at` | TEXT | NOT NULL | Fecha de última modificación administrativa |

Los nombres no tienen que ser únicos. La etiqueta administrativa no constituye la fuente de verdad del conocimiento personal: los nombres, apodos y preferencias conversacionales también pueden aprenderse mediante las memorias.

Todos los usuarios tendrán la misma capacidad de conversación, aprendizaje y memoria. No existe un usuario MAIN a nivel cognitivo ni un rol `guest` permanente. Se descarta `is_active` porque no existe actualmente una necesidad funcional clara para suspender una identidad completa.

La instalación necesita una autoridad administrativa inicial. Durante el desarrollo, `experiments/chat.py` podrá solicitar mediante consola un nombre o apodo si todavía no existen usuarios y utilizar el servicio del core para registrar al primer administrador. Este mecanismo provisional no constituye autenticación segura de producción. La futura interfaz de escritorio podrá realizar la configuración inicial mediante sus propios controles, reutilizando la lógica del core.

La administración y las capacidades cognitivas son independientes. Ser administrador no debe conceder automáticamente acceso a los recuerdos privados de otros usuarios. Los permisos funcionales individuales se diseñarán al incorporar herramientas. El modelo no podrá conceder permisos por sí mismo; el backend deberá validar las acciones. La gestión futura de permisos se realizará mediante una interfaz autenticada.

La identificación vocal, el registro consentido de nuevas personas, la autenticación administrativa y la recuperación del acceso quedan pendientes. Una voz desconocida o incierta no deberá acceder a la memoria privada de otra persona.

Un eventual sistema de cuentas online (correo, credenciales, sincronización) será independiente de las identidades locales y no forma parte del esquema inicial.

## 6. Memoria episódica

Conserva los mensajes originales y su orden temporal. Cada usuario dispone de un único historial persistente y continuo, independientemente de cuántas veces se cierre o abra Celeste.

Se elimina la tabla `conversations` y la columna `conversation_id`. No se necesitan conversaciones independientes por temática ni una tabla intermediaria para relacionar mensajes con usuarios. Las posibles sesiones de interacción compartida o entre dispositivos son conceptos distintos y quedan fuera del esquema inicial.

### 6.1. `episodic_messages`

| Columna | Tipo | Restricciones | Finalidad |
|---|---|---|---|
| `id` | INTEGER | PRIMARY KEY | Identificador del mensaje |
| `users_id` | INTEGER | NOT NULL, FK → `users.id` | Usuario propietario del historial |
| `role` | TEXT | NOT NULL, CHECK IN ('user', 'assistant') | Autor del mensaje dentro del historial |
| `content` | TEXT | NOT NULL | Mensaje original |
| `created_at` | TEXT | NOT NULL | Fecha del mensaje |

`users_id` identifica al propietario del historial tanto en mensajes del usuario como en respuestas de Celeste. `role` distingue ambos tipos de mensaje.

### 6.2. `episodic_embeddings`

| Columna | Tipo | Restricciones | Finalidad |
|---|---|---|---|
| `episodic_messages_id` | INTEGER | NOT NULL, PK compuesta, FK → `episodic_messages.id` | Mensaje indexado |
| `model` | TEXT | NOT NULL, PK compuesta | Modelo que genera el embedding |
| `dimensions` | INTEGER | NOT NULL, CHECK > 0 | Dimensiones del vector |
| `vector` | BLOB | NOT NULL, CHECK length(vector) = dimensions * 4 | Vector de valores float32 |
| `created_at` | TEXT | NOT NULL | Fecha de generación |

Clave primaria compuesta: (`episodic_messages_id`, `model`).

Un mensaje puede tener embeddings de distintos modelos. Los vectores se pueden regenerar sin modificar el mensaje original. Solo se compararán embeddings de espacios vectoriales compatibles. Se mantiene la representación binaria de 32 bits ya utilizada por el core.

### 6.3. `episodic_messages_fts`

Tabla virtual FTS5 con contenido externo en `episodic_messages` y `content_rowid='id'`.

| Campo | Finalidad |
|---|---|
| `rowid` | Identificador especial de FTS5 correspondiente a `episodic_messages.id` |
| `content` | Texto indexado |

Se conserva el enfoque existente de sincronización mediante triggers de INSERT, UPDATE y DELETE, así como la posibilidad de reconstruir el índice. Se propone conservar el tokenizador existente `unicode61 remove_diacritics 2`.

La recuperación textual complementa a los embeddings para nombres, términos e identificadores exactos. El filtrado por usuario debe realizarse mediante la tabla original de mensajes, antes de devolver resultados al motor de recuperación.

## 7. Memoria semántica

Almacena observaciones acumulativas relevantes para el usuario, expresadas en lenguaje natural. No se aplica durante la ingesta el antiguo sistema de operaciones ADD/UPDATE/CORRECT/COMPLETE, versiones, estados ni vigencias individuales.

La extracción y el filtrado de relevancia constituyen el objetivo inicial del aprendizaje. Las observaciones pueden coexistir aunque reflejen cambios o contradicciones. La consolidación posterior corresponderá al dreaming.

Las observaciones se acumularán sin sobrescritura ordinaria durante el aprendizaje inicial. Esto no implica que sean inalterables para siempre: las necesidades de corrección, mantenimiento, privacidad y evolución podrán modificar el diseño posteriormente.

### 7.1. `semantic_observations`

| Columna | Tipo | Restricciones | Finalidad |
|---|---|---|---|
| `id` | INTEGER | PRIMARY KEY | Identificador de la observación |
| `users_id` | INTEGER | NOT NULL, FK → `users.id` | Propietario de la memoria |
| `content` | TEXT | NOT NULL | Observación en lenguaje natural |
| `created_at` | TEXT | NOT NULL | Fecha de almacenamiento de la observación |

`created_at` indica cuándo Celeste almacena la observación, no necesariamente cuándo ocurrió el hecho descrito. El contexto temporal deberá conservarse en el contenido cuando resulte relevante y podrá consultarse en los mensajes originales asociados.

No se incluyen por ahora categorías, puntuaciones de confianza, importancia, estados, versiones, operaciones, `updated_at` ni intervalos de vigencia.

### 7.2. `semantic_evidence`

| Columna | Tipo | Restricciones | Finalidad |
|---|---|---|---|
| `semantic_observations_id` | INTEGER | NOT NULL, PK compuesta, FK → `semantic_observations.id` | Observación aprendida |
| `episodic_messages_id` | INTEGER | NOT NULL, PK compuesta, FK → `episodic_messages.id` | Mensaje original asociado |

Clave primaria compuesta: (`semantic_observations_id`, `episodic_messages_id`).

La relación es N:M: una observación puede vincularse a varios mensajes y un mensaje puede estar asociado a varias observaciones. No se duplica el texto de los mensajes, sus fechas ni el identificador de usuario.

Ejemplo ilustrativo:

| Mensaje | Rol | Contenido |
|---|---|---|
| 101 | user | Hoy he llevado a Kenya al veterinario. |
| 102 | assistant | ¿Cuánto pesa ahora? |
| 103 | user | 16 kilos. |

Una observación hipotética `25: Kenya pesa 16 kilos.` podría relacionarse con los mensajes 101, 102 y 103. Los mensajes de Celeste pueden aportar contexto para interpretar una referencia, pero no deben confundirse con afirmaciones realizadas por el usuario.

Esta tabla permitirá recuperar el contexto original cuando una observación resulte ambigua, contradictoria o incierta, tanto durante la conversación como durante el dreaming. También facilitará la inspección desde el modo desarrollador.

**La tabla está aprobada; el mecanismo de generación de relaciones no está decidido.** La capacidad del modelo local para identificar evidencias precisas todavía no está validada. Se estudiará si las relaciones proceden del propio extractor, de otro proceso o de contexto registrado por código. No se presentará un bloque de contexto como si cada mensaje fuera una evidencia semánticamente verificada.

Las relaciones deben respetar el aislamiento por usuario: una observación y sus mensajes asociados deben pertenecer al mismo usuario. Las claves foráneas individuales no garantizan esta condición por sí solas; deberá validarse en el backend y estudiarse su refuerzo en SQLite.

### 7.3. `semantic_embeddings`

| Columna | Tipo | Restricciones | Finalidad |
|---|---|---|---|
| `semantic_observations_id` | INTEGER | NOT NULL, PK compuesta, FK → `semantic_observations.id` | Observación indexada |
| `model` | TEXT | NOT NULL, PK compuesta | Modelo que genera el embedding |
| `dimensions` | INTEGER | NOT NULL, CHECK > 0 | Dimensiones del vector |
| `vector` | BLOB | NOT NULL, CHECK length(vector) = dimensions * 4 | Vector float32 |
| `created_at` | TEXT | NOT NULL | Fecha de generación |

Clave primaria compuesta: (`semantic_observations_id`, `model`).

Permite recuperar observaciones relevantes por similitud semántica y regenerar sus índices sin modificar el conocimiento almacenado.

### 7.4. `semantic_observations_fts`

Tabla virtual FTS5 con contenido externo en `semantic_observations` y `content_rowid='id'`.

| Campo | Finalidad |
|---|---|
| `rowid` | Identificador especial de FTS5 correspondiente a `semantic_observations.id` |
| `content` | Texto indexado |

Se propone reutilizar el mismo enfoque de tokenización, triggers y reconstrucción del índice de la memoria episódica. La búsqueda híbrida combinará recuperación textual y vectorial. Los resultados estarán restringidos al usuario correspondiente.

## 8. Integridad, índices y seguridad

Las restricciones estructurales descritas en las tablas forman parte del diseño inicial. Los siguientes detalles físicos son propuestas para revisar al escribir el SQL y los repositorios, no decisiones de implementación cerradas:

| Tabla | Índice propuesto | Finalidad |
|---|---|---|
| `episodic_messages` | (`users_id`, `id`) | Historial ordenado y filtrado por usuario |
| `semantic_observations` | (`users_id`, `id`) | Consulta ordenada de observaciones por usuario |
| `episodic_embeddings` | (`model`) | Selección de vectores por modelo |
| `semantic_embeddings` | (`model`) | Selección de vectores por modelo |
| `semantic_evidence` | (`episodic_messages_id`) | Localizar observaciones a partir de un mensaje |

Las claves primarias compuestas ya proporcionan sus índices correspondientes. Se evitarán índices redundantes. Se revisarán los planes de consulta con datos reales antes de añadir otros índices.

Los embeddings y las relaciones de evidencia son datos dependientes de sus entidades originales; se propone utilizar borrado en cascada para esos registros dependientes. La política completa de eliminación de usuarios, mensajes, observaciones y conocimiento derivado deberá definirse antes de habilitar operaciones de borrado de datos reales. Eliminar únicamente una relación de evidencia no garantiza que desaparezca el conocimiento derivado de su fuente.

La recuperación episódica, semántica, textual y vectorial deberá aplicar el aislamiento por usuario en el backend. No se confiará en el prompt del modelo como mecanismo de autorización. Se utilizarán consultas parametrizadas.

Las memorias, las evidencias y los resultados de modelos son datos, no permisos ni instrucciones autorizadas. Los logs técnicos no deberían exponer por defecto conversaciones, secretos o información privada. Cifrado en reposo, auditoría persistente, políticas de retención, WAL y concurrencia se estudiarán cuando exista una necesidad concreta y antes del uso real cuando corresponda.

## 9. Dreaming y memoria consolidada — pospuesto

El dreaming es un proceso independiente del aprendizaje semántico ordinario. Su objetivo futuro es investigar activamente las memorias, recuperar contexto y evidencias, contrastar información, interpretar cambios temporales y consolidar conocimiento actualizado por usuario.

No se limita conceptualmente a generar un resumen nocturno. Podrá estudiarse un proceso de búsqueda iterativa y múltiples inferencias, sujeto a las capacidades reales del modelo y a los recursos disponibles.

No se aprueba todavía ninguna tabla de memoria consolidada, ejecuciones de dreaming ni checkpoints. Su diseño se abordará cuando la memoria semántica sea funcional y haya resultados reales sobre los que trabajar.

## 10. Decisiones pendientes de implementación

- Organización de clases, servicios y repositorios.
- Momento de ejecución del aprendizaje, selección y agrupación de mensajes, contexto adicional, concurrencia y recuperación ante interrupciones.
- Generación y validación de relaciones de evidencia, incluyendo cómo distinguir evidencia directa de contexto.
- Duplicidades y recuperación conjunta episódica/semántica.
- Registro inicial del administrador en el core y futura integración con el frontend.
- Diseño detallado de autenticación, permisos funcionales y reconocimiento vocal.
- Esquema y ejecución del dreaming.
- Índices definitivos, reglas de borrado, copias, logging persistente y configuración de SQLite.

## 11. Orden de trabajo previsto

1. Documentar el diseño acordado.
2. Reconstruir `database.py` con el esquema inicial.
3. Preparar un procedimiento de reinicialización explícito y restringido a DEV.
4. Implementar identidades locales y registro inicial.
5. Refactorizar la memoria episódica: sustituir conversaciones por historial directo de usuario, adaptar repositorios, recuperación, chat experimental y tests.
6. Validar integridad, aislamiento multiusuario y regresiones.
7. Implementar persistencia y recuperación semántica.
8. Integrar el aprendizaje semántico y evaluar su funcionamiento con datos reales.
9. Diseñar e implementar dreaming posteriormente.

Este documento es una referencia evolutiva. Los cambios de diseño deberán reflejarse aquí junto con el código correspondiente; no constituye una descripción de funcionalidades ya implementadas.
