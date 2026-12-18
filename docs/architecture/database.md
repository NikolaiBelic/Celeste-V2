
# Celeste V3 — Database Architecture

- Fecha de diseño inicial: 2026-12-16
- Última revisión: 2026-12-17
- Rama: `core-rebuild`
- Estado: arquitectura aprobada; implementación en curso.
- Motor: SQLite con FTS5.
- Commit anterior al rediseño: `b380a73`.

## 1. Objetivo

La persistencia de Celeste proporciona almacenamiento local para
identidades, configuración y memorias independientes por usuario.

El diseño prioriza:

- Aislamiento cognitivo entre usuarios.
- Integridad y trazabilidad del conocimiento.
- Calidad de recuperación.
- Rendimiento y escalabilidad.
- Simplicidad y mantenibilidad.
- Independencia del modelo de lenguaje.
- Independencia de la interfaz y del hardware.

El core debe poder reutilizarse en escritorio y futuros dispositivos,
incluida Raspberry Pi, adaptando sus proveedores y recursos.

## 2. Arquitectura de persistencia

Se adopta una arquitectura formada por:

- Una base de datos central por instalación y entorno.
- Una base de datos de memoria independiente por usuario.

La base central administra identidades y el ciclo de vida de sus memorias.

Cada base individual contiene las memorias episódica, semántica y,
en el futuro, consolidada, junto con sus índices y evidencias.

### 2.1. Justificación

La función BM25 de SQLite FTS5 utiliza estadísticas del corpus completo
de cada tabla virtual.

Una tabla FTS5 compartida puede producir puntuaciones diferentes para
los recuerdos de un usuario cuando se añaden documentos de otro,
aunque los resultados estén correctamente filtrados por propietario.

La separación física de memorias permite:

- Estadísticas BM25 independientes.
- Esquemas uniformes sin tablas FTS5 dinámicas.
- Escrituras independientes entre archivos.
- Exportación y recuperación individual.
- Aislamiento de incidencias por usuario.
- Simplificación de los repositorios de memoria.

Esta arquitectura introduce complejidad adicional en el aprovisionamiento,
las migraciones y la coordinación entre archivos.

La mejora de rendimiento deberá validarse mediante benchmarks.

La separación física no sustituye a la autorización ni al cifrado.

## 3. Entornos

| Configuración | DEV | PROD |
|---|---|---|
| CELESTE_ENV | dev | prod |
| Base central | data/dev/celeste_test.db | data/prod/celeste.db |
| Memorias | data/dev/memories/ | data/prod/memories/ |
| Logs | data/dev/logs/ | data/prod/logs/ |
| Backups | data/dev/backups/ | data/prod/backups/ |
| Logging | DEBUG | INFO |

Estructura:

    data/
    ├── dev/
    │   ├── celeste_test.db
    │   ├── memories/
    │   │   └── <uuid>.db
    │   ├── backups/
    │   └── logs/
    └── prod/
        ├── celeste.db
        ├── memories/
        │   └── <uuid>.db
        ├── backups/
        └── logs/

CELESTE_DATA_DIR permite configurar la raíz de datos.

DEV y PROD comparten los mismos esquemas, pero nunca sus registros.

Los tests utilizan directorios y bases de datos temporales.

El código es la fuente de verdad de los esquemas. Una instalación nueva
debe poder aprovisionarse sin copiar archivos ni registros de DEV.

## 4. Convenciones

- Tablas y columnas en inglés y snake_case.
- Tablas de memoria identificadas mediante episodic_ y semantic_.
- Las futuras tablas consolidadas utilizarán consolidated_.
- Las claves foráneas utilizan el nombre literal de la tabla y columna
  referenciadas.
- Ejemplos: users_id, episodic_messages_id, semantic_observations_id.
- Identidades de usuario: UUID v4, almacenados como TEXT.
- Identificadores internos de memoria: INTEGER PRIMARY KEY.
- Fechas UTC en formato ISO 8601.
- Booleanos SQLite: INTEGER restringido a 0 y 1.
- Consultas parametrizadas.
- Integridad referencial habilitada en cada conexión.
- Evitar columnas, tablas e índices redundantes.

Los UUID se generarán mediante código y se validarán en su formato
canónico antes de utilizarlos para construir rutas de archivos.

## 5. Base de datos central

### 5.1. users

| Columna | Tipo | Restricciones |
|---|---|---|
| id | TEXT | PRIMARY KEY, NOT NULL |
| display_name | TEXT | NOT NULL |
| is_admin | INTEGER | NOT NULL, DEFAULT 0, CHECK IN (0, 1) |
| created_at | TEXT | NOT NULL |
| updated_at | TEXT | NOT NULL |

El identificador del usuario es permanente e inmutable.

Los nombres no tienen que ser únicos.

El nombre administrativo no sustituye al conocimiento aprendido
sobre nombres, apodos y preferencias conversacionales.

Todos los usuarios tienen las mismas capacidades cognitivas.

No existe un usuario MAIN a nivel cognitivo ni un rol guest permanente.

La autoridad administrativa es independiente de las memorias privadas.

El registro inicial del administrador mediante consola será provisional.
La futura interfaz reutilizará el servicio del core.

La autenticación, los permisos granulares, la identificación vocal y
las cuentas online se diseñarán posteriormente.

### 5.2. user_memory_stores

| Columna | Tipo | Restricciones |
|---|---|---|
| users_id | TEXT | PRIMARY KEY, NOT NULL, FK a users.id |
| status | TEXT | NOT NULL, CHECK de estados permitidos |
| created_at | TEXT | NOT NULL |
| updated_at | TEXT | NOT NULL |

Registra el estado de la memoria individual de un usuario.

La relación con users es uno a uno.

Estados iniciales:

- PROVISIONING: memoria en proceso de creación.
- READY: memoria disponible.
- RECOVERY_REQUIRED: memoria ausente, incompatible o dañada.
- DELETION_PENDING: eliminación pendiente de completar.

No almacena rutas absolutas ni duplica la versión del esquema individual.

La ruta se deriva del entorno y del UUID del propietario.

### 5.3. Diagrama central

```mermaid
erDiagram
    users ||--|| user_memory_stores : owns

    users {
        TEXT id PK
        TEXT display_name
        INTEGER is_admin
        TEXT created_at
        TEXT updated_at
    }

    user_memory_stores {
        TEXT users_id PK, FK
        TEXT status
        TEXT created_at
        TEXT updated_at
    }
```

## 6. Base de datos individual

Cada usuario dispone de una base de datos con el mismo esquema.

Las entidades de memoria no necesitan repetir users_id, porque la
totalidad del archivo pertenece a una única identidad.

### 6.1. memory_metadata

| Columna | Tipo | Restricciones |
|---|---|---|
| id | INTEGER | PRIMARY KEY, CHECK (id = 1) |
| users_id | TEXT | NOT NULL |
| created_at | TEXT | NOT NULL |

Contiene exactamente un registro en una memoria válida.

Identifica internamente al propietario del archivo.

users_id referencia conceptualmente a users.id de la base central,
pero no constituye una clave foránea SQLite entre archivos.

El propietario debe verificarse al abrir la memoria.

Una discrepancia de identidad impide su utilización.

### 6.2. episodic_messages

| Columna | Tipo | Restricciones |
|---|---|---|
| id | INTEGER | PRIMARY KEY |
| role | TEXT | NOT NULL, CHECK IN ('user', 'assistant') |
| content | TEXT | NOT NULL |
| created_at | TEXT | NOT NULL |

Conserva las interacciones originales y su orden.

role identifica si el mensaje procede del usuario o de Celeste.

No existe una tabla conversations. Cada usuario dispone de un
historial persistente y continuo.

Las futuras sesiones compartidas o fronteras conversacionales
constituyen conceptos diferentes y quedan pendientes de diseño.

### 6.3. episodic_embeddings

| Columna | Tipo | Restricciones |
|---|---|---|
| episodic_messages_id | INTEGER | NOT NULL, PK compuesta, FK |
| model | TEXT | NOT NULL, PK compuesta |
| dimensions | INTEGER | NOT NULL, CHECK > 0 |
| vector | BLOB | NOT NULL, CHECK length(vector) = dimensions * 4 |
| created_at | TEXT | NOT NULL |

PK compuesta: (episodic_messages_id, model).

FK a episodic_messages.id con ON DELETE CASCADE.

Un mensaje puede tener embeddings de distintos modelos.

Solo se compararán embeddings de espacios vectoriales compatibles.

Los vectores se almacenan como float32 y pueden regenerarse sin
modificar el mensaje original.

### 6.4. episodic_messages_fts

Tabla virtual FTS5 con contenido externo:

- content = episodic_messages
- content_rowid = id
- tokenize = unicode61 remove_diacritics 2

Sincronización mediante triggers INSERT, UPDATE y DELETE.

El índice es reconstruible desde los mensajes originales.

Las estadísticas BM25 pertenecen exclusivamente a la memoria
individual del usuario.

### 6.5. semantic_observations

| Columna | Tipo | Restricciones |
|---|---|---|
| id | INTEGER | PRIMARY KEY |
| content | TEXT | NOT NULL |
| created_at | TEXT | NOT NULL |

Almacena observaciones acumulativas relevantes, expresadas en
lenguaje natural.

No se realizan operaciones destructivas de actualización o corrección
durante la ingesta ordinaria.

Pueden coexistir observaciones contradictorias o temporalmente distintas.

created_at representa la fecha de almacenamiento de la observación,
no necesariamente la fecha del acontecimiento descrito.

El contexto temporal se conservará en el contenido y las evidencias.

No se introducen todavía puntuaciones de confianza, categorías,
versiones, estados ni intervalos de vigencia.

### 6.6. semantic_embeddings

| Columna | Tipo | Restricciones |
|---|---|---|
| semantic_observations_id | INTEGER | NOT NULL, PK compuesta, FK |
| model | TEXT | NOT NULL, PK compuesta |
| dimensions | INTEGER | NOT NULL, CHECK > 0 |
| vector | BLOB | NOT NULL, CHECK length(vector) = dimensions * 4 |
| created_at | TEXT | NOT NULL |

PK compuesta: (semantic_observations_id, model).

FK a semantic_observations.id con ON DELETE CASCADE.

Mismas convenciones vectoriales que la memoria episódica.

### 6.7. semantic_evidence

| Columna | Tipo | Restricciones |
|---|---|---|
| semantic_observations_id | INTEGER | NOT NULL, PK compuesta, FK |
| episodic_messages_id | INTEGER | NOT NULL, PK compuesta, FK |

Relación N:M entre observaciones y mensajes originales.

Ambas claves foráneas utilizan ON DELETE CASCADE.

Ejemplo:

- Mensaje 101: Hoy he llevado a Kenya al veterinario.
- Mensaje 102: ¿Cuánto pesa ahora?
- Mensaje 103: 16 kilos.
- Observación 25: Kenya pesa 16 kilos.

La observación puede vincularse con los mensajes necesarios
para justificar o contextualizar su interpretación.

El mecanismo de generación de evidencias todavía no está decidido.

Debe distinguirse entre evidencia directa y contexto interpretativo.

Las relaciones quedan restringidas a la misma base individual mediante
las claves foráneas locales.

### 6.8. semantic_observations_fts

Tabla virtual FTS5 con contenido externo:

- content = semantic_observations
- content_rowid = id
- tokenize = unicode61 remove_diacritics 2

Sincronización mediante triggers INSERT, UPDATE y DELETE.

Reconstruible desde las observaciones originales.

### 6.9. semantic_learning_results

Registro persistente del procesamiento semantico de mensajes.

| Columna | Tipo | Restriccion |
|---|---|---|
| episodic_messages_id | INTEGER | PK, FK |
| semantic_observations_id | INTEGER | FK, UNIQUE, nullable |
| outcome | TEXT | LEARNED / SKIPPED |
| processed_at | TEXT | Fecha UTC |

Cada mensaje episodico procesado tiene como maximo un resultado
de aprendizaje.

La observacion y el resultado se registran atomicamente.

SKIPPED indica que no se extrajo conocimiento.

Si se elimina una observacion aprendida, su referencia queda
a NULL sin eliminar la marca de procesamiento. Esto evita
recrear accidentalmente conocimiento eliminado.

La eliminacion del mensaje episodico elimina su registro
de procesamiento.

### 6.10. Diagrama de memoria individual

```mermaid
erDiagram
    memory_metadata {
        INTEGER id PK
        TEXT users_id
        TEXT created_at
    }

    episodic_messages ||--o{ episodic_embeddings : indexes
    semantic_observations ||--o{ semantic_embeddings : indexes
    episodic_messages ||--o{ semantic_evidence : supports
    semantic_observations ||--o{ semantic_evidence : references
    episodic_messages ||--o| semantic_learning_results : processed
    semantic_observations |o--o| semantic_learning_results : learned
    episodic_messages ||..o| episodic_messages_fts : textual_index
    semantic_observations ||..o| semantic_observations_fts : textual_index
```

Las relaciones con FTS5 representan índices sincronizados,
no claves foráneas convencionales.

## 7. Ciclo de vida de las memorias

MemoryManager será responsable de coordinar:

- Aprovisionamiento.
- Localización.
- Apertura.
- Validación de identidad.
- Validación de compatibilidad.
- Recuperación ante fallos.
- Futuras operaciones de eliminación.

### 7.1. Aprovisionamiento

1. Crear la identidad y su registro de memoria en una transacción
   central, con estado PROVISIONING.
2. Crear el archivo individual de forma controlada.
3. Inicializar su esquema.
4. Registrar los metadatos de propiedad.
5. Validar la memoria.
6. Cambiar su estado a READY.

La operación debe admitir recuperación ante interrupciones.

Un archivo existente nunca debe sobrescribirse silenciosamente.

### 7.2. Apertura

1. Comprobar la identidad solicitada.
2. Consultar el estado de la memoria.
3. Resolver la ruta desde el UUID.
4. Abrir únicamente un archivo existente.
5. Verificar el propietario y el esquema.
6. Proporcionar acceso a los repositorios correspondientes.

Una memoria ausente o incompatible no debe recrearse automáticamente.

La autorización del solicitante constituye una responsabilidad adicional
del core; conocer un UUID no concede acceso a una memoria.

### 7.3. Coordinación

No existen claves foráneas entre archivos independientes.

La coordinación se garantiza mediante transacciones locales,
estados persistentes, validaciones y operaciones recuperables.

No se presupone atomicidad conjunta entre la base central y las memorias.

La eliminación definitiva de usuarios y memorias queda pendiente
de una política explícita de privacidad y recuperación.

## 8. Versionado

- PRAGMA application_id: identifica el tipo de base de datos.
- PRAGMA user_version: identifica la version de su esquema.

| Base de datos | Version actual |
|---|---|
| Central | 1 |
| Memoria individual | 2 |

El versionado de la aplicacion es independiente de los esquemas.

Se admite la migracion explicita de memorias V1 a V2.

MemoryManager coordina la migracion durante el aprovisionamiento
y la apertura controlada de memorias.

La migracion comprueba el tipo de archivo, su propietario,
la version anterior y las restricciones del esquema.

Las modificaciones del esquema se realizan dentro de una
transaccion SQLite.

Los archivos desconocidos o con versiones no soportadas
se rechazan.

Las migraciones no pueden recrear silenciosamente memorias
ausentes ni modificar su identidad.

Las memorias DEV existentes fueron migradas el 18 de diciembre
de 2026 tras verificar sus copias de seguridad.

No se permite el reset automatico de PROD.

## 9. Índices e integridad

Índices iniciales adicionales:

| Tabla | Columnas |
|---|---|
| episodic_embeddings | model |
| semantic_embeddings | model |
| semantic_evidence | episodic_messages_id |

No se necesitan índices sobre users_id en las entidades de memoria.

Las claves primarias proporcionan sus índices correspondientes.

Se revisarán planes de consulta y rendimiento antes de añadir otros.

Los triggers de validación entre propietarios de la arquitectura
compartida dejan de ser necesarios.

Se conservan los triggers de sincronización FTS5.

Las operaciones de borrado explícito deberán considerar toda la
información derivada: observaciones, evidencias, índices y conocimiento
consolidado.

No se expondrá información privada en logs por defecto.

## 10. Recuperación cognitiva

La memoria episódica y semántica utilizarán recuperación híbrida:

- Búsqueda textual FTS5/BM25.
- Similitud vectorial.
- Fusión de rankings.
- Expansión y selección de contexto.
- Consideraciones temporales.

El usuario se identificará antes de recuperar información.

Los repositorios trabajarán sobre una memoria individual explícita.

No existirá un usuario activo global en los repositorios.

El contexto conversacional transitorio y las futuras conversaciones
compartidas no deben confundirse con el acceso a memorias privadas.

La búsqueda vectorial exhaustiva se conserva inicialmente.

Los índices vectoriales especializados se estudiarán cuando los
benchmarks demuestren su necesidad.

## 11. Dreaming y memoria consolidada

Pendientes de diseño e implementación.

El dreaming investigará activamente los recuerdos de cada usuario,
contrastará evidencias y analizará cambios y contradicciones.

La consolidación debe ser trazable y regenerable desde las fuentes.

No debe depender exclusivamente de resúmenes consolidados anteriores.

Se estudiará el procesamiento incremental para evitar analizar todo
el historial cada vez.

No se aprueban todavía tablas de memoria consolidada ni ejecuciones
de dreaming.

## 12. Validación

Pruebas obligatorias:

- Inicialización de ambos esquemas.
- Inicialización repetida.
- Integridad referencial.
- Compatibilidad de esquemas.
- Identificadores de usuario inmutables.
- Aprovisionamiento interrumpido.
- Memorias ausentes.
- Archivos intercambiados.
- Propietarios incompatibles.
- Aislamiento episódico y semántico.
- Sincronización de índices FTS5.
- Aislamiento estadístico BM25.
- Aislamiento vectorial e híbrido.
- Separación DEV y PROD.
- Restauración de backups.

La búsqueda de un usuario debe conservar sus resultados, puntuaciones
y orden cuando cambien exclusivamente los recuerdos de otro.

Los benchmarks medirán latencia, consumo de recursos, crecimiento
de almacenamiento y concurrencia.

## 13. Estado de implementacion

Completado:

- Infraestructura SQLite y esquemas separados.
- Identidades UUID y aprovisionamiento de memorias.
- Validacion de propiedad y ciclo de vida.
- Migracion de memoria individual V1 a V2.
- Memoria episodica y semantica acumulativa.
- Recuperacion hibrida y aprendizaje automatico.
- Motores de busqueda e indexacion compartidos.
- Validacion de aislamiento y conversaciones persistentes.

Pendiente:

- Inspector cognitivo.
- Autenticacion y autorizacion.
- Recuperacion automatica de aprendizajes fallidos.
- Politica de eliminacion definitiva de conocimiento.
- Dreaming y memoria consolidada.
- Validacion de restauracion y concurrencia a largo plazo.

Estado: 18 de diciembre de 2026.
