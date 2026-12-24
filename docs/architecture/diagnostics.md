# Celeste V3 — Diagnostics Architecture

## 1. Objetivo

Proporcionar observabilidad sobre el funcionamiento cognitivo de Celeste,
permitiendo analizar, reproducir y comparar experimentalmente sus resultados.

El sistema de diagnóstico registra las operaciones observables del core,
sus entradas, resultados, decisiones y errores.

La instrumentación no introduce inferencias adicionales ni modifica
intencionadamente los algoritmos cognitivos.

## 2. Principios arquitectónicos

- Separación entre diagnóstico y lógica cognitiva.
- Persistencia estructurada de eventos.
- Aislamiento de trazas por usuario y entorno.
- Independencia del proveedor de inteligencia artificial.
- Correlación entre operaciones de una misma interacción.
- Conservación de los registros originales.
- Inspección no destructiva.
- Tolerancia a errores de instrumentación.
- Activación explícita de las trazas cognitivas en DEV.

## 3. Estructura del módulo

| Componente | Responsabilidad |
|---|---|
| `diagnostics.tracing` | Registro persistente y rotación de eventos. |
| `diagnostics.context` | Propagación del contexto cognitivo. |
| `diagnostics.inference` | Instrumentación compartida de inferencias. |
| `diagnostics.metrics` | Normalización de métricas. |
| `diagnostics.redaction` | Protección parcial de secretos. |
| `diagnostics.reader` | Lectura y validación de trazas. |
| `diagnostics.inspection` | Consultas por interacción y evento. |
| `diagnostics.export` | Exportación a formato legible. |
| `diagnostics.logging` | Logging técnico persistente. |

## 4. Configuración

Las trazas cognitivas están desactivadas por defecto.

Variables de entorno:

| Variable | Responsabilidad |
|---|---|
| `CELESTE_ENV` | Selección del entorno DEV o PROD. |
| `CELESTE_DATA_DIR` | Directorio raíz de almacenamiento. |
| `CELESTE_TRACE_ENABLED` | Activación de trazas cognitivas. |

La activación de trazas cognitivas únicamente está permitida en DEV.

El intento de activarlas en PROD se considera una configuración inválida.

La inspección de trazas previamente registradas está disponible en DEV
aunque la captura se encuentre desactivada.

## 5. Almacenamiento

Estructura lógica por defecto:

    data/
      dev/
        logs/
          celeste.log
          cognitive/
            <user_uuid>/
              cognitive.jsonl
              cognitive.txt
              cognitive.lock
              cognitive.000001.jsonl
              cognitive.000002.jsonl

`cognitive.jsonl` constituye el segmento activo de captura.

Los segmentos numerados contienen registros históricos.

`cognitive.txt` es una representación legible generada mediante exportación.

`cognitive.lock` permite coordinar el acceso concurrente entre procesos.

No se crea un archivo independiente por conversación, interacción o
ejecución del core.

El historial de cada usuario continúa acumulándose entre reinicios.

## 6. Modelo de eventos

Cada evento contiene:

| Campo | Descripción |
|---|---|
| `schema_version` | Versión del formato de registro. |
| `user_id` | Identificador del usuario propietario. |
| `run_id` | Identificador de la instancia del registrador. |
| `turn_id` | Identificador de la interacción cognitiva. |
| `sequence` | Secuencia de eventos dentro del registrador. |
| `timestamp` | Fecha y hora UTC del evento. |
| `event` | Nombre de la operación registrada. |
| `payload` | Datos específicos de la operación. |

La versión actual del formato es 1.

Los identificadores de usuario se validan como UUID v4 canónicos.

La secuencia se reinicia al crear un nuevo registrador y es compartida
entre los usuarios atendidos por este.

Por tanto, no constituye un contador global del historial de un usuario.
La combinación de `run_id` y `sequence` identifica el evento dentro
de las trazas de una ejecución.

El contexto de interacción se propaga mediante ContextVar, incluyendo
las tareas asíncronas de aprendizaje.

Las operaciones de inferencia y búsqueda utilizan identificadores
adicionales para correlacionar sus respectivas fases.

## 7. Persistencia e integridad

Los eventos se almacenan en formato JSON Lines, codificados en UTF-8.

Cada registro ocupa una línea física independiente.

La escritura utiliza sincronización entre hilos y bloqueo por usuario
entre procesos.

Después de escribir un evento se ejecutan flush y fsync.

El tamaño objetivo de cada segmento es de 16 MiB.

Cuando añadir un registro supera dicho tamaño, el segmento activo se
archiva y se crea uno nuevo.

Un evento individual puede superar el tamaño objetivo del segmento.

También se archivan segmentos cuya última línea está incompleta para
evitar mezclar registros nuevos con escrituras parciales.

No existe eliminación automática de segmentos históricos.

Los errores previstos de serialización o persistencia se registran
mediante logging técnico y se contabilizan en `failed_events`.

Un fallo de diagnóstico no debe interrumpir el procesamiento cognitivo
ordinario.

La numeración de eventos puede presentar discontinuidades por fallos de
captura o por la actividad de otros usuarios durante la misma ejecución.

## 8. Ciclo cognitivo instrumentado

El diagnóstico abarca las siguientes fases:

1. Inicio de interacción.
2. Recuperación del contexto reciente.
3. Planificación de recuperación.
4. Generación y reutilización de embeddings de consulta.
5. Recuperación episódica.
6. Recuperación semántica y evidencias.
7. Construcción del contexto definitivo.
8. Inferencia conversacional.
9. Persistencia episódica.
10. Indexación.
11. Entrega de respuesta.
12. Aprendizaje semántico asíncrono.

El aprendizaje puede continuar después de finalizar la generación
conversacional.

Sus eventos conservan el identificador de la interacción original.

## 9. Familias de eventos

El siguiente catálogo describe las principales familias instrumentadas.
No constituye una enumeración cerrada de todos los eventos posibles.

### 9.1. Interacción y generación

- `turn.started`
- `turn.completed`
- `turn.failed`
- `turn.cancelled`
- `context.recent`
- `generation.started`
- `generation.completed`
- `episodic.persisted`
- `indexing.*`

Permiten relacionar el mensaje original, el contexto reciente,
la respuesta generada y los registros persistidos.

### 9.2. Recuperación

- `retrieval.plan.*`
- `retrieval.temporal.*`
- `retrieval.episodic.*`
- `retrieval.semantic.*`
- `retrieval.vector.*`
- `retrieval.text.*`
- `retrieval.hybrid.*`
- `retrieval.diversity.*`
- `retrieval.context.*`

La instrumentación permite analizar:

- Plan de recuperación generado.
- Interpretación y resolución temporal.
- Candidatos vectoriales y puntuaciones.
- Términos originales y efectivos de búsqueda textual, y descarte cuando solo quedan palabras funcionales.
- Rankings originales, pesos RRF y fusión híbrida.
- Penalizaciones y eliminación de duplicados.
- Candidatos seleccionados y descartados.
- Expansión y selección de contexto.
- Observaciones semánticas y evidencias recuperadas.
- Contexto final utilizado durante la generación, con IDs excluidos por historial reciente y por coincidencia exacta con evidencias semánticas (`deduplicated_evidence_ids`), y exclusión de recuerdos antiguos con rol distinto de usuario (`discarded_non_user_ids`, ambos en `retrieval.context.final`).

Las puntuaciones registradas corresponden a los algoritmos utilizados.
No representan probabilidades de relevancia.

### 9.3. Aprendizaje semántico

- `learning.scheduled`
- `learning.started`
- `learning.context`
- `learning.extraction.*`
- `learning.result.checked`
- `learning.persistence.*`
- `learning.indexing.*`
- `learning.completed`
- `learning.failed`
- `learning.cancelled`

Permiten inspeccionar:

- Mensaje y contexto empleados durante el aprendizaje.
- Petición y esquema de respuesta enviados al extractor.
- Respuesta JSON original del modelo.
- Decisión de extracción y observación validada, cuando exista.
- Motivo de aceptación, descarte o rechazo cuando está disponible.
- Observaciones persistidas y evidencias asociadas.
- Resultado de indexación semántica.
- Errores durante el procesamiento.

Una observación registrada como aprendida no implica que su contenido
sea correcto o relevante.

### 9.4. Embeddings

- `embeddings.request`
- `embeddings.response`
- `embeddings.query.created`
- `embeddings.query.reused`
- `embeddings.index.*`
- `embeddings.persistence.*`

Permiten inspeccionar las entradas, vectores, dimensiones, modelo,
reutilización de consultas y resultados de persistencia.

## 10. Diagnóstico de inferencias

La instrumentación de proveedores comparte una infraestructura común
para registrar las inferencias.

Los eventos principales son:

- `llm.request`
- `llm.response`

Cada llamada queda identificada mediante su proveedor, modelo,
propósito e identificador de inferencia.

Propósitos actuales:

| Propósito | Responsabilidad |
|---|---|
| `query_planning` | Planificación de recuperación cognitiva. |
| `conversation` | Generación de respuesta conversacional. |
| `semantic_learning` | Extracción de conocimiento semántico. |
| `embedding` | Generación de representaciones vectoriales. |
| `unspecified` | Inferencias sin propósito explícito. |

La captura incluye, cuando corresponde:

- Mensajes enviados al proveedor.
- Parámetros de generación.
- Contenido original devuelto.
- Motivo de finalización.
- Resultado de validación.
- Tiempo de inferencia.
- Tokens de entrada y salida.
- Métricas adicionales disponibles en el proveedor.

La disponibilidad de métricas depende del proveedor y del modelo.

Los proveedores actuales instrumentados son Ollama y Gemini.

Los nuevos proveedores podrán reutilizar la infraestructura compartida
sin introducir formatos independientes de almacenamiento.

El diagnóstico registra información realmente enviada o devuelta por
el proveedor, no razonamientos internos que este no exponga.

## 11. Logging técnico

El archivo `celeste.log` contiene el registro técnico del core.

Su finalidad es diagnosticar errores de ejecución, infraestructura
y comportamiento de los componentes.

Utiliza fechas UTC, nivel de severidad, nombre del logger y mensaje.

La salida IPC de Python se mantiene separada del logging técnico.

Los registros técnicos pueden contener información de varios usuarios,
identificada mediante los metadatos incluidos en cada mensaje.

La política de niveles es DEBUG en DEV e INFO en PROD para Celeste.

Actualmente no existe rotación automática del archivo técnico.

## 12. Lectura y exportación

TraceReader permite recorrer todos los segmentos de un usuario.

La lectura captura el segmento activo bajo bloqueo y procesa los
segmentos históricos sin mantener dicho bloqueo durante todo el recorrido.

Se validan el formato, la identidad y la versión de esquema de
los registros.

Las líneas incompletas o inválidas se identifican como incidencias
de integridad.

TraceExporter genera una representación legible de los registros
válidos mediante sustitución del archivo de destino.

La exportación incluye los mensajes conversacionales y los eventos
estructurados con sus datos.

El archivo TXT no constituye una segunda fuente de verdad.

Comando de exportación desde apps/core:

    uv run python -m celeste.diagnostics.export --user-id <uuid>

La exportación no realiza nuevas inferencias ni modifica las memorias.

Se recomienda realizarla después de cerrar ordenadamente el core
para incluir todas las tareas de aprendizaje pendientes.

## 13. Integración con la aplicación

ApplicationRuntime proporciona acceso a las operaciones de inspección.

La inspección cognitiva está restringida al entorno DEV y requiere
que el usuario consultado coincida con la sesión activa.

Métodos IPC:

| Método | Responsabilidad |
|---|---|
| `cognition.turns.list` | Listado paginado de interacciones. |
| `cognition.turns.get` | Listado paginado de eventos de una interacción. |

La inspección agrupa eventos mediante sus identificadores originales.

Puede representar interacciones completadas, fallidas, canceladas
o incompletas, incluyendo aquellas sin mensajes persistidos.

El transporte Rust valida la identidad de las respuestas antes de
entregarlas a React.

El frontend no accede directamente a los archivos de diagnóstico.

## 14. Interfaz de desarrollo

El modo Development de la aplicación de escritorio incluye:

- Conversación e historial.
- Inspector de memoria episódica.
- Inspector de memoria semántica.
- Inspección de evidencias.
- Inspector de interacciones cognitivas.
- Información del sistema.

El inspector cognitivo permite seleccionar una interacción, consultar
sus eventos ordenados, identificar operaciones de inferencia y
visualizar el contenido estructurado de cada evento.

La paginación limita la información transferida al frontend.

Los datos deben refrescarse para incorporar eventos producidos
posteriormente, como el aprendizaje asíncrono.

## 15. Privacidad y seguridad

Los registros pueden contener información personal, mensajes,
observaciones, prompts y representaciones vectoriales.

La redacción de secretos constituye una protección parcial.
No garantiza la anonimización ni la eliminación de todos los datos
sensibles.

Los registros históricos anteriores a la redacción no se modifican.

Los archivos de diagnóstico no deben incorporarse al repositorio
ni compartirse sin revisar previamente su contenido.

El aislamiento físico por usuario no sustituye a mecanismos de
autenticación y autorización.

## 16. Limitaciones conocidas

- Las trazas reflejan operaciones observables, no estados internos
  inaccesibles del modelo.
- La captura estructurada requiere activación previa en DEV.
- No se reconstruyen automáticamente trazas inexistentes.
- Las métricas dependen de la información ofrecida por cada proveedor.
- La instrumentación de Gemini dispone de pruebas automatizadas,
  pero requiere validación adicional con inferencias reales.
- La lectura histórica tiene un coste creciente según el volumen
  de registros.
- No existe política automática de retención de trazas.
- La persistencia exhaustiva introduce costes de almacenamiento y E/S.
- No existe todavía un laboratorio de replay ni comparación automática
  de modelos.

La disponibilidad de trazas completas no implica que las decisiones
cognitivas sean correctas.

## 17. Validación

Estado a 20 de diciembre de 2026:

- 951 tests Python superados.
- 39 tests Rust superados en la última validación.
- Compilación TypeScript y build de frontend correctos.
- Captura real con Ollama, Gemma 4 12B y BGE-M3.
- Validación de recuperación y aprendizaje instrumentados.
- Exportación de trazas reales sin incidencias de integridad detectadas.
- Inspección cognitiva validada en la aplicación de escritorio.
- Aislamiento multiusuario cubierto mediante pruebas.

La validación de diagnóstico no sustituye a la evaluación de
calidad cognitiva.

## 18. Evolución prevista

La infraestructura de diagnóstico servirá como fundamento para:

- Reproducción experimental de inferencias.
- Comparación entre proveedores y modelos.
- Evaluación de prompts.
- Evaluación de recuperación de memorias.
- Evaluación de relevancia del aprendizaje.
- Análisis de latencias y consumo de contexto.
- Detección de regresiones cognitivas.

Estas capacidades experimentales se implementarán de forma
independiente del flujo conversacional ordinario.

## 19. Documentación relacionada

- [Arquitectura del core](core.md)
- [Arquitectura de la base de datos](database.md)

La selección semántica adaptativa emite `retrieval.semantic.selection` con el umbral aplicado, las puntuaciones de confianza y selección, rangos episódicos vinculados y los IDs seleccionados. `retrieval.hybrid.completed` conserva los rankings originales y refleja los IDs realmente seleccionados y descartados tras el filtro. No depende del registro de trazas para funcionar.

La ampliación temporal C1Q emite `retrieval.semantic.temporal_expansion` con los umbrales, IDs principales, número de candidatos que superan la similitud con la consulta, comparaciones y coincidencia seleccionada (si existe). `retrieval.semantic.selection` y `retrieval.hybrid.completed` describen la selección principal D; `retrieval.semantic.completed` contiene el conjunto final, con hasta una observación extra marcada con `selection_reason=temporal_expansion` y sus cosenos separados del RRF. Una ampliación fallida emite `retrieval.semantic.temporal_expansion.failed` sin descartar los recuerdos principales. Las trazas son opcionales y no participan en el algoritmo.
