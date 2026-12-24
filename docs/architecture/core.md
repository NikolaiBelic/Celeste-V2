
# Celeste V3 — Core Architecture

## 1. Objetivo

Construir un core cognitivo local, modular, mantenible e independiente de la interfaz y del dispositivo.

La aplicación de escritorio constituye la interfaz prioritaria. El core podrá reutilizarse mediante otros transportes o interfaces.

## 2. Principios arquitectónicos

- Alta cohesión y bajo acoplamiento.
- Responsabilidad única.
- Separación entre lógica cognitiva, infraestructura e interfaces.
- Proveedores de inteligencia artificial intercambiables.
- Aislamiento físico de memorias por usuario.
- Aprendizaje semántico acumulativo y trazable.
- Evolución progresiva basada en pruebas y métricas.
- Ausencia de dependencias del frontend dentro del core.

## 3. Estructura actual

| Módulo | Responsabilidad |
|---|---|
| `application` | Runtime de aplicación y composición del asistente. |
| `config` | Configuración y entornos. |
| `core` | Orquestación cognitiva del asistente. |
| `diagnostics` | Trazas cognitivas, inspección y logging técnico. |
| `embeddings` | Generación, almacenamiento, indexación y operaciones vectoriales. |
| `ipc` | Comunicación local mediante JSON Lines. |
| `memory` | Gestión del ciclo de vida de memorias individuales. |
| `memory.episodic` | Persistencia y recuperación de experiencias conversacionales. |
| `memory.semantic` | Extracción, aprendizaje y recuperación de observaciones. |
| `memory.retrieval` | Motores compartidos de recuperación y planificación. |
| `providers` | Abstracción y conexión con proveedores LLM. |
| `storage` | Infraestructura, esquemas y conexiones SQLite. |
| `users` | Identidad, registro y gestión de usuarios. |

Los repositorios especializados permanecen en sus respectivos dominios.

Los algoritmos genéricos de búsqueda vectorial, textual y fusión RRF se implementan una única vez.

La factoría del asistente configura ambas memorias con filtrado de palabras funcionales del español en BM25 y fusión RRF ponderada 2:1 (vectorial:textual). La consulta original se mantiene para el embedding y el planificador temporal. Si no quedan términos textuales, se continúa únicamente con la búsqueda vectorial. Los componentes permiten conservar la configuración sin filtrado y pesos iguales para experimentos y comparaciones.

## 4. Memoria episódica

Conserva los mensajes originales y sus metadatos.

La recuperación utiliza:

- Embeddings y similitud coseno.
- SQLite FTS5 y BM25.
- Reciprocal Rank Fusion.
- Planificación temporal.
- Expansión y selección de contexto.
- Eliminación de duplicados dentro del contexto recuperado.

La memoria episódica constituye la fuente primaria de evidencia conversacional.

## 5. Memoria semántica

Almacena observaciones acumulativas expresadas en lenguaje natural.

El aprendizaje utiliza el mensaje actual y una ventana de contexto anterior.

La extracción solicita una respuesta JSON estructurada con una única propiedad `observation`: texto no vacío si existe información útil nueva o `null` si no existe. El contexto anterior solo sirve para interpretar el mensaje nuevo. Las respuestas inválidas se rechazan antes de persistir o indexar; el servicio de aprendizaje sigue recibiendo texto o ausencia de observación.

Las observaciones pueden conservar hechos, preferencias, intenciones, incertidumbres y correcciones.

No se realizan operaciones destructivas de actualización del conocimiento durante el aprendizaje ordinario.

Las observaciones se relacionan con mensajes episódicos mediante evidencias.

El procesamiento utiliza un registro persistente de resultados para evitar duplicaciones causadas por reprocesar un mismo mensaje.

Las observaciones pueden contener errores de interpretación. La trazabilidad no implica que su contenido sea necesariamente correcto.

## 6. Ciclo cognitivo actual

1. Validación de identidad y componentes.
2. Recuperación del contexto reciente.
3. Planificación y recuperación episódica.
4. Recuperación semántica y evidencias.
5. Construcción del contexto para el LLM.
6. Generación de respuesta.
7. Persistencia episódica e indexación.
8. Entrega de la respuesta.
9. Aprendizaje semántico mediante tarea asíncrona.

La construcción del contexto conversacional conserva hasta 20 mensajes recientes, cinco recuerdos episódicos principales, cuatro vecinos adicionales seleccionados globalmente y hasta cinco observaciones semánticas principales más una ampliación temporal opcional. Los mensajes episódicos ya presentes en el historial reciente se excluyen. Si una evidencia semántica conserva exactamente el mismo ID, rol, contenido y fecha de un recuerdo episódico, se omite esa copia episódica del prompt; la evidencia original permanece íntegra en la memoria semántica. El JSON semántico se serializa de forma compacta sin modificar su contenido. Tras estas exclusiones, el contexto episódico antiguo incluye únicamente mensajes con rol de usuario; las respuestas antiguas del asistente siguen almacenadas y son recuperables por el motor, pero no se incorporan al prompt conversacional. El historial reciente conserva ambos roles. Esta política reduce atribuciones erróneas al usuario y no elimina información almacenada.

La selección semántica adaptativa (variante D) conserva el conjunto de candidatos del RRF híbrido. Para cada observación, la confianza es el máximo del coseno semántico y los cosenos de sus evidencias de usuario que coinciden con recuerdos episódicos principales. Se filtra por `max(0.55, 0.70 * confianza_máxima)` y se ordena por RRF más `0.005 / sqrt(rango_episódico)` cuando hay evidencia principal vinculada. Esta selección principal devuelve entre cero y cinco observaciones, sin inferencias adicionales. Las señales son independientes de las trazas y se descartan al finalizar el turno. Los valores se calibraron con Marcos y se comprobaron con Lucía e Irene. En el replay A/B de Irene, la recuperación conservó 14/15 evidencias y 9/10 respuestas personales correctas, reduciendo las observaciones de 65 a 14 y los tokens del prompt de 39.713 a 32.960.

La ampliación temporal C1Q añade como máximo una observación sin reemplazar las principales ni inferir que una evidencia invalida otra. Reutiliza el coseno de la consulta ya calculado durante el recorrido vectorial (mínimo 0.45, antes del top-k); compara esos candidatos con las observaciones principales mediante embeddings del mismo modelo y dimensiones (coseno mínimo 0.60). Solo considera candidatos cuya última evidencia de usuario es posterior a la última evidencia del recuerdo principal vinculado. Entre relaciones a una distancia máxima de 0.03 respecto a la mejor similitud, prioriza la evidencia posterior; los empates se resuelven por similitud, rango del recuerdo principal e ID ascendente. No hay expansión recursiva, nuevas inferencias, ni modificaciones de la memoria persistida. Si falla la expansión, se conserva la selección principal. La deduplicación del contexto se aplica después a las evidencias finales.

Validación: con Marcos, Lucía e Irene, C1Q recuperó 46/47 evidencias (antes 45/47) y 19/19 actualizaciones (antes 18/19), añadiendo cinco observaciones, dos relevantes. Con Daniel, una conversación separada y umbrales congelados, recuperó 13/14 evidencias (antes 12/14), 8/9 actualizaciones (antes 7/9) y 10/11 respuestas personales correctas (antes 9/11). Los tokens del prompt aumentaron de 62.083 a 62.552 (+0,76 %). El motivo de cancelación de un viaje sigue sin recuperarse; no se considera resuelta toda la recuperación temporal.

La generación conversacional antepone siempre un mensaje de sistema con las instrucciones de comportamiento base (variante C, en `core/conversation_prompt.py`), antes de las memorias episódica y semántica y del historial reciente. Estas instrucciones ajustan extensión y tono a la intención, evitan preguntas de cierre automáticas y suposiciones sin evidencia, y favorecen el uso natural y pertinente de los recuerdos. No se guardan como mensajes episódicos, no se incorporan al aprendizaje semántico y no requieren inferencias adicionales.

Validación inicial (Gemma 4 12B, temperatura 0, 14 pares de situaciones simuladas): de 122,1 a 77,4 palabras de media y de 201,4 a 121 tokens generados; las respuestas que terminan en interrogación pasaron de 3/14 a 2/14 (la variante B anterior dio 10/14). La variante C añade aproximadamente 296 tokens de entrada por turno. Es una base provisional: siguen pendientes las contradicciones temporales, los consejos no solicitados y la evaluación con conversaciones reales. No define todavía personalidad, empatía avanzada ni límites rígidos de longitud.

Cuando las recuperaciones utilizan el mismo proveedor de embeddings, comparten el embedding de consulta durante el turno.

El aprendizaje pendiente puede completarse antes de iniciar otro turno mediante `flush_learning`.

Actualmente se presupone procesamiento secuencial por instancia del asistente.

## 7. Persistencia

- Base SQLite central con identidades y registro de memorias.
- Base SQLite independiente por UUID de usuario.
- Verificación de propiedad de la memoria.
- Aislamiento estadístico de los índices FTS5.
- Esquema central V1.
- Esquema de memoria individual V2.
- Migraciones explícitas y verificadas.

La separación física no sustituye a la autenticación y autorización, pendientes de implementación.

## 8. Entornos

| Entorno | Base central | Logging |
|---|---|---|
| DEV | `celeste_test.db` | DEBUG |
| PROD | `celeste.db` | INFO |

La selección se realiza mediante `CELESTE_ENV`.

Los entornos utilizan el mismo código con almacenamiento independiente.

## 9. Interfaz de escritorio

La interfaz utiliza Tauri, Rust, React y TypeScript.

El frontend no accede directamente a SQLite ni implementa
lógica cognitiva.

ApplicationRuntime centraliza las operaciones de aplicación
y el ciclo de vida de la sesión activa.

Rust gestiona un proceso Python persistente mediante
un transporte local JSON Lines.

El protocolo permite operaciones de sistema, gestión de
usuarios, conversación e inspección.

El cierre ordenado espera las operaciones pendientes y
el aprendizaje semántico antes de detener el core.

La interfaz incorpora inspectores de memoria episódica,
memoria semántica, evidencias e interacciones cognitivas.

La integración de escritorio permanece restringida a DEV.

## 10. Validación

Estado a 20 de diciembre de 2026:

- 951 tests automatizados Python superados.
- 39 tests automatizados Rust superados.
- Compilación TypeScript y build del frontend correctos.
- Comunicación persistente entre Tauri y Python validada.
- Diagnóstico cognitivo e inspectores implementados.
- Exportación de trazas reales validada.
- Validación real con Gemma 4 12B y BGE-M3.
- Aprendizaje y recuperación semántica automática.
- Recuperación episódica y semántica independiente.
- Aislamiento multiusuario validado en los escenarios de prueba.
- Migración DEV de memoria V1 a V2 sin pérdida de registros.
- Conversaciones persistentes recuperadas tras reiniciar.
- Auditoría estática sin módulos huérfanos detectados.

## 11. Limitaciones conocidas

- El extractor puede generar observaciones redundantes.
- La atribución de evidencias todavía requiere refinamiento.
- Las observaciones contradictorias no se consolidan automáticamente.
- Las puntuaciones RRF no representan probabilidades de relevancia.
- No existe todavía aprendizaje retrospectivo automático.
- El aprendizaje fallido no dispone de un sistema automático de reintentos.
- La calidad de recuperación y aprendizaje requiere evaluación adicional.
- La distribución multiplataforma de escritorio está pendiente.
- El laboratorio de replay y comparación de modelos está pendiente.

## 12. Evolución prevista

- Laboratorio de modelos y replay experimental.
- Evaluación y mejora de los algoritmos cognitivos.
- Distribución e instalación multiplataforma.
- Memoria consolidada y dreaming.
- Herramientas, permisos y seguridad.
- Reconocimiento de voz y participación multiusuario.
- Alarmas, recordatorios e integraciones de dispositivos.

La implementación de nuevos componentes estará condicionada por necesidades funcionales y resultados de pruebas.

## 13. Documentación relacionada

- [Arquitectura de la base de datos](database.md)
- [Arquitectura de diagnóstico](diagnostics.md)
