

\# Celeste V3 — Laboratory Architecture



\## 1. Objetivo



El laboratorio permite evaluar y comparar experimentalmente las inferencias utilizadas por el core cognitivo de Celeste, sin alterar la memoria real del usuario ni modificar los algoritmos cognitivos durante la ejecución experimental.



\## 2. Principios



\- Aislamiento por usuario y entorno.

\- Acceso restringido a administradores en DEV.

\- Conservación de la inferencia original.

\- Reutilización del contexto y los parámetros registrados.

\- Ejecución secuencial de modelos.

\- Persistencia independiente de resultados.

\- Ausencia de aprendizaje derivado de los experimentos.



\## 3. Catálogo de modelos



Los modelos instalados se descubren dinámicamente mediante Ollama.



El catálogo registra sus identificadores, tamaños, capacidades, cuantización y opciones de thinking disponibles.



Los modelos destinados exclusivamente a embeddings no son seleccionables como modelos conversacionales.



\## 4. Configuración de inferencia



La configuración distingue entre los valores activos y los valores guardados.



Los cambios se aplican tras reiniciar la aplicación.



El parámetro thinking admite valores booleanos, los niveles low, medium y high, y el valor predeterminado del modelo.



Las opciones disponibles se obtienen a partir de las capacidades comunicadas por Ollama.



\## 5. Replay experimental



El replay recupera una petición de inferencia previamente registrada y reproduce sus mensajes y parámetros compatibles.

Si la petición Ollama incluye un esquema JSON en `format`, el replay lo conserva en la llamada al modelo. Las trazas anteriores sin ese campo siguen siendo compatibles.



Cada modelo experimental puede recibir una configuración de thinking independiente.



No se realizan conversiones automáticas entre niveles de razonamiento y valores booleanos.



Los modelos se ejecutan secuencialmente y se solicita su descarga de memoria al finalizar mediante keep\_alive=0.



\## 6. Comparación de modelos



Una comparación experimental permite analizar:



\- Respuestas generadas.

\- Thinking solicitado.

\- Tokens de entrada y salida.

\- Duración de carga.

\- Duración de procesamiento.

\- Duración de generación.

\- Velocidad de generación.

\- Errores y respuestas truncadas.



Las inferencias fallidas se registran sin impedir necesariamente la ejecución de los siguientes modelos.



El laboratorio no determina automáticamente la calidad semántica de las respuestas.



\## 7. Persistencia



Los experimentos se almacenan independientemente de las memorias episódica y semántica.



Cada experimento conserva la inferencia original, sus identificadores y los resultados experimentales.



Ruta de almacenamiento:



`data/dev/experiments/<user\_id>/<experiment\_id>/experiment.json`



Los documentos se someten a validación de integridad e identidad.



\## 8. Interfaz de escritorio



La interfaz proporciona:



\- Selección de interacción conversacional.

\- Selección de inferencia.

\- Selección de modelos experimentales.

\- Configuración individual de thinking.

\- Ejecución secuencial.

\- Inspección de respuestas y métricas.

\- Historial de experimentos.



La interfaz utiliza Tauri y el protocolo IPC del core Python.



\## 9. Validación experimental



Se han realizado pruebas reales con:



\- Gemma 4 12B.

\- GPT-OSS 20B.

\- Qwen 3 14B.

\- Qwen 3.5 9B.

\- Qwen 3.5 0.8B.

\- Qwen 3 0.6B.

\- Gemma 3 1B.



Se ha comprobado el funcionamiento de los controles individuales de thinking, la ejecución secuencial y la gestión de inferencias fallidas.



Las pruebas con modelos pequeños se han realizado en el PC principal. Su rendimiento en Raspberry Pi permanece pendiente de evaluación.



\## 10. Estado y evolución



La implementación funcional del laboratorio se considera cerrada a 21 de diciembre de 2026.



Las futuras modificaciones estarán condicionadas por necesidades reales de evaluación, correcciones de errores o nuevos requisitos cognitivos.



La siguiente etapa se centrará en la evaluación y mejora de los algoritmos de aprendizaje y recuperación de memoria.



