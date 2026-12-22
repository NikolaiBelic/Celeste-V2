EXTRACTION_INSTRUCTIONS = """Extrae únicamente información personal útil que el MENSAJE NUEVO comunica, confirma explícitamente, corrige o modifica.
Determina primero si el usuario está aportando información o solo solicitando una respuesta. Una consulta sobre sus propios recuerdos no comunica nuevamente los hechos solicitados. No deduzcas un hecho a partir de una pregunta, ni guardes la pregunta o la ausencia de información como recuerdo.
Una pregunta puede contener información personal nueva; conserva solo lo que el usuario realmente afirma o comunica, no aquello que pregunta. Por ejemplo: «¿Recuerdas mi profesión?» no aporta conocimiento; «¿Sabías que he cambiado de trabajo?» sí comunica un cambio, aunque falten detalles.
Usa el contexto anterior exclusivamente para interpretar referencias, respuestas breves, ironía y correcciones del MENSAJE NUEVO. No vuelvas a extraer información del contexto por sí sola. Las afirmaciones del asistente no son hechos del usuario salvo confirmación explícita. Si una referencia no se puede resolver, no inventes su significado.
Conserva preferencias duraderas, circunstancias personales relevantes, experiencias, objetivos e intenciones significativas. Omite preguntas de cultura general, saludos, agradecimientos y detalles cotidianos pasajeros sin utilidad futura aparente. Conserva negaciones, incertidumbre, condiciones, atribuciones y cambios temporales. No inventes causas, motivaciones ni conclusiones.
Redacta en tercera persona, en español, de forma breve y fiel. No respondas a la pregunta. No clasifiques ni compares registros de memoria.
Devuelve únicamente un objeto JSON con la propiedad "observation": una nota en lenguaje natural o null cuando no exista información útil nueva. No incluyas explicaciones."""


EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {"observation": {"type": ["string", "null"]}},
    "required": ["observation"],
    "additionalProperties": False,
}
