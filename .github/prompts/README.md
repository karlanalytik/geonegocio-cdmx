# Prompts del proyecto

Prompts reutilizables para trabajar con asistentes de IA (GitHub Copilot, Claude, etc.) en
geonegocio-cdmx. Copilot en VS Code los reconoce como *prompt files*: se invocan en el chat con
`/` seguido del nombre del archivo.

## Cómo guardar un prompt

1. Copia `plantilla.prompt.md` y renómbrala `<tema>.prompt.md` en `snake_case` y en español
   (ej. `revisar_reglas_dq.prompt.md`, `mapa_oportunidad.prompt.md`).
2. Llena `description` (una línea) y el cuerpo: objetivo, contexto y entregable esperado.
3. Haz commit junto con el trabajo que lo usa.

Los prompts siguen las reglas de `.github/copilot-instructions.md` y `CLAUDE.md`: no repitas
esas reglas aquí, solo lo propio de la tarea.
