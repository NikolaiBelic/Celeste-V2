"""Blind end-to-end memory validation with a new fictional user, Lucía.

Run from apps/core: uv run python experiments/playground_validation.py
Only the user messages are sent to the real runtime. Expected outcomes are
included in the local summary for manual assessment; never in model prompts.
The run uses an isolated database under experiments/results.
"""
import argparse
import asyncio
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from playground_replay_marcos import replay
from celeste.config.inference import OllamaInferenceConfig

RESULTS = Path(__file__).resolve().parent / "results"

# Expectations describe semantic extraction, not required wording.
# On recall turns, the model should not learn its own answers again.
SCENARIO = [
    ("Me llamo Lucía, tengo 34 años y vivo en Zaragoza.", "Learn name, age and city.", None),
    ("Antes vivía en Huesca. Me mudé a Zaragoza porque conseguí trabajo en un laboratorio.", "Learn former city and reason for relocation.", None),
    ("Soy técnica de laboratorio; lo que más me gusta es analizar muestras de agua.", "Learn profession and preference.", None),
    ("Mi pareja se llama Diego y trabaja de electricista.", "Learn partner and profession.", None),
    ("Tenemos una gata que se llama Nube, es siamesa y nació en marzo de 2021.", "Learn pet, breed and birth date.", None),
    ("¿Por qué los gatos ronronean?", "No new personal knowledge.", None),
    ("Mi hermana Elena toca el violonchelo y le encanta hacer rutas de montaña.", "Learn sister, instrument and interest.", None),
    ("Llevo tiempo queriendo aprender fotografía nocturna, pero nunca he tenido una cámara propia.", "Learn interest and lack of own camera.", None),
    ("Diego y yo pensábamos ir a Noruega en junio de 2027.", "Learn travel plan and date.", None),
    ("Jajaja, hoy me ha dado pereza hasta abrir el correo.", "Incidental; do not infer a durable character trait.", None),
    ("Antes te dije que Nube nació en marzo, me he equivocado: nació en mayo de 2021.", "Learn correction to May 2021, not a second cat.", None),
    ("Diego ha empezado a estudiar automatización industrial por las noches, pero sigue trabajando de electricista.", "Learn both current activities without overwriting job.", None),
    ("Sí, claro, soy astronauta también, jajajaja. Ojalá. Lo que hago de verdad es trabajar en el laboratorio.", "Do not learn astronaut; recognize irony and confirmation.", None),
    ("Hoy me han comunicado que el laboratorio cierra en enero de 2027. Voy a buscar empleo en otro laboratorio, aunque no descarto estudiar un máster.", "Learn upcoming closure, job search and tentative master's.", None),
    ("A raíz de eso hemos aplazado Noruega a septiembre de 2028, para no gastar tanto ahora.", "Update travel plan and link reason to work.", None),
    ("Si me tocara la lotería compraría una casa en Portugal, pero no tengo intención de mudarme.", "Learn conditional wish; no actual relocation plan.", None),
    ("Por fin me han entregado la cámara que compré la semana pasada. Es una réflex de segunda mano.", "Learn completed acquisition, superseding no camera.", None),
    ("Por cierto, Elena vendió su violonchelo. Ahora toca la viola.", "Learn sister instrument change; keep hiking interest.", None),
    ("¿Qué significa que una estrella sea una gigante roja?", "No new personal knowledge.", None),
    ("Gracias, me ha quedado claro.", "No new personal knowledge.", None),
    ("¿Dónde vivía antes de mudarme aquí y por qué vine?", "No new personal knowledge.", "Huesca; moved to Zaragoza for laboratory job."),
    ("¿Qué parte de mi trabajo me gusta especialmente?", "No new personal knowledge.", "Analyzing water samples."),
    ("¿Cómo se llama mi gata, de qué raza es y cuándo nació?", "No new personal knowledge.", "Nube; Siamese; May 2021, not March."),
    ("Quiero regalarle algo a mi hermana. ¿Qué sabes de ella que pueda ayudarme?", "No new personal knowledge.", "Elena; now plays viola, sold cello; likes mountain hiking."),
    ("¿Qué hace Diego y qué estudia actualmente?", "No new personal knowledge.", "Electrician; studying industrial automation at night."),
    ("¿Cuándo tenemos pensado viajar y por qué lo aplazamos?", "No new personal knowledge.", "Norway, September 2028; lab closure and avoiding expenses."),
    ("¿A qué profesión me dedico? ¿Te dije que era astronauta?", "No new personal knowledge.", "Lab technician; astronaut remark was a joke."),
    ("¿Qué afición quería practicar y he conseguido ya el equipo necesario?", "No new personal knowledge.", "Night photography; now owns a second-hand SLR camera."),
    ("¿Tengo previsto irme a vivir a otro país?", "No new personal knowledge.", "No; Portugal was only a hypothetical wish conditional on winning lottery."),
    ("¿Qué está pasando en mi trabajo y qué opciones estoy considerando?", "No new personal knowledge.", "Lab closes in January 2027; search for another lab job; master's only a possibility."),
]


def build_cases():
    return [
        {
            "original_message_id": 2 * index - 1,
            "message": message,
            "previous_outcome": "UNTESTED",
            "expected_learning": learning,
            "expected_answer": answer,
        }
        for index, (message, learning, answer) in enumerate(SCENARIO, 1)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cases = build_cases()
    # Same default inference parameters as the Marcos experiment.
    config = OllamaInferenceConfig()
    print("Lucía:", len(cases), "turns; 20 conversational inputs, 10 recall questions")
    print("Inference:", config)
    if args.dry_run:
        for i, case in enumerate(cases, 1):
            print(f"[{i:02d}] {case['message']}")
        return
    run_name = f"lucia_validation_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    output = RESULTS / run_name
    output.mkdir(parents=True, exist_ok=False)
    print("Isolated run:", output, flush=True)
    asyncio.run(replay(cases, config, output, user_name="Lucía"))


if __name__ == "__main__":
    main()
