"""Consultas de ejemplo para la interfaz.

- `EJEMPLOS_VICTIMA` (los que muestra la app): casos redactados por el abogado, cuyo cliente fue la víctima del
  delito (o su familia), que quiere saber cómo han resuelto las Salas Penales del STJ asuntos parecidos. `tipo_corpus` es el tipo del corpus
  que debería encontrarse; si es None, el tema no tiene tipo en el corpus y la app debería avisarlo.
- `EJEMPLOS_TRIBUNAL`: temas planteados por el tribunal de alzada que estudia un toca (segundo perfil de usuario de
  la interfaz, `PERFILES`).
- `EJEMPLOS_PENALES`: los mismos temas redactados como los plantearía un defensor en apelación. Ya no se
  muestran en la app; se conservan sin cambios porque la evaluación (`evaluacion/regresion.py`, errores, modelos)
  y sus corridas guardadas se hicieron con ellos.
- Las consultas penales de la línea base están en `evaluacion/regresion.py`.

Estos ejemplos son para demostrar la app: **no** forman parte del conjunto de evaluación (que debe redactarse
de forma independiente, ver `evaluacion/README.md`).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Ejemplo:
    materia: str
    tipo: str
    texto: str
    etapa: str | None = None          # acto impugnado o etapa del caso
    tipo_corpus: str | None = ""      # "" = no verificado (línea base); None = sin tipo en el corpus
    perfil: str = "abogado"           # perfil de usuario: una de las claves de PERFILES

    @property
    def sin_tipo_en_corpus(self) -> bool:
        return self.tipo_corpus is None

    @property
    def etiqueta(self) -> str:
        partes = [self.materia, self.tipo] + ([self.etapa] if self.etapa else [])
        return " · ".join(partes) + (" (sin tipo en el corpus)" if self.sin_tipo_en_corpus else "")


EJEMPLOS_PENALES: list[Ejemplo] = [
    Ejemplo("Penal", "Robo calificado",
            "Mi defendido fue vinculado a proceso porque supuestamente le arrebató el celular a una mujer en una parada "
            "de camión, amagándola con un cuchillo. La única prueba es el señalamiento de la víctima en un "
            "reconocimiento por fotografía hecho sin presencia de defensor. Quiero apelar el auto de vinculación.",
            "Vinculación a proceso", "penal/robo-calificado"),
    Ejemplo("Penal", "Robo equiparado",
            "Condenaron a mi cliente en juicio oral por tener en su taller autopartes de un vehículo con reporte de robo. "
            "Él sostiene que las compró sin saber su origen y presentó notas de compra. Busco precedentes sobre cómo "
            "valora la Sala el conocimiento del origen ilícito para apelar la sentencia.",
            "Sentencia de juicio oral", "penal/robo-equiparado"),
    Ejemplo("Penal", "Homicidio calificado",
            "Al imputado se le impuso prisión preventiva por homicidio calificado con ventaja. La defensa sostiene que "
            "tiene arraigo (domicilio, trabajo y familia en Guadalajara) y que el Ministerio Público no justificó el "
            "riesgo de fuga. Necesito resoluciones de apelación sobre medidas cautelares en estos casos.",
            "Prisión preventiva", "penal/homicidio-calificado"),
    Ejemplo("Penal", "Homicidio calificado en grado de tentativa",
            "Mi representado disparó contra otra persona durante una discusión y la lesionó en una pierna; el Ministerio "
            "Público lo acusa de tentativa de homicidio calificado. La defensa sostiene que solo hubo lesiones porque no "
            "se acreditó la intención de matar. ¿Cómo ha resuelto la Sala la reclasificación en apelación?",
            "Sentencia de juicio oral", "penal/homicidio-calificado-en-grado-de-tentativa"),
    Ejemplo("Penal", "Violencia familiar",
            "Mi cliente fue sentenciado por violencia familiar con base casi exclusivamente en la declaración de su "
            "expareja y un dictamen psicológico practicado meses después. Quiero saber si la Sala ha revocado condenas "
            "por insuficiencia probatoria en casos similares.",
            "Sentencia de juicio oral", "penal/violencia-familiar"),
    Ejemplo("Penal", "Abuso sexual infantil",
            "Se condenó a mi defendido por tocamientos a una niña de 9 años. La defensa alega contradicciones entre la "
            "entrevista inicial de la menor y su declaración en juicio, y que la perito no siguió el protocolo. "
            "Busco cómo valora la Sala el testimonio de menores y los agravios de la defensa en apelación.",
            "Sentencia de juicio oral", "penal/abuso-sexual-infantil"),
    Ejemplo("Penal", "Violación",
            "Mi cliente fue vinculado a proceso por violación; la denunciante y él tenían una relación previa y hay "
            "mensajes posteriores al hecho. La defensa apela la vinculación porque el dato de prueba médico no es "
            "concluyente. ¿Qué criterios ha seguido la Sala?",
            "Vinculación a proceso", "penal/violacion"),
    Ejemplo("Penal", "Fraude",
            "El Ministerio Público apeló el auto de no vinculación a proceso dictado a favor de mi cliente, acusado de "
            "fraude por no entregar un terreno que vendió. La defensa sostiene que es un incumplimiento civil de "
            "contrato y no un engaño. Necesito precedentes para contestar los agravios del Ministerio Público.",
            "No vinculación (apela el MP)", "penal/fraude"),
    Ejemplo("Penal", "Despojo de inmuebles",
            "Se vinculó a proceso a mi defendido por despojo porque ocupó una casa que, según él, le cedió verbalmente "
            "el dueño anterior hace años. La defensa sostiene que es un conflicto de posesión que debe resolverse en "
            "la vía civil. Busco resoluciones de la Sala sobre este argumento.",
            "Vinculación a proceso", "penal/despojo-de-inmuebles"),
    Ejemplo("Penal", "Homicidio culposo (tránsito)",
            "Mi cliente atropelló a un peatón que murió; se le condenó por homicidio a título de culpa. La defensa "
            "sostiene que el peatón cruzó fuera de la zona peatonal y que el peritaje de tránsito no determinó la "
            "velocidad. Quiero apelar la individualización de la pena y la reparación del daño.",
            "Sentencia de juicio oral", "penal/homicidio-a-titulo-de-culpa"),
    Ejemplo("Penal", "Narcomenudeo",
            "Detuvieron a mi defendido en la calle y los policías dicen que le encontraron bolsitas con cristal en una "
            "revisión. La defensa alega que la revisión fue ilegal porque no había motivo para detenerlo. Busco "
            "resoluciones de apelación sobre la legalidad de la detención y la exclusión de la prueba.",
            "Vinculación a proceso", "penal/contra-la-salud-en-su-modalidad-de-narcomenudeo"),
    Ejemplo("Penal", "Abandono de familiares",
            "Condenaron a mi cliente por dejar de pagar la pensión de sus hijos durante un año. Él perdió su empleo y "
            "tiene constancias de que buscó trabajo. Busco precedentes en los que la Sala haya valorado la "
            "imposibilidad económica como causa para absolver o modificar la pena.",
            "Sentencia de juicio oral", "penal/abandono-de-familiares"),
    Ejemplo("Penal", "Secuestro agravado",
            "A mi defendido se le acusa de participar en un secuestro como quien cuidaba a la víctima en una casa de "
            "seguridad. La defensa sostiene que no se acreditó su intervención y que el reconocimiento fue "
            "inducido. Necesito precedentes sobre la apelación de sentencias condenatorias por secuestro.",
            "Sentencia de juicio oral", "penal/secuestro-agravado"),
    Ejemplo("Penal", "Lesiones calificadas",
            "Mi cliente lesionó a un vecino con un tubo durante una pelea iniciada por el vecino; se le imputan "
            "lesiones calificadas. La defensa alega legítima defensa. ¿Cómo ha resuelto la Sala la excluyente de "
            "legítima defensa en apelación?",
            "Sentencia de juicio oral", "penal/lesiones-calificadas"),
    Ejemplo("Penal", "Justicia para adolescentes",
            "Mi defendido tiene 16 años y se le impuso una medida de internamiento por robo con violencia. La defensa "
            "considera que la medida es desproporcionada y que debió aplicarse una medida en libertad conforme a la "
            "Ley Nacional del Sistema Integral de Justicia Penal para Adolescentes.",
            "Medida de internamiento", None),
    Ejemplo("Penal", "Ejecución de sentencia",
            "Mi cliente ya cumplió más de la mitad de su pena por robo y el juez de ejecución le negó la libertad "
            "condicionada. Quiero apelar la negativa con precedentes sobre los requisitos de la Ley Nacional de "
            "Ejecución Penal.",
            "Libertad condicionada", None),
]


EJEMPLOS_VICTIMA: list[Ejemplo] = [
    Ejemplo("Penal", "Robo calificado",
            "Mi cliente fue asaltado en una parada de autobús: un hombre lo amenazó con un cuchillo y lo despojó de su "
            "teléfono celular. Lo reconoció en unas fotografías y el imputado fue vinculado a proceso; su defensa "
            "apeló el auto de vinculación. Interesa conocer cómo ha resuelto la Sala apelaciones semejantes y qué "
            "valor otorga al reconocimiento.",
            "Vinculación a proceso", "penal/robo-calificado"),
    Ejemplo("Penal", "Robo equiparado",
            "A mi cliente le robaron su camioneta y la policía localizó varias de sus autopartes en un taller. El "
            "propietario del taller fue condenado y apeló con el argumento de que las adquirió sin conocer su "
            "procedencia ilícita. Interesa conocer cómo ha resuelto la Sala estos asuntos y qué criterio sigue "
            "respecto de la reparación del daño.",
            "Sentencia de juicio oral", "penal/robo-equiparado"),
    Ejemplo("Penal", "Homicidio calificado",
            "Represento a la familia de un hombre privado de la vida. Al imputado se le impuso prisión preventiva por "
            "homicidio calificado y su defensa apeló la medida para que el proceso continúe en libertad. Interesa "
            "conocer cómo ha resuelto la Sala las apelaciones sobre prisión preventiva en homicidios.",
            "Prisión preventiva", "penal/homicidio-calificado"),
    Ejemplo("Penal", "Homicidio calificado en grado de tentativa",
            "Un vecino disparó contra mi cliente durante una discusión y lo hirió en una pierna. El Ministerio "
            "Público lo acusa de tentativa de homicidio calificado y su defensa solicita la reclasificación a "
            "lesiones. Interesa conocer cómo ha resuelto la Sala la reclasificación en apelación.",
            "Sentencia de juicio oral", "penal/homicidio-calificado-en-grado-de-tentativa"),
    Ejemplo("Penal", "Violencia familiar",
            "Mi clienta denunció a su expareja por violencia familiar, quien fue condenado con base en la declaración "
            "de ella y un dictamen psicológico. El sentenciado apeló por estimar insuficientes las pruebas. Interesa "
            "conocer cómo valora la Sala estas pruebas y si suele confirmar las condenas.",
            "Sentencia de juicio oral", "penal/violencia-familiar"),
    Ejemplo("Penal", "Abuso sexual infantil",
            "Represento a la madre de una niña de 9 años que sufrió tocamientos por parte de un familiar. Se dictó "
            "sentencia condenatoria y la defensa apeló alegando contradicciones entre la entrevista inicial de la "
            "niña y su declaración en juicio. Interesa conocer cómo valora la Sala el testimonio de menores en "
            "apelación.",
            "Sentencia de juicio oral", "penal/abuso-sexual-infantil"),
    Ejemplo("Penal", "Violación",
            "Mi clienta denunció a su expareja por violación y este fue vinculado a proceso. Su defensa apeló con el "
            "argumento de que existía una relación previa y de que el examen médico no fue concluyente. Interesa "
            "conocer los criterios que ha seguido la Sala en estos asuntos.",
            "Vinculación a proceso", "penal/violacion"),
    Ejemplo("Penal", "Fraude",
            "Mi cliente pagó la totalidad del precio de un terreno y el vendedor nunca se lo entregó. El juez no "
            "vinculó a proceso al vendedor por considerar que se trata de un asunto civil, y el Ministerio Público "
            "apeló. Interesa conocer cómo ha resuelto la Sala si estos casos constituyen fraude o incumplimiento de "
            "contrato.",
            "No vinculación (apela el MP)", "penal/fraude"),
    Ejemplo("Penal", "Despojo de inmuebles",
            "Una persona ocupó sin derecho la casa de mi cliente y afirma que el propietario anterior se la cedió "
            "verbalmente. Fue vinculada a proceso por despojo y su defensa apeló con el argumento de que se trata de "
            "un conflicto civil. Interesa conocer cómo ha resuelto la Sala este argumento.",
            "Vinculación a proceso", "penal/despojo-de-inmuebles"),
    Ejemplo("Penal", "Homicidio culposo (tránsito)",
            "Represento a los hijos de un peatón que murió atropellado. El conductor fue condenado por homicidio "
            "culposo y apeló la pena y la reparación del daño, con el argumento de que el peatón cruzó fuera de la "
            "zona peatonal. Interesa conocer cómo resuelve la Sala la reparación del daño en estos casos.",
            "Sentencia de juicio oral", "penal/homicidio-a-titulo-de-culpa"),
    Ejemplo("Penal", "Amenazas",
            "Un vecino amenazó de muerte a mi cliente en varias ocasiones, en persona y por mensajes. Ya se presentó "
            "la denuncia por amenazas. Interesa conocer cómo ha resuelto la Sala estos asuntos y qué pruebas "
            "considera.",
            "Sentencia de juicio oral", "penal/amenazas"),
    Ejemplo("Penal", "Abandono de familiares",
            "La expareja de mi clienta dejó de cubrir la pensión alimenticia de sus hijos durante un año. Fue "
            "condenado por abandono de familiares y apeló con el argumento de que perdió su empleo. Interesa conocer "
            "cómo ha resuelto la Sala estos asuntos y qué criterio sigue sobre el pago de lo adeudado.",
            "Sentencia de juicio oral", "penal/abandono-de-familiares"),
    Ejemplo("Penal", "Secuestro agravado",
            "Mi cliente fue secuestrado y permaneció varios días en una casa de seguridad. Uno de sus custodios fue "
            "condenado y apeló con el argumento de que el reconocimiento fue inducido. Interesa conocer cómo ha "
            "resuelto la Sala las apelaciones en casos de secuestro.",
            "Sentencia de juicio oral", "penal/secuestro-agravado"),
    Ejemplo("Penal", "Lesiones calificadas",
            "Un vecino lesionó gravemente a mi cliente con un tubo durante una discusión. El vecino fue condenado por "
            "lesiones calificadas y su defensa apeló la sentencia con el argumento de que actuó en legítima defensa. "
            "Interesa conocer cómo ha resuelto la Sala la legítima defensa en apelación.",
            "Sentencia de juicio oral", "penal/lesiones-calificadas"),
    Ejemplo("Penal", "Justicia para adolescentes",
            "Un adolescente de 16 años asaltó con violencia a mi cliente y se le impuso una medida de internamiento. "
            "Su defensa apeló por considerarla desproporcionada. Interesa conocer cómo se resuelven estas "
            "apelaciones conforme a la Ley Nacional del Sistema Integral de Justicia Penal para Adolescentes.",
            "Medida de internamiento", None),
    Ejemplo("Penal", "Ejecución de sentencia",
            "La persona que robó en el negocio de mi cliente ha cumplido más de la mitad de su pena y solicitó la "
            "libertad condicionada; el juez de ejecución la negó y el sentenciado apeló. Interesa conocer qué "
            "requisitos de la Ley Nacional de Ejecución Penal revisa la Sala en estos casos.",
            "Libertad condicionada", None),
]


# Segundo perfil de usuario: el tribunal de alzada que estudia un toca.
EJEMPLOS_TRIBUNAL: list[Ejemplo] = [
    Ejemplo("Penal", "Robo calificado",
            "Toca en estudio: la defensa apela el auto de vinculación a proceso por robo calificado; el único dato "
            "de prueba es un reconocimiento por fotografía hecho sin defensor. Se buscan los criterios con que las "
            "Salas han calificado agravios semejantes, a fin de resolver con congruencia.",
            "Vinculación a proceso", "penal/robo-calificado", "tribunal"),
    Ejemplo("Penal", "Homicidio calificado",
            "Toca en estudio: la defensa apela la prisión preventiva impuesta por homicidio calificado; alega arraigo "
            "y que no se justificó el riesgo de fuga. Se buscan resoluciones previas de las Salas sobre esta "
            "medida cautelar.",
            "Prisión preventiva", "penal/homicidio-calificado", "tribunal"),
    Ejemplo("Penal", "Abuso sexual infantil",
            "Toca en estudio: la defensa apela la sentencia condenatoria por abuso sexual infantil y alega "
            "contradicciones en el testimonio de la menor. Interesa conocer cómo han valorado las Salas el testimonio "
            "de menores en apelación.",
            "Sentencia de juicio oral", "penal/abuso-sexual-infantil", "tribunal"),
    Ejemplo("Penal", "Fraude",
            "Toca en estudio: el Ministerio Público apela el auto de no vinculación a proceso por fraude en la venta "
            "de un terreno; el juez consideró que es un incumplimiento civil. Interesa conocer cómo han resuelto las "
            "Salas esa distinción.",
            "No vinculación (apela el MP)", "penal/fraude", "tribunal"),
]

# Perfiles de usuario de la interfaz. Ambos resuelven el mismo problema (localizar y leer los precedentes de las
# Salas Penales); el abogado es el usuario principal. La persona sin formación jurídica queda fuera del alcance.
PERFILES: dict[str, str] = {
    "abogado": "Abogado (defensor o asesor jurídico)",
    "tribunal": "Tribunal de alzada (Sala Penal)",
}

# La interfaz muestra los ejemplos de los dos perfiles, cada uno con los suyos (penal, el alcance del proyecto).
EJEMPLOS: list[Ejemplo] = EJEMPLOS_VICTIMA + EJEMPLOS_TRIBUNAL


def ejemplos_de(perfil: str) -> list[Ejemplo]:
    return [e for e in EJEMPLOS if e.perfil == perfil]
