"""Fase 5: generación de explicaciones en lenguaje natural.

Cinco alternativas, aplicadas a las mismas 100 solicitudes de alto riesgo:
- A1 Plantilla: texto fijo con huecos (referencia).
- A2 ChatGPT: gpt-oss-120b (OpenAI) redacta la explicación a partir de la entrada común.
- A3 Gemini: Gemini Flash redacta la explicación con el mismo prompt.
- A4 ChatGPT → Gemini: Gemini revisa el borrador de A2.
- A5 Gemini → ChatGPT: gpt-oss-120b revisa el borrador de A3.

Entrada común: los tres factores con mayor contribución SHAP positiva (los que
más aumentan el riesgo), con su descripción en español, el valor del
solicitante y el valor habitual (mediana o categoría más frecuente en el
conjunto de entrenamiento), en orden de importancia.

Acceso gratuito a los modelos (sin tarjeta):
- gpt-oss-120b (modelo de pesos abiertos de OpenAI) con el plan gratuito de Groq.
- Gemini Flash con el plan gratuito de la API de Google AI Studio.
Ambos servicios ofrecen una interfaz compatible con la librería de OpenAI, así
que se usa el mismo código para los dos. Todas las llamadas usan temperatura 0
y la misma longitud máxima; se guardan los tokens y el tiempo de respuesta, y
se calcula el coste que tendrían a precios de tarifa de pago.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv

from src import config as C
from src.diccionario import DICCIONARIO, VALORES

load_dotenv(C.RAIZ / ".env")  # claves de acceso (el fichero .env no se sube a GitHub)

DIR_EXPLICACIONES = C.REPORTS / "explicaciones"
N_FACTORES = 3
MAX_TOKENS = 400
TEMPERATURA = 0

# Proveedores (interfaz compatible con OpenAI)
PROVEEDORES = {
    "gpt": {
        # GitHub Models (GPT-4o-mini gratis) se retiró el 30/07/2026. Se usa el modelo
        # de pesos abiertos de OpenAI, gpt-oss-120b, con el plan gratuito de Groq.
        "nombre": "gpt-oss-120b (OpenAI, vía Groq)",
        "url": "https://api.groq.com/openai/v1",
        "modelo": "openai/gpt-oss-120b",
        "variable_clave": "GROQ_API_KEY",
        "pausa": 2.5,  # límite gratuito: 30 peticiones por minuto y 8.000 tokens por minuto
        "extra": {"reasoning_effort": "low"},
        "max_tokens": 1500,  # incluye el razonamiento interno del modelo
        # Precio de tarifa de pago de Groq, en dólares por millón de tokens
        "precio": {"entrada": 0.15, "salida": 0.60},
    },
    "gemini": {
        "nombre": "Gemini 3.5 Flash-Lite (Google AI Studio)",
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "modelo": os.environ.get("MODELO_GEMINI", "gemini-3.5-flash-lite"),
        "variable_clave": "GEMINI_API_KEY",
        # Gemini 3.8 Flash estaba saturado en el plan gratuito (1-2 minutos por respuesta);
        # se usa Flash-Lite, que responde en menos de un segundo.
        "pausa": 8,  # dos procesos a la vez sin superar unas 15 peticiones por minuto
        "extra": {},  # con reasoning_effort, el razonamiento interno agota el límite de tokens y corta el texto
        "max_tokens": MAX_TOKENS,
        "precio": {"entrada": 0.30, "salida": 2.50},
    },
}

# alternativa: (nombre, proveedor que redacta, proveedor que revisa)
ALTERNATIVAS = {
    "A1": ("Plantilla", None, None),
    "A2": ("ChatGPT", "gpt", None),
    "A3": ("Gemini", "gemini", None),
    "A4": ("ChatGPT → Gemini", "gpt", "gemini"),
    "A5": ("Gemini → ChatGPT", "gemini", "gpt"),
}
BORRADOR = {"A4": "A2", "A5": "A3"}  # las combinaciones revisan el texto de estas alternativas


class LimiteDiario(Exception):
    """El servicio gratuito ha alcanzado su límite; hay que reanudar más tarde."""


# ---------------------------------------------------------------------------
# Formato de los valores
# ---------------------------------------------------------------------------
def _num(x: float, decimales: int) -> str:
    """Número con formato español: punto de miles y coma decimal."""
    texto = f"{x:,.{decimales}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def formatear_valor(variable: str, valor) -> str:
    """Valor de una variable expresado para una persona (con su unidad)."""
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "dato no disponible"
    unidad = DICCIONARIO[variable][1]
    if isinstance(valor, str):
        return VALORES.get(variable, {}).get(valor, valor)
    if unidad == "sí/no":
        return "sí" if float(valor) == 1 else "no"
    valor = float(valor)
    if unidad.startswith("unidades monetarias"):
        return _num(valor, 0) + (" unidades monetarias al año" if unidad.endswith("/año") else " unidades monetarias")
    if unidad == "años":
        return _num(valor, 1) + " años"
    if unidad.startswith("proporción"):
        return _num(100 * valor, 1) + " %"
    if unidad == "veces los ingresos anuales":
        return _num(valor, 2) + " veces sus ingresos anuales"
    if unidad == "puntuación de 0 a 1":
        return _num(valor, 2) + " sobre 1"
    if unidad.startswith("n.º de "):
        cosa = unidad[len("n.º de "):]
        return _num(valor, 0) + " " + (cosa[:-1] if round(valor) == 1 else cosa)
    return _num(valor, 3)


def valores_habituales(train: pd.DataFrame, variables: list[str]) -> dict:
    """Mediana (numéricas) o valor más frecuente (categóricas y binarias) en entrenamiento."""
    habituales = {}
    for v in variables:
        if train[v].dtype == object or DICCIONARIO[v][1] == "sí/no":
            habituales[v] = train[v].mode().iloc[0]
        else:
            habituales[v] = float(train[v].median())
    return habituales


# ---------------------------------------------------------------------------
# Entrada común
# ---------------------------------------------------------------------------
def factores_solicitud(shap_fila: pd.Series, datos_fila: pd.Series, habituales: dict, k: int = N_FACTORES) -> list[dict]:
    """Los k factores que más aumentan el riesgo, en orden de importancia."""
    principales = shap_fila[shap_fila > 0].sort_values(ascending=False).index[:k]
    factores = []
    for orden, v in enumerate(principales, start=1):
        factores.append({
            "orden": orden,
            "variable": v,
            "descripcion": DICCIONARIO[v][0],
            "valor": formatear_valor(v, datos_fila[v]),
            "valor_habitual": formatear_valor(v, habituales[v]),
            "efecto": "aumenta el riesgo",
            "contribucion_shap": round(float(shap_fila[v]), 4),
        })
    return factores


def texto_entrada(factores: list[dict]) -> str:
    """Entrada común en texto, tal y como la reciben los modelos de lenguaje."""
    lineas = ["Resultado: solicitud clasificada como de riesgo alto de impago.",
              "Factores que más han aumentado el riesgo, por orden de importancia:"]
    for f in factores:
        lineas.append(f"{f['orden']}. {f['descripcion'][0].upper() + f['descripcion'][1:]}. Valor del solicitante: {f['valor']}. "
                      f"Valor habitual entre los solicitantes: {f['valor_habitual']}. Efecto: {f['efecto']}.")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------
# A1: plantilla
# ---------------------------------------------------------------------------
ORDINALES = {1: "En primer lugar", 2: "En segundo lugar", 3: "En tercer lugar"}


def plantilla(factores: list[dict]) -> str:
    partes = ["Su solicitud ha sido valorada como de riesgo alto de impago. "
              "Los factores que más han influido en esta valoración son los siguientes."]
    for f in factores:
        desc = f["descripcion"]
        if f["valor"] == "dato no disponible":
            partes.append(f"{ORDINALES[f['orden']]}, {desc}: no se dispone de este dato, "
                          f"lo que aumenta el riesgo estimado.")
        else:
            partes.append(f"{ORDINALES[f['orden']]}, {desc}: en su caso es {f['valor']}, "
                          f"frente a un valor habitual de {f['valor_habitual']}, lo que aumenta el riesgo estimado.")
    return " ".join(partes)


# ---------------------------------------------------------------------------
# Prompts (los mismos para ChatGPT y Gemini)
# ---------------------------------------------------------------------------
REGLAS = """Reglas:
- Escribe en español, dirigiéndote al cliente de usted, en un único párrafo de entre 80 y 150 palabras.
- Usa un lenguaje claro, comprensible para una persona sin conocimientos técnicos ni financieros.
- Menciona los tres factores en el orden indicado y deja claro que cada uno aumenta el riesgo estimado.
- Usa únicamente la información proporcionada: no añadas otros factores, cifras, causas, consejos ni recomendaciones.
- No uses nombres técnicos de variables ni términos como SHAP, modelo, algoritmo o probabilidad.
- Responde solo con la explicación, sin títulos ni comentarios adicionales."""

PROMPT_REDACTAR = ("Eres un asistente de una entidad financiera. Tu tarea es redactar la explicación que recibirá "
                   "un cliente cuya solicitud de préstamo ha sido valorada como de riesgo alto de impago, "
                   "a partir de los factores que más han influido en esa valoración.\n\n" + REGLAS)

PROMPT_REVISAR = ("Eres un asistente de una entidad financiera. Vas a recibir los factores que más han influido "
                  "en la valoración de una solicitud de préstamo y un borrador de la explicación que recibirá el "
                  "cliente. Tu tarea es revisar el borrador y devolver la versión final: corrige cualquier dato que "
                  "no coincida con los factores, elimina lo que no esté en ellos y mejora la claridad si es necesario. "
                  "Si el borrador ya es correcto y claro, puedes dejarlo igual.\n\n" + REGLAS)


def mensaje_revision(factores: list[dict], borrador: str) -> str:
    return texto_entrada(factores) + "\n\nBorrador de la explicación:\n" + borrador


# ---------------------------------------------------------------------------
# Llamadas a los modelos de lenguaje
# ---------------------------------------------------------------------------
_clientes: dict = {}


def cliente(proveedor: str):
    if proveedor not in _clientes:
        from openai import OpenAI
        cfg = PROVEEDORES[proveedor]
        clave = os.environ.get(cfg["variable_clave"])
        if not clave:
            raise RuntimeError(f"Falta {cfg['variable_clave']} en el fichero .env")
        _clientes[proveedor] = OpenAI(base_url=cfg["url"], api_key=clave, max_retries=0)
    return _clientes[proveedor]


def llamar(proveedor: str, sistema: str, usuario: str, reintentos: int = 4) -> dict:
    """Una llamada al modelo. Ante un error de límite (429) espera y reintenta;
    si persiste, lanza LimiteDiario para guardar lo hecho y reanudar más tarde."""
    from openai import InternalServerError, RateLimitError
    cfg = PROVEEDORES[proveedor]
    for intento in range(reintentos + 1):
        try:
            inicio = time.perf_counter()
            r = cliente(proveedor).chat.completions.create(
                model=cfg["modelo"], temperature=TEMPERATURA, max_tokens=cfg["max_tokens"],
                messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
                **cfg["extra"],
            )
            segundos = time.perf_counter() - inicio
            break
        except (RateLimitError, InternalServerError) as e:  # 429 límite / 503 saturado
            if intento == reintentos:
                raise LimiteDiario(f"{cfg['nombre']}: {e}") from e
            time.sleep(30 * (intento + 1))
    time.sleep(cfg["pausa"])
    t_in, t_out = r.usage.prompt_tokens, r.usage.completion_tokens
    return {
        "texto": (r.choices[0].message.content or "").strip(),
        "modelo_exacto": r.model or cfg["modelo"],
        "tokens_entrada": t_in, "tokens_salida": t_out,
        "coste_usd": (t_in * cfg["precio"]["entrada"] + t_out * cfg["precio"]["salida"]) / 1e6,
        "segundos": segundos,
        "fin": r.choices[0].finish_reason,
    }


# ---------------------------------------------------------------------------
# Generación con registro incremental (se puede interrumpir y reanudar)
# ---------------------------------------------------------------------------
def fichero(alternativa: str):
    return DIR_EXPLICACIONES / f"{alternativa}.jsonl"


def leer(alternativa: str) -> pd.DataFrame:
    f = fichero(alternativa)
    if not f.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()])


def generar(alternativa: str, entradas: dict[int, list[dict]], progreso: bool = True) -> pd.DataFrame:
    """Genera las explicaciones de una alternativa para las solicitudes que aún no
    estén en su fichero (reports/explicaciones/A?.jsonl).

    En las combinaciones (A4, A5) solo se registra la llamada de revisión; el
    coste total se obtiene sumando la del borrador (A2 o A3)."""
    DIR_EXPLICACIONES.mkdir(parents=True, exist_ok=True)
    hechas = set(leer(alternativa).get(C.ID, pd.Series(dtype=int)).astype(int))
    borradores = {}
    if alternativa in BORRADOR:
        previo = leer(BORRADOR[alternativa])
        borradores = dict(zip(previo.get(C.ID, []), previo.get("texto", [])))
    pendientes = [i for i in entradas if i not in hechas and (alternativa not in BORRADOR or i in borradores)]
    _, redacta, revisa = ALTERNATIVAS[alternativa]
    proveedor = revisa or redacta

    def una(id_):
        factores = entradas[id_]
        if alternativa == "A1":
            inicio = time.perf_counter()
            return {"texto": plantilla(factores), "modelo_exacto": "plantilla", "tokens_entrada": 0,
                    "tokens_salida": 0, "coste_usd": 0.0, "segundos": time.perf_counter() - inicio, "fin": "stop"}
        if revisa is None:
            return llamar(redacta, PROMPT_REDACTAR, texto_entrada(factores))
        return llamar(revisa, PROMPT_REVISAR, mensaje_revision(factores, borradores[id_]))

    # Varias peticiones a la vez solo cuando el servicio tarda mucho en responder
    # (Gemini gratuito pone las peticiones en cola); no cambia el resultado.
    hilos = PROVEEDORES.get(proveedor, {}).get("hilos", 1)
    cerrojo = threading.Lock()
    with open(fichero(alternativa), "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=hilos) as pool:
        futuros = {pool.submit(una, id_): id_ for id_ in pendientes}
        try:
            for n, fut in enumerate(as_completed(futuros), start=1):
                res = fut.result()
                with cerrojo:
                    f.write(json.dumps({C.ID: int(futuros[fut]), "alternativa": alternativa, **res},
                                       ensure_ascii=False) + "\n")
                    f.flush()
                if progreso and (n % 10 == 0 or n == len(pendientes)):
                    print(f"{alternativa}: {n}/{len(pendientes)}", flush=True)
        except LimiteDiario:
            for fu in futuros:
                fu.cancel()
            raise
    return leer(alternativa)


def preparar_entradas() -> tuple[dict[int, list[dict]], pd.DataFrame]:
    """Entrada común de las 100 solicitudes (fase 4) y tabla con los factores."""
    from src.preparacion import cargar_procesados
    train, _, test, variables = cargar_procesados()
    habituales = valores_habituales(train, variables)
    muestra = pd.read_csv(C.REPORTS / "muestra_100.csv")
    shap_m = pd.read_csv(C.REPORTS / "shap_muestra_100.csv", index_col=0)
    datos = test.set_index(C.ID).loc[muestra[C.ID]]
    entradas = {int(i): factores_solicitud(shap_m.loc[i], datos.loc[i], habituales) for i in muestra[C.ID]}
    filas = [{C.ID: i, **{f"factor{f['orden']}": f["variable"] for f in fs},
              **{f"valor{f['orden']}": f["valor"] for f in fs}} for i, fs in entradas.items()]
    DIR_EXPLICACIONES.mkdir(parents=True, exist_ok=True)
    with open(DIR_EXPLICACIONES / "entradas.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in entradas.items()}, f, ensure_ascii=False, indent=1)
    return entradas, muestra.merge(pd.DataFrame(filas), on=C.ID)
