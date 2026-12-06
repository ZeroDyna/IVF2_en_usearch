#uso: python graficar.py resultados/*.txt
#si no paso archivos leo los txt de la carpeta actual
#genero las graficas, resumen.csv y resumen_informe.md
import csv
import glob
import os
import re
import sys
from collections import defaultdict

RE_CARPETA = re.compile(r"^carpeta (\S+) base (\d+) x (\d+)")
RE_ESTRUCTURA = re.compile(r"^estructura: (.+)$")
RE_ADD = re.compile(r"^add de todos los vectores: ([\d.eE+-]+) s")
RE_PRIMERA = re.compile(r"^primera busqueda.*?: ([\d.eE+-]+) s")
RE_FILA = re.compile(
    r"^k (\d+) expansion (\d+) recall@\d+ ([\d.eE+-]+)"
    r"(?: recall_tol@\d+ ([\d.eE+-]+))?"
    r" distancias por query ([\d.eE+-]+) tiempo ([\d.eE+-]+) s"
)


def leer_texto(ruta):
    #reviso si el txt viene de powershell y esta en utf16
    with open(ruta, "rb") as archivo:
        crudo = archivo.read()
    if crudo.startswith(b"\xff\xfe") or crudo.startswith(b"\xfe\xff"):
        return crudo.decode("utf-16")
    return crudo.decode("utf-8", errors="ignore")


def nombre_estructura(texto):
    return "IVF2" if "IVF" in texto else "HNSW"


def leer_archivos(rutas):
    filas = {}
    construccion = {}
    for ruta in rutas:
        carpeta = estructura = None
        dim = n = 0
        t_add = t_primera = 0.0
        for linea in leer_texto(ruta).splitlines():
            linea = linea.strip()
            #primero saco los datos de la prueba y luego leo cada resultado
            m = RE_CARPETA.match(linea)
            if m:
                carpeta = os.path.basename(os.path.normpath(m.group(1)))
                n, dim = int(m.group(2)), int(m.group(3))
                continue
            m = RE_ESTRUCTURA.match(linea)
            if m:
                estructura = nombre_estructura(m.group(1))
                continue
            m = RE_ADD.match(linea)
            if m:
                t_add = float(m.group(1))
                continue
            m = RE_PRIMERA.match(linea)
            if m:
                t_primera = float(m.group(1))
                construccion[(carpeta, estructura)] = t_add + t_primera
                continue
            m = RE_FILA.match(linea)
            if m and carpeta and estructura:
                k, e = int(m.group(1)), int(m.group(2))
                #si se repite una prueba guardo el ultimo resultado
                filas[(carpeta, estructura, k, e)] = {
                    "dataset": carpeta, "estructura": estructura, "n": n, "dim": dim,
                    "k": k, "expansion": e,
                    "recall_clave": float(m.group(3)),
                    "recall_dist": float(m.group(4)) if m.group(4) else None,
                    "distancias": float(m.group(5)), "tiempo_s": float(m.group(6)),
                }
    lista = sorted(filas.values(), key=lambda f: (f["dataset"], f["estructura"], f["k"], f["expansion"]))
    for fila in lista:
        fila["construccion_s"] = construccion.get((fila["dataset"], fila["estructura"]))
    return lista


def guardar_csv(filas):
    campos = ["dataset", "estructura", "n", "dim", "k", "expansion", "recall_clave",
              "recall_dist", "distancias", "tiempo_s", "construccion_s"]
    with open("resumen.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas)
    print("Guardado: resumen.csv")


COLORES = {"IVF2": "#d9534f", "HNSW": "#2a6fdb"}


def puntos_por_k(grupo, k, estructura):
    puntos = []
    for fila in grupo:
        if fila["k"] == k and fila["estructura"] == estructura:
            puntos.append(fila)
    puntos.sort(key=lambda fila: fila["distancias"])
    return puntos


def graficar_datasets(filas, plt):
    #separo los resultados por dataset y hago un panel por cada k
    por_dataset = defaultdict(list)
    for f in filas:
        if not f["dataset"].startswith("sint_d"):
            por_dataset[f["dataset"]].append(f)
    for dataset, grupo in por_dataset.items():
        ks = sorted({f["k"] for f in grupo})
        fig, ejes = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 4.2), squeeze=False)
        for eje, k in zip(ejes[0], ks):
            for estructura in ("HNSW", "IVF2"):
                puntos = puntos_por_k(grupo, k, estructura)
                if not puntos:
                    continue
                x = [p["distancias"] for p in puntos]
                eje.plot(x, [p["recall_clave"] for p in puntos], "o-", color=COLORES[estructura],
                         label=f"{estructura} por clave")
                con_dist = [p for p in puntos if p["recall_dist"] is not None]
                if con_dist:
                    eje.plot([p["distancias"] for p in con_dist], [p["recall_dist"] for p in con_dist],
                             "s--", color=COLORES[estructura], alpha=0.6, label=f"{estructura} por distancia")
            eje.set(xscale="log", xlabel="distancias calculadas por query", ylabel=f"recall@{k}",
                    title=f"{dataset}, k = {k}")
            eje.grid(alpha=0.3)
            eje.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        nombre = f"grafica_{dataset}.png"
        fig.savefig(nombre, dpi=150)
        plt.close(fig)
        print(f"Guardado: {nombre}")

        #grafico el error cuando el recall ya esta cerca de 1
        fig, ejes = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 4.2), squeeze=False)
        for eje, k in zip(ejes[0], ks):
            for estructura in ("HNSW", "IVF2"):
                puntos = puntos_por_k(grupo, k, estructura)
                puntos = [p for p in puntos if p["recall_clave"] >= 0.99]
                if not puntos:
                    continue
                x = [p["distancias"] for p in puntos]
                eje.plot(x, [1 - p["recall_clave"] for p in puntos], "o-", color=COLORES[estructura],
                         label=f"{estructura} por clave")
                con_dist = [p for p in puntos if p["recall_dist"] is not None]
                if con_dist:
                    y = [max(1 - p["recall_dist"], 1e-7) for p in con_dist]
                    eje.plot([p["distancias"] for p in con_dist], y, "s--", color=COLORES[estructura],
                             alpha=0.6, label=f"{estructura} por distancia")
            eje.set(xscale="log", yscale="log", xlabel="distancias calculadas por query",
                    ylabel="1 - recall (error)", title=f"{dataset}, k = {k} (zona de alta precision)")
            eje.grid(alpha=0.3, which="both")
            eje.legend(fontsize=8)
        fig.tight_layout()
        nombre = f"grafica_{dataset}_error.png"
        fig.savefig(nombre, dpi=150)
        plt.close(fig)
        print(f"Guardado: {nombre}  (error 1e-7 = recall exacto)")


def graficar_maldicion(filas, plt):
    #para los datos sinteticos comparo el recall segun la dimension
    sint = [f for f in filas if f["dataset"].startswith("sint_d") and f["k"] == 10]
    if not sint:
        return
    expansiones = sorted({f["expansion"] for f in sint})
    estilos = ["o-", "s--", "^-.", "d:"]
    fig, eje = plt.subplots(figsize=(7, 4.5))
    for estructura in ("HNSW", "IVF2"):
        for e, estilo in zip(expansiones, estilos):
            puntos = sorted((f for f in sint if f["estructura"] == estructura and f["expansion"] == e),
                            key=lambda f: f["dim"])
            if puntos:
                eje.plot([p["dim"] for p in puntos], [p["recall_clave"] for p in puntos], estilo,
                         color=COLORES[estructura], alpha=0.5 + 0.5 * (e == max(expansiones)),
                         label=f"{estructura}, expansion {e}")
    dims = sorted({f["dim"] for f in sint})
    eje.set(xscale="log", ylim=(0, 1.02), xlabel="dimension (datos uniformes, 100 000 vectores)",
            ylabel="recall@10", title="Maldicion de la dimensionalidad en los indices")
    eje.set_xticks(dims)
    eje.set_xticklabels(dims)
    eje.grid(alpha=0.3)
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("grafica_maldicion_indices.png", dpi=150)
    plt.close(fig)
    print("Guardado: grafica_maldicion_indices.png")


def fmt(x, dec=5):
    return "-" if x is None else f"{x:.{dec}f}"


def resumen_md(filas):
    #armo las tablas con los mejores resultados de cada estructura
    lineas = ["# Resumen de resultados: IVF2 vs HNSW", ""]
    lineas += ["Recall por clave: el ID devuelto esta en el ground truth.",
               "Recall por distancia: el resultado esta a una distancia menor o igual a la del "
               "k-esimo vecino verdadero con una tolerancia relativa de 0.1 % mas 1e-6.", ""]
    datasets = sorted({f["dataset"] for f in filas if not f["dataset"].startswith("sint_d")})
    for dataset in datasets:
        grupo = [f for f in filas if f["dataset"] == dataset]
        n, dim = grupo[0]["n"], grupo[0]["dim"]
        lineas += [f"## {dataset} ({n:,} vectores, {dim} dimensiones)", ""]

        lineas += ["**Construccion del indice**", "", "| Estructura | Tiempo (s) |", "|---|---|"]
        for e in ("HNSW", "IVF2"):
            t = next((f["construccion_s"] for f in grupo if f["estructura"] == e and f["construccion_s"]), None)
            lineas.append(f"| {e} | {fmt(t, 1)} |")
        lineas.append("")

        lineas += ["**Recall maximo alcanzado** (entre parentesis: distancias por query en ese punto)", "",
                   "| k | HNSW por clave | IVF2 por clave | HNSW por distancia | IVF2 por distancia |",
                   "|---|---|---|---|---|"]
        for k in sorted({f["k"] for f in grupo}):
            celdas = []
            for campo in ("recall_clave", "recall_dist"):
                for e in ("HNSW", "IVF2"):
                    pts = [f for f in grupo if f["k"] == k and f["estructura"] == e and f[campo] is not None]
                    if not pts:
                        celdas.append("-")
                        continue
                    mejor = max(pts, key=lambda f: (f[campo], -f["distancias"]))
                    celdas.append(f"{mejor[campo]:.6f} ({mejor['distancias']:,.0f})")
            lineas.append(f"| {k} | " + " | ".join(celdas) + " |")
        lineas.append("")

        lineas += ["**Distancias por query necesarias para llegar a un recall por clave**", "",
                   "| k | Recall objetivo | HNSW | IVF2 |", "|---|---|---|---|"]
        for k in sorted({f["k"] for f in grupo}):
            for objetivo in (0.95, 0.99, 0.999):
                celdas = []
                for e in ("HNSW", "IVF2"):
                    pts = [f for f in grupo if f["k"] == k and f["estructura"] == e
                           and f["recall_clave"] >= objetivo]
                    celdas.append(f"{min(p['distancias'] for p in pts):,.0f}" if pts else "no llega")
                lineas.append(f"| {k} | {objetivo} | {celdas[0]} | {celdas[1]} |")
        lineas.append("")

    sint = [f for f in filas if f["dataset"].startswith("sint_d") and f["k"] == 10]
    if sint:
        lineas += ["## Maldicion de la dimensionalidad en los indices",
                   "", "Datos uniformes, 100 000 vectores, 1 000 queries, recall@10 por clave.", ""]
        columnas = sorted({(f["estructura"], f["expansion"]) for f in sint})
        lineas.append("| Dimension | " + " | ".join(f"{e} exp {x}" for e, x in columnas) + " |")
        lineas.append("|---" * (len(columnas) + 1) + "|")
        for dim in sorted({f["dim"] for f in sint}):
            celdas = []
            for e, x in columnas:
                p = next((f for f in sint if f["dim"] == dim and f["estructura"] == e and f["expansion"] == x), None)
                celdas.append(fmt(p["recall_clave"], 3) if p else "-")
            lineas.append(f"| {dim} | " + " | ".join(celdas) + " |")
        lineas.append("")

    tabla = "maldicion_concentracion_tabla.txt"
    if os.path.isfile(tabla):
        texto = [l for l in leer_texto(tabla).splitlines() if l.strip() and not l.startswith("Guardado")]
        lineas += ["## Concentracion de distancias", "",
                   "Contraste = (d_max - d_min) / d_min; cercano/medio = d_min / d_promedio; "
                   "dimension intrinseca estimada con MLE (Levina-Bickel, subestima en dimensiones altas).", "",
                   "```"] + texto + ["```", ""]

    with open("resumen_informe.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lineas))
    print("Guardado: resumen_informe.md")


def main():
    rutas = sys.argv[1:] or glob.glob("*.txt")
    archivos = []
    for patron in rutas:
        encontrados = glob.glob(patron)
        if encontrados:
            archivos.extend(encontrados)
        else:
            archivos.append(patron)
    rutas = archivos
    #ordeno los archivos por fecha para quedarme con la ultima prueba
    rutas = sorted({r for r in rutas if os.path.isfile(r)}, key=os.path.getmtime)
    filas = leer_archivos(rutas)
    if not filas:
        print("No encontre resultados en:", rutas)
        return
    guardar_csv(filas)
    resumen_md(filas)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    graficar_datasets(filas, plt)
    graficar_maldicion(filas, plt)


if __name__ == "__main__":
    main()
