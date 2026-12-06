"""
Dibuja la query y los vecinos que encontro cada estructura (para Fashion-MNIST o MNIST).

Uso:
  python mostrar_fashion.py demo_IVF2.txt demo_HNSW.txt
  python mostrar_fashion.py demo_IVF2.txt demo_HNSW.txt --salida demo_bajo.png

Genera demo_busqueda.png (o el nombre dado en --salida): la query, el ground truth y lo que devolvio cada estructura.
Marco verde = esta en el ground truth, rojo = no esta.
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def leer_demo(ruta):
    lineas = open(ruta, encoding="utf-8").read().split("\n")
    estructura, carpeta, q, k, e, dist = lineas[0].split()
    claves = [int(x) for x in lineas[1].split()]
    verdad = [int(x) for x in lineas[2].split()]
    return {"estructura": estructura, "carpeta": carpeta, "query": int(q), "k": int(k),
            "expansion": int(e), "distancias": int(float(dist)), "claves": claves, "verdad": verdad}


def fila_fvecs(ruta, i):
    crudo = np.memmap(ruta, dtype=np.int32, mode="r")
    dim = int(crudo[0])
    return np.asarray(crudo.reshape(-1, dim + 1)[i, 1:]).view(np.float32)


def imagen(vector):
    lado = int(round(np.sqrt(vector.size)))
    if lado * lado != vector.size:
        raise SystemExit("Los vectores no son imagenes cuadradas (esta demo es para Fashion-MNIST o MNIST)")
    return vector.reshape(lado, lado)


def main():
    args = sys.argv[1:]
    salida = "demo_busqueda.png"
    if "--salida" in args:
        i = args.index("--salida")
        salida = args[i + 1]
        del args[i:i + 2]
    demos = [leer_demo(r) for r in args]
    if not demos:
        print(__doc__)
        return
    d0 = demos[0]
    carpeta, k = d0["carpeta"], d0["k"]
    base = os.path.join(carpeta, "base.fvecs")
    q_vec = fila_fvecs(os.path.join(carpeta, "query.fvecs"), d0["query"])
    verdad = set(d0["verdad"])

    filas = [("Ground truth (exacto)", d0["verdad"], None)]
    for d in demos:
        aciertos = sum(c in verdad for c in d["claves"])
        filas.append((f"{d['estructura']}  exp={d['expansion']}\n"
                      f"{d['distancias']} distancias, {aciertos}/{k} correctos", d["claves"], verdad))

    fig, ejes = plt.subplots(len(filas), k + 1, figsize=(1.25 * (k + 1), 1.6 * len(filas)))
    ejes = np.atleast_2d(ejes)
    for f, (titulo, claves, contra) in enumerate(filas):
        eje = ejes[f, 0]
        if f == 0:
            eje.imshow(imagen(q_vec), cmap="gray_r")
            eje.set_title(f"Query #{d0['query']}", fontsize=9, fontweight="bold")
        eje.set_ylabel(titulo, fontsize=8, rotation=0, ha="right", va="center", labelpad=10)
        eje.set_xticks([])
        eje.set_yticks([])
        for s in eje.spines.values():
            s.set_visible(f == 0)
        for j in range(k):
            eje = ejes[f, j + 1]
            eje.set_xticks([])
            eje.set_yticks([])
            if j >= len(claves):
                eje.axis("off")
                continue
            eje.imshow(imagen(fila_fvecs(base, claves[j])), cmap="gray_r")
            eje.set_title(f"#{claves[j]}", fontsize=7)
            if contra is not None:
                color = "#2e9e5b" if claves[j] in contra else "#d9534f"
                for s in eje.spines.values():
                    s.set_edgecolor(color)
                    s.set_linewidth(3)
    fig.tight_layout()
    fig.savefig(salida, dpi=150, bbox_inches="tight")
    print(f"Guardado: {salida}")


if __name__ == "__main__":
    main()
