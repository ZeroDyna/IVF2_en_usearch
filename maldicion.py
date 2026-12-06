"""
Experimentos sobre la maldicion de la dimensionalidad.

Uso:
  python maldicion.py concentracion [carpeta_real ...]
      Mide como se "concentran" las distancias al subir la dimension
      (datos uniformes de 2 a 1024 dimensiones) y, si le pasas carpetas
      como sift1m o fashion, mide lo mismo en los datos reales y estima
      su dimension intrinseca. Guarda maldicion_concentracion.png.

  python maldicion.py generar
      Crea carpetas sint_d8, sint_d16, ... sint_d512 con datos uniformes
      (base.fvecs, query.fvecs, groundtruth.ivecs) para correr el IVF2 y el
      HNSW con prueba_usearch y ver como cae el recall al subir la dimension.
"""
import os
import sys

import numpy as np

DIMS_CONCENTRACION = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
DIMS_INDICE = [8, 16, 32, 64, 128, 256, 512]
N_BASE_INDICE = 100_000
N_QUERIES_INDICE = 1_000
K_GT = 100
SEMILLA = 42


def leer_fvecs(ruta, max_filas=None, rng=None):
    """Lee un .fvecs sin cargarlo entero (sirve para sift1m)."""
    crudo = np.memmap(ruta, dtype=np.int32, mode="r")
    dim = int(crudo[0])
    filas = crudo.reshape(-1, dim + 1)
    if max_filas is not None and filas.shape[0] > max_filas:
        idx = np.sort(rng.choice(filas.shape[0], max_filas, replace=False))
        filas = filas[idx]
    return np.ascontiguousarray(filas[:, 1:]).view(np.float32).astype(np.float32)


def escribir_vecs(ruta, matriz, tipo):
    matriz = np.ascontiguousarray(matriz.astype(tipo))
    dims = np.full((matriz.shape[0], 1), matriz.shape[1], dtype=np.int32)
    np.hstack([dims.view(tipo), matriz]).tofile(ruta)


def distancias(queries, base):
    """Distancias euclidianas (con raiz) de cada query a toda la base."""
    q2 = (queries.astype(np.float64) ** 2).sum(1)[:, None]
    b2 = (base.astype(np.float64) ** 2).sum(1)[None, :]
    d2 = q2 - 2.0 * queries.astype(np.float64) @ base.T.astype(np.float64) + b2
    return np.sqrt(np.maximum(d2, 0.0))


def medidas(queries, base, k_lid=20):
    """Contraste relativo, cercano/promedio y dimension intrinseca (MLE de Levina-Bickel)."""
    d = distancias(queries, base)
    d = np.where(d < 1e-9, np.inf, d)  # ignora el propio punto o duplicados exactos
    d_min = d.min(1)
    d_finita = np.where(np.isinf(d), np.nan, d)
    d_max = np.nanmax(d_finita, 1)
    d_media = np.nanmean(d_finita, 1)
    contraste = np.median((d_max - d_min) / d_min)
    cercano_vs_medio = np.median(d_min / d_media)
    vecinos = np.sort(d, 1)[:, :k_lid]
    lid = -1.0 / np.mean(np.log(vecinos[:, :-1] / vecinos[:, -1:]), 1)
    return contraste, cercano_vs_medio, np.median(lid)


def concentracion(carpetas_reales):
    rng = np.random.default_rng(SEMILLA)
    n_base, n_q = 10_000, 200
    print(f"{'datos':<14}{'dim':>6}{'contraste':>12}{'cercano/medio':>16}{'dim intrinseca':>17}")
    filas_sint = []
    for dim in DIMS_CONCENTRACION:
        base = rng.random((n_base, dim), dtype=np.float32)
        queries = rng.random((n_q, dim), dtype=np.float32)
        c, r, lid = medidas(queries, base)
        filas_sint.append((dim, c, r))
        print(f"{'uniforme':<14}{dim:>6}{c:>12.3f}{r:>16.3f}{lid:>17.1f}")

    filas_reales = []
    for carpeta in carpetas_reales:
        base = leer_fvecs(os.path.join(carpeta, "base.fvecs"), 50_000, rng)
        queries = leer_fvecs(os.path.join(carpeta, "query.fvecs"), n_q, rng)
        c, r, lid = medidas(queries, base)
        nombre = os.path.basename(os.path.normpath(carpeta))
        filas_reales.append((nombre, base.shape[1], c, r, lid))
        print(f"{nombre:<14}{base.shape[1]:>6}{c:>12.3f}{r:>16.3f}{lid:>17.1f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(no hay matplotlib, solo se imprime la tabla)")
        return

    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2))
    dims = [f[0] for f in filas_sint]
    ejes[0].plot(dims, [f[1] for f in filas_sint], "o-", color="#2a6fdb", label="uniforme")
    ejes[1].plot(dims, [f[2] for f in filas_sint], "o-", color="#2a6fdb", label="uniforme")
    for (nombre, dim, c, r, lid), color in zip(filas_reales, ["#d9534f", "#2e9e5b", "#8e44ad"]):
        ejes[0].scatter([dim], [c], color=color, zorder=3, label=f"{nombre} (intrinseca ~{lid:.0f})")
        ejes[1].scatter([dim], [r], color=color, zorder=3, label=f"{nombre} (intrinseca ~{lid:.0f})")
    ejes[0].set(xscale="log", yscale="log", xlabel="dimension",
                ylabel="(d_max - d_min) / d_min",
                title="Contraste relativo: tiende a 0")
    ejes[1].set(xscale="log", ylim=(0, 1.05), xlabel="dimension",
                ylabel="d_min / d_promedio",
                title="El vecino mas cercano deja de ser 'cercano'")
    for eje in ejes:
        eje.set_xticks(dims)
        eje.set_xticklabels(dims)
        eje.grid(alpha=0.3)
        eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("maldicion_concentracion.png", dpi=150)
    print("\nGuardado: maldicion_concentracion.png")


def generar():
    rng = np.random.default_rng(SEMILLA)
    for dim in DIMS_INDICE:
        carpeta = f"sint_d{dim}"
        os.makedirs(carpeta, exist_ok=True)
        base = rng.random((N_BASE_INDICE, dim), dtype=np.float32)
        queries = rng.random((N_QUERIES_INDICE, dim), dtype=np.float32)
        b2 = (base.astype(np.float64) ** 2).sum(1)
        gt = np.empty((N_QUERIES_INDICE, K_GT), dtype=np.int32)
        for i in range(0, N_QUERIES_INDICE, 100):
            q = queries[i:i + 100].astype(np.float64)
            d2 = (q ** 2).sum(1)[:, None] - 2.0 * q @ base.T.astype(np.float64) + b2[None, :]
            parte = np.argpartition(d2, K_GT, axis=1)[:, :K_GT]
            orden = np.take_along_axis(d2, parte, 1).argsort(1)
            gt[i:i + 100] = np.take_along_axis(parte, orden, 1)
        escribir_vecs(os.path.join(carpeta, "base.fvecs"), base, np.float32)
        escribir_vecs(os.path.join(carpeta, "query.fvecs"), queries, np.float32)
        escribir_vecs(os.path.join(carpeta, "groundtruth.ivecs"), gt, np.int32)
        print(f"listo {carpeta}: {N_BASE_INDICE} x {dim}, {N_QUERIES_INDICE} queries")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("concentracion", "generar"):
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "concentracion":
        concentracion(sys.argv[2:])
    else:
        generar()
