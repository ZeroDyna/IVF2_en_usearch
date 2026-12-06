import sys
import os
import h5py
import numpy as np

#uso: python convertir_datasets.py archivo.hdf5 carpeta_salida [--normalizar]
#convierto los datos al formato que uso en las pruebas de usearch

def escribir_fvecs(ruta, dataset, normalizar, bloque=100000):
    n, d = dataset.shape
    with open(ruta, "wb") as archivo:
        #leo por bloques para no cargar toda la base a la memoria
        for ini in range(0, n, bloque):
            datos = dataset[ini:ini + bloque].astype(np.float32)
            #para los datos angulares uso vectores de norma 1 si no son nulos
            if normalizar:
                norma = np.linalg.norm(datos, axis=1, keepdims=True)
                norma[norma == 0] = 1.0
                datos = (datos / norma).astype(np.float32)
            #primero guardo la dimension y luego los valores float como bytes
            salida = np.empty((datos.shape[0], d + 1), dtype=np.int32)
            salida[:, 0] = d
            salida[:, 1:] = datos.view(np.int32)
            salida.tofile(archivo)

#el ground truth tiene las claves de los vecinos como enteros
def escribir_ivecs(ruta, matriz):
    n, d = matriz.shape
    salida = np.empty((n, d + 1), dtype=np.int32)
    salida[:, 0] = d
    salida[:, 1:] = matriz.astype(np.int32)
    salida.tofile(ruta)

if len(sys.argv) < 3:
    print("uso: python convertir_datasets.py archivo.hdf5 carpeta_salida [--normalizar]")
    sys.exit(1)

archivo = sys.argv[1]
carpeta = sys.argv[2]
normalizar = "--normalizar" in sys.argv

os.makedirs(carpeta, exist_ok=True)
with h5py.File(archivo, "r") as f:
    distancia = f.attrs.get("distance", "desconocida")
    if isinstance(distancia, bytes):
        distancia = distancia.decode()
    print("distancia del dataset:", distancia, "| train", f["train"].shape, "| test", f["test"].shape, "| neighbors", f["neighbors"].shape)
    if distancia == "angular" and not normalizar:
        print("AVISO: el dataset es angular, conviene correr con --normalizar")
    if distancia not in ("angular", "euclidean", "desconocida"):
        print("AVISO: la distancia", distancia, "no esta soportada por el IVF (solo L2 y angular normalizado)")

    escribir_fvecs(carpeta + "/base.fvecs", f["train"], normalizar)
    escribir_fvecs(carpeta + "/query.fvecs", f["test"], normalizar)
    escribir_ivecs(carpeta + "/groundtruth.ivecs", f["neighbors"][:])
print("listo:", carpeta + "/base.fvecs, query.fvecs, groundtruth.ivecs")
