#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <set>
#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <usearch/index_dense.hpp>
using namespace std;
using namespace unum::usearch;

//cada vector empieza con su dimension y luego vienen sus coordenadas
vector<float> leer_fvecs(const string& ruta, int& dim, long long& n){
    ifstream archivo(ruta, ios::binary);
    if(!archivo){
        cerr << "No pude abrir: " << ruta << endl;
        exit(1);
    }
    vector<float> datos;
    n = 0;
    int d;
    while(archivo.read(reinterpret_cast<char*>(&d), sizeof(int))){
        dim = d;
        size_t ini = datos.size();
        datos.resize(ini + d);
        archivo.read(reinterpret_cast<char*>(datos.data() + ini), d * sizeof(float));
        n++;
    }
    return datos;
}

//para el ground truth leo las claves como enteros
vector<int> leer_ivecs(const string& ruta, int& ancho, long long& n){
    ifstream archivo(ruta, ios::binary);
    if(!archivo){
        cerr << "No pude abrir: " << ruta << endl;
        exit(1);
    }
    vector<int> datos;
    n = 0;
    int d;
    while(archivo.read(reinterpret_cast<char*>(&d), sizeof(int))){
        ancho = d;
        size_t ini = datos.size();
        datos.resize(ini + d);
        archivo.read(reinterpret_cast<char*>(datos.data() + ini), d * sizeof(int));
        n++;
    }
    return datos;
}

//separo los numeros por las comas
vector<int> leer_lista(const string& texto){
    vector<int> lista;
    size_t ini = 0;
    while(ini < texto.size()){
        size_t coma = texto.find(',', ini);
        if(coma == string::npos){
            coma = texto.size();
        }
        if(coma > ini){
            lista.push_back(atoi(texto.substr(ini, coma - ini).c_str()));
        }
        ini = coma + 1;
    }
    return lista;
}

//uso: prueba_usearch carpeta [cantidad_de_queries] [lista_de_k] [lista_de_expansiones]
//ejemplo: prueba_usearch sift1m 10000 50,100 6400,12800
//si no paso los parametros uso los valores por defecto
int main(int argc, char** argv){
    string carpeta = argc > 1 ? argv[1] : "sift1m";
    long long limite_consultas = argc > 2 ? atoll(argv[2]) : 2000;
    vector<int> valores_k = leer_lista(argc > 3 ? argv[3] : "10,50,100");
    vector<int> expansiones = leer_lista(argc > 4 ? argv[4] : "64,128,256,400,800,1600,3200");
    int dim = 0;
    long long n_puntos = 0, total_consultas = 0, n_gt = 0;
    int tam_gt = 0;
    vector<float> base = leer_fvecs(carpeta + "/base.fvecs", dim, n_puntos);
    int dim_consulta = 0;
    vector<float> consultas = leer_fvecs(carpeta + "/query.fvecs", dim_consulta, total_consultas);
    vector<int> gt = leer_ivecs(carpeta + "/groundtruth.ivecs", tam_gt, n_gt);
    cout << "carpeta " << carpeta << " base " << n_puntos << " x " << dim << " queries " << total_consultas << endl;
#if defined(USEARCH_USE_IVF)
    cout << "estructura: IVF2" << endl;
#else
    cout << "estructura: HNSW original" << endl;
#endif

    int n_consultas = (int)min<long long>(limite_consultas, total_consultas);
    cout << "queries usadas: " << n_consultas << endl;

    //creo el indice con distancia euclidiana al cuadrado y vectores float
    metric_punned_t metrica(dim, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_t indice = index_dense_t::make(metrica);
    indice.reserve(n_puntos);

    //mido cuanto demora en insertar toda la base
    auto ini_add = chrono::steady_clock::now();
    for(long long i = 0; i < n_puntos; i++){
        indice.add(i, base.data() + (size_t)i * dim);
    }
    auto fin_add = chrono::steady_clock::now();
    cout << "add de todos los vectores: " << chrono::duration<double>(fin_add - ini_add).count() << " s" << endl;

    //en el IVF la primera busqueda es la que entrena los kmeans
    auto ini_primera = chrono::steady_clock::now();
    indice.search(consultas.data(), 10);
    auto fin_primera = chrono::steady_clock::now();
    cout << "primera busqueda (en el IVF incluye construir): " << chrono::duration<double>(fin_primera - ini_primera).count() << " s" << endl;

    //uso el mismo indice para probar todos los k y expansiones
    for(int k : valores_k){
        if(k > tam_gt){
            cerr << "k " << k << " es mayor que el ground truth (" << tam_gt << "), se salta" << endl;
            continue;
        }
        for(int e : expansiones){
            indice.change_expansion_search(e);
            double recall_clave = 0;
            double recall_dist = 0;
            double distancias = 0;
            auto ini_busq = chrono::steady_clock::now();
            for(int q = 0; q < n_consultas; q++){
                auto res = indice.search(consultas.data() + (size_t)q * dim, k);
                vector<default_key_t> claves(k);
                vector<float> dist(k);
                res.dump_to(claves.data(), dist.data());
                //comparo las claves encontradas con las k del ground truth
                set<int> verdad(gt.begin() + (size_t)q * tam_gt, gt.begin() + (size_t)q * tam_gt + k);
                int aciertos = 0;
                for(size_t i = 0; i < res.size(); i++){
                    if(verdad.count((int)claves[i])){
                        aciertos++;
                    }
                }
                recall_clave += (double)aciertos / k;

                //calculo la distancia al k-esimo vecino real y le doy una tolerancia de 0.1% mas 1e-6
                const float* consulta = consultas.data() + (size_t)q * dim;
                int id_k = gt[(size_t)q * tam_gt + (k - 1)];
                const float* vec_k = base.data() + (size_t)id_k * dim;
                float umbral = 0;
                for(int j = 0; j < dim; j++){
                    float t = consulta[j] - vec_k[j];
                    umbral += t * t;
                }
                umbral = umbral * (1 + 1e-3f) + 1e-6f;
                int aciertos_dist = 0;
                for(size_t i = 0; i < res.size(); i++){
                    if(dist[i] <= umbral){
                        aciertos_dist++;
                    }
                }
                recall_dist += (double)aciertos_dist / k;
                distancias += res.computed_distances;
            }
            auto fin_busq = chrono::steady_clock::now();
            cout << "k " << k << " expansion " << e << " recall@" << k << " " << recall_clave / n_consultas
                 << " recall_tol@" << k << " " << recall_dist / n_consultas
                 << " distancias por query " << distancias / n_consultas
                 << " tiempo " << chrono::duration<double>(fin_busq - ini_busq).count() << " s" << endl;
        }
    }
    return 0;
}
