#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <string>
#include <set>
#include <chrono>
#include <cstdlib>
#include <usearch/index_dense.hpp>
using namespace std;
using namespace unum::usearch;

//uso: demo_busqueda carpeta [numero_de_query] [k] [expansion]
//ejemplo: demo_busqueda fashion 0 10 400
//hago una sola consulta y guardo las claves para poder dibujarlas

//leo la dimension y despues las coordenadas de cada vector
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

int main(int argc, char** argv){
    string carpeta = argc > 1 ? argv[1] : "fashion";
    int id_consulta = argc > 2 ? atoi(argv[2]) : 0;
    int k = argc > 3 ? atoi(argv[3]) : 10;
    int expansion = argc > 4 ? atoi(argv[4]) : 400;

#if defined(USEARCH_USE_IVF)
    string estructura = "IVF2";
#else
    string estructura = "HNSW";
#endif

    int dim = 0, dim_consulta = 0, tam_gt = 0;
    long long n_puntos = 0, n_consultas = 0, n_gt = 0;
    vector<float> base = leer_fvecs(carpeta + "/base.fvecs", dim, n_puntos);
    vector<float> consultas = leer_fvecs(carpeta + "/query.fvecs", dim_consulta, n_consultas);
    vector<int> gt = leer_ivecs(carpeta + "/groundtruth.ivecs", tam_gt, n_gt);
    if(id_consulta < 0 || id_consulta >= n_consultas || k > tam_gt){
        cerr << "query fuera de rango o k mayor que el ground truth" << endl;
        return 1;
    }

    cout << "Estructura: " << estructura << "   datos: " << carpeta << " (" << n_puntos << " vectores de " << dim << " dimensiones)" << endl;

    //creo el indice e inserto los vectores de la base
    metric_punned_t metrica(dim, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_t indice = index_dense_t::make(metrica);
    indice.reserve(n_puntos);
    auto ini_add = chrono::steady_clock::now();
    for(long long i = 0; i < n_puntos; i++){
        indice.add(i, base.data() + (size_t)i * dim);
    }
    //hago la primera busqueda antes de medir la consulta porque el IVF entrena aqui
    indice.search(consultas.data(), 1);
    auto fin_add = chrono::steady_clock::now();
    cout << "Indice construido en " << fixed << setprecision(1) << chrono::duration<double>(fin_add - ini_add).count() << " s" << endl;

    //ahora hago la consulta que quiero mostrar
    indice.change_expansion_search(expansion);
    const float* q = consultas.data() + (size_t)id_consulta * dim;
    auto ini_busq = chrono::steady_clock::now();
    auto res = indice.search(q, k);
    auto fin_busq = chrono::steady_clock::now();

    vector<default_key_t> claves(k);
    vector<float> dist(k);
    size_t encontrados = res.dump_to(claves.data(), dist.data());

    //calculo la distancia al k-esimo vecino del ground truth para usarla como limite
    const int* verdad = gt.data() + (size_t)id_consulta * tam_gt;
    set<int> verdad_claves(verdad, verdad + k);
    const float* vec_k = base.data() + (size_t)verdad[k - 1] * dim;
    float umbral = 0;
    for(int j = 0; j < dim; j++){
        float t = q[j] - vec_k[j];
        umbral += t * t;
    }
    float limite_dist = umbral * (1 + 1e-3f) + 1e-6f;

    cout << endl << "Query #" << id_consulta << ", k = " << k << ", expansion = " << expansion << endl;
    cout << "Tiempo de la busqueda: " << setprecision(3) << chrono::duration<double, milli>(fin_busq - ini_busq).count() << " ms" << endl;
    cout << "Distancias calculadas: " << res.computed_distances
         << " (" << setprecision(2) << 100.0 * res.computed_distances / n_puntos << " % respecto al tamano de la base)" << endl << endl;

    //comparo los resultados por clave y por distancia
    cout << "  #   clave     distancia    en ground truth?" << endl;
    int aciertos = 0, aciertos_dist = 0;
    for(size_t i = 0; i < encontrados; i++){
        bool por_clave = verdad_claves.count((int)claves[i]) > 0;
        bool por_dist = dist[i] <= limite_dist;
        aciertos += por_clave;
        aciertos_dist += por_dist;
        cout << setw(3) << i + 1 << "  " << setw(7) << claves[i] << "  " << setw(12) << setprecision(1) << dist[i]
             << "    " << (por_clave ? "si" : (por_dist ? "no, pero dentro de la tolerancia" : "NO")) << endl;
    }
    cout << endl << "Recall por clave:     " << aciertos << "/" << k << endl;
    cout << "Recall por distancia: " << aciertos_dist << "/" << k << endl;

    //guardo las claves encontradas y las reales para graficarlas
    ofstream salida("demo_" + estructura + ".txt");
    salida << estructura << " " << carpeta << " " << id_consulta << " " << k << " " << expansion << " "
           << res.computed_distances << endl;
    for(size_t i = 0; i < encontrados; i++){
        salida << claves[i] << (i + 1 < encontrados ? " " : "\n");
    }
    for(int i = 0; i < k; i++){
        salida << verdad[i] << (i + 1 < k ? " " : "\n");
    }
    cout << "Guardado demo_" << estructura << ".txt" << endl;
    return 0;
}
