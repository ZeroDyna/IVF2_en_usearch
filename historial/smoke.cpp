#include <iostream>
#include <vector>
#include <random>
#include <usearch/index_dense.hpp>
using namespace std;
using namespace unum::usearch;

int main(){
    int dim = 16;
    int n = 1000;
    //indice denso con metrica l2 al cuadrado, es el que envuelve al hnsw
    metric_punned_t metrica(dim, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_t indice = index_dense_t::make(metrica);
    indice.reserve(n);

    mt19937 gen(42);
    uniform_real_distribution<float> uni(0.0f, 1.0f);
    vector<float> datos((size_t)n * dim);
    for(auto& x : datos){
        x = uni(gen);
    }
    for(int i = 0; i < n; i++){
        indice.add(i, datos.data() + (size_t)i * dim);
    }
    //buscamos el vector 7, tiene que salir el mismo primero
    auto res = indice.search(datos.data() + 7 * dim, 3);
    cout << "size " << indice.size() << " count " << res.size() << " primero " << res[0].member.key
         << " distancias " << res.computed_distances << endl;
    return 0;
}