    #include <vector>
    #include <algorithm>
    #include<random>
    #include<limits>
    #include<iostream>
    #include<fstream>
    #include<string>
    #include<cstdlib>
    using namespace std;

    //lee un .fvecs la verdad nunca me salen estas cosas
    vector<vector<float>> leer_fvecs(const string& ruta){
        ifstream archivo(ruta, ios::binary);
        //si no abre mejor gritar ahora que caerse despues
        if(!archivo){
            cerr << "No pude abrir: " << ruta << endl;
            exit(1);
        }
        vector<vector<float>> datos;
        int dim;
        //cada vuelta lee la dimension y luego los floats del vector
        while(archivo.read(reinterpret_cast<char*>(&dim), sizeof(int))){
            vector<float> v(dim);
            archivo.read(reinterpret_cast<char*>(v.data()), dim * sizeof(float));
            datos.push_back(v);
        }
        return datos;
    }

    float eucli(const float* x, const float* y, int tam) {
        float r = 0;
        for (int i = 0; i < tam; i++) {
            float t = x[i] - y[i];
            r += t * t;
        }
        return r;
    }

    vector<int> get_id(const float* datum, long long n, int d, const float* q, int k) {
        if (k > n) k = (int)n;

        vector<pair<float, int>> dist(n);
        for (long long i = 0; i < n; i++)
            dist[i] = { eucli(datum + i * d, q, d), (int)i };

        nth_element(dist.begin(), dist.begin() + k, dist.end());
        sort(dist.begin(), dist.begin() + k);

        vector<int> ids(k);
        for (int i = 0; i < k; i++) ids[i] = dist[i].second;
        return ids;
    }
    //empezando cn lo del k-means++ primero buscamos el centroide mas cerccano
    int cen_cercano (const float* x, const float* centroids, int k , int d , float* dista = NULL){
        int best = 0;
        float best_distancia = eucli(x, centroids, d);
        for(int i = 1; i < k; i++){
            float dist = eucli(x, centroids + i* d, d);
            if(dist < best_distancia){
                best_distancia = dist;
                best = i; 
            }
        }
        if(dista){
            *dista = best_distancia;
        }
        return best;
    }
    //ya en teoria esto es lo feo
    vector<float> kmeans_masx2 (const float* datos , long long n_puntos, int dim, int n_clusters, mt19937& generador ){
        vector<float> centroids ((size_t) n_clusters * dim);
        //distancia de cada punto a su centroide elegido mas cercano, arranca en "infinito"
        vector<float> min_distance(n_puntos, numeric_limits<float>::max());
        uniform_int_distribution<long long> sorteo_uniforme(0, n_puntos - 1);
        long long primer_punto = sorteo_uniforme(generador);
        copy(datos + primer_punto * dim, datos + (primer_punto + 1) * dim, centroids.begin());
        //cada vuelta saca un centroide nuevo
        for(int actual_centroid = 1; actual_centroid < n_clusters; actual_centroid++){
            double sum = 0;
            //actualizamos distancias contra el ultimo centroide elegido y sumamos todas
            for(long long punto = 0; punto < n_puntos; punto++){
                float distancia = eucli(datos + punto * dim, centroids.data() + (size_t)(actual_centroid - 1) * dim, dim);
                if(distancia < min_distance[punto]){
                    min_distance[punto] = distancia;
                }
                sum += min_distance[punto];
            }
            //ruleta: los puntos lejanos ocupan mas espacio, asi que salen mas seguido
            uniform_real_distribution<double> sorteo_ponderado(0.0, sum);
            double objetivo = sorteo_ponderado(generador);
            double acumulado = 0;
            long long punto_elegido = n_puntos - 1;
            //vamos sumando hasta pasar el objetivo, ese punto es el ganador
            for(long long punto = 0; punto < n_puntos; punto++){
                acumulado += min_distance[punto];
                if(acumulado >= objetivo){
                    punto_elegido = punto;
                    break;
                }
            }
            //el ganador pasa a ser el nuevo centroide
            copy(datos + punto_elegido * dim, datos + (punto_elegido + 1) * dim, centroids.begin() + (size_t)actual_centroid * dim);
        }
        return centroids;
    }

    //cada punto a su centroide centroides al promedio y repetir hasta que se queden quietos
    vector<float> kmeans (const float* datos, long long n_puntos, int dim, int n_clusters, int max_iter, float tol, unsigned semilla, vector<int>& asignacion, bool mostrar = false){
        mt19937 generador(semilla);
        //arrancamos con los centroides del kmeans++
        vector<float> centroids = kmeans_masx2(datos, n_puntos, dim, n_clusters, generador);
        asignacion.assign(n_puntos, 0);
        vector<float> dist_centroide(n_puntos);
        vector<float> centroide_nuevo(dim);

        for(int iter = 0; iter < max_iter; iter++){
            double inercia = 0;
            //para el promedio de cada cluster guardamos sumas y cuantos puntos tiene
            vector<double> suma_cluster((size_t)n_clusters * dim, 0.0);
            vector<long long> conteo(n_clusters, 0);

            //cada punto se va con el centroide que tenga mas cerca
            for(long long punto = 0; punto < n_puntos; punto++){
                int cluster = cen_cercano(datos + punto * dim, centroids.data(), n_clusters, dim, &dist_centroide[punto]);
                asignacion[punto] = cluster;
                inercia += dist_centroide[punto];
                conteo[cluster]++;
                for(int j = 0; j < dim; j++){
                    suma_cluster[(size_t)cluster * dim + j] += datos[punto * dim + j];
                }
            }

            //si un cluster quedo vacio le damos el punto mas lejano de todos para que no se quede solito
            for(int cluster = 0; cluster < n_clusters; cluster++){
                if(conteo[cluster] > 0){
                    continue;
                }
                long long mas_lejano = max_element(dist_centroide.begin(), dist_centroide.end()) - dist_centroide.begin();
                int cluster_viejo = asignacion[mas_lejano];
                conteo[cluster_viejo]--;
                //lo sacamos del cluster viejo y lo ponemos en el vacio
                for(int j = 0; j < dim; j++){
                    suma_cluster[(size_t)cluster_viejo * dim + j] -= datos[mas_lejano * dim + j];
                    suma_cluster[(size_t)cluster * dim + j] = datos[mas_lejano * dim + j];
                }
                conteo[cluster] = 1;
                asignacion[mas_lejano] = cluster;
                dist_centroide[mas_lejano] = 0;
            }

            //cada centroide pasa a ser el promedio de sus puntos
            float movimiento_max = 0;
            for(int cluster = 0; cluster < n_clusters; cluster++){
                for(int j = 0; j < dim; j++){
                    centroide_nuevo[j] = (float)(suma_cluster[(size_t)cluster * dim + j] / conteo[cluster]);
                }
                //medimos cuanto se movio para saber cuando parar
                float movimiento = eucli(centroide_nuevo.data(), centroids.data() + (size_t)cluster * dim, dim);
                if(movimiento > movimiento_max){
                    movimiento_max = movimiento;
                }
                copy(centroide_nuevo.begin(), centroide_nuevo.end(), centroids.begin() + (size_t)cluster * dim);
            }

            if(mostrar){
                cout << "iter " << iter << " inercia " << inercia << " movimiento " << movimiento_max << endl;
            }
            //si ya casi no se mueven, convergio
            if(movimiento_max < tol){
                break;
            }
        }

        //asignacion final con los centroides definitivos para que todo cuadre
        for(long long punto = 0; punto < n_puntos; punto++){
            asignacion[punto] = cen_cercano(datos + punto * dim, centroids.data(), n_clusters, dim);
        }
        return centroids;
    }   

    //saca una muestra al azar para entrenar sin tocar la base original similar al kmeans 
    vector<float> muestra_aleatoria (const float* datos, long long n_puntos, int dim, long long tam_muestra, mt19937& generador){
        //barajamos los indices y nos quedamos con los primeros
        vector<int> indices(n_puntos);
        for(long long i = 0; i < n_puntos; i++){
            indices[i] = (int)i;
        }
        shuffle(indices.begin(), indices.end(), generador);

        vector<float> muestra((size_t)tam_muestra * dim);
        for(long long i = 0; i < tam_muestra; i++){
            copy(datos + (size_t)indices[i] * dim, datos + (size_t)(indices[i] + 1) * dim, muestra.begin() + i * dim);
        }
        return muestra;
    }
    //lee un .ivecs igual que el fvecs pero con ints, sirve para el ground truth
vector<vector<int>> leer_ivecs(const string& ruta){
    ifstream archivo(ruta, ios::binary);
    //si no abre mejor gritar ahora que caerse despues
    if(!archivo){
        cerr << "No pude abrir: " << ruta << endl;
        exit(1);
    }
    vector<vector<int>> datos;
    int dim;
    //cada vuelta lee la dimension y luego los ints del vector
    while(archivo.read(reinterpret_cast<char*>(&dim), sizeof(int))){
        vector<int> v(dim);
        archivo.read(reinterpret_cast<char*>(v.data()), dim * sizeof(int));
        datos.push_back(v);
    }
    return datos;
}

//devuelve los ids de los 'cuantos' centroides mas cercanos a x, del mas cerca al mas lejos
vector<int> centroides_cercanos (const float* x, const float* centroids, int k, int d, int cuantos){
    //no se pueden pedir mas centroides de los que hay
    if(cuantos > k){
        cuantos = k;
    }
    vector<pair<float, int>> dist(k);
    for(int i = 0; i < k; i++){
        dist[i] = { eucli(x, centroids + (size_t)i * d, d), i };
    }
    //solo ordenamos los primeros, el resto no nos importa
    partial_sort(dist.begin(), dist.begin() + cuantos, dist.end());
    vector<int> ids(cuantos);
    for(int i = 0; i < cuantos; i++){
        ids[i] = dist[i].second;
    }
    return ids;
}

//recall de una query: cuantos de los k vecinos verdaderos aparecieron en lo que devolvio el indice
float recall_query (const vector<int>& obtenido, const vector<int>& verdadero, int k){
    int aciertos = 0;
    for(int i = 0; i < (int)obtenido.size() && i < k; i++){
        //buscamos cada resultado entre los k verdaderos
        if(find(verdadero.begin(), verdadero.begin() + k, obtenido[i]) != verdadero.begin() + k){
            aciertos++;
        }
    }
    return (float)aciertos / k;
}
    //ahora si lo dificil / bueno o el paso 2
    //porsiaca lo voy a hacer en clase
    class IVF2 {
        public:  
        int dim; 
        int n_clusters; 
        vector<float> centroids;//los que tienen mayor peso
        vector<vector<float>> centroids_1;
        vector<vector<vector<int>>> listas;
        void construirlo (float* base, long long n_puntos, int dim, int n_clusters, int n_clusters1, long long tam_muestra, mt19937& generador){
            //los parametros se llaman igual que los miembros, con this-> se guardan en el objeto
            this->dim = dim;
            this->n_clusters = n_clusters;
            auto muestra = muestra_aleatoria(base,n_puntos,dim, tam_muestra, generador);//se enrena los pesados
            vector<int> as_muestra;
            centroids = kmeans(muestra.data(), tam_muestra, dim , n_clusters,30, 1e-4f, 42, as_muestra);
            vector<vector<int>> find_id(n_clusters); //ya le meto cada punto en su celda pesada bueno gruesa dicen
            for(long long punto = 0; punto < n_puntos; punto++){
                int celda = cen_cercano(base + punto*dim, centroids.data(), n_clusters, dim);
                find_id[celda].push_back((int)punto);
            }
            centroids_1.resize(n_clusters);
            listas.resize(n_clusters);
            //partir la celda
            for(int zelda = 0; zelda < n_clusters; zelda++){
                long long cantidad = find_id[zelda].size();
                if(cantidad == 0){
                    continue;
                }
                //copiar lo puntos de celda
                vector<float> puntos_zelda((size_t)cantidad * dim);
                for(long long i = 0; i < cantidad; i++){
                    float* origen = base + (size_t)find_id[zelda][i] * dim;
                    copy(origen, origen + dim, puntos_zelda.begin() + i * dim);
                }
                //si clusters > punoto inmola
                int k_fino = (int)min((long long)n_clusters1, cantidad);
                vector<int> fine_assignation;
                centroids_1[zelda] = kmeans(puntos_zelda.data(), cantidad, dim, k_fino, 30, 1e-4f, 42, fine_assignation);
                
                listas[zelda].resize(k_fino);
                for(long long i = 0; i < cantidad; i++){
                    listas[zelda][fine_assignation[i]].push_back(find_id[zelda][i]);
                }
            }

        }   
                //busca en las nprobe1 celdas gruesas mas cercanas, dentro de ellas en las nprobe2 finas mas cercanas, y escanea exacto
        vector<int> buscar (const float* base, const float* query, int k, int nprobe1, int nprobe2, long long* escaneados = NULL){
            //primero las celdas gruesas mas cercanas a la query
            vector<int> celdas = centroides_cercanos(query, centroids.data(), n_clusters, dim, nprobe1);
            vector<pair<float, int>> candidatos;

            for(int c = 0; c < (int)celdas.size(); c++){
                int zelda = celdas[c];
                //cada celda gruesa puede tener distinta cantidad de finas, se saca del tamanio de sus centroides
                int n_finas = (int)(centroids_1[zelda].size() / dim);
                //una celda sin puntos no tiene nada que revisar
                if(n_finas == 0){
                    continue;
                }
                //dentro de la celda gruesa, las sub-celdas mas cercanas
                vector<int> finas = centroides_cercanos(query, centroids_1[zelda].data(), n_finas, dim, nprobe2);
                for(int f = 0; f < (int)finas.size(); f++){
                    const vector<int>& lista = listas[zelda][finas[f]];
                    //distancia exacta contra cada punto de la lista
                    for(int i = 0; i < (int)lista.size(); i++){
                        int id = lista[i];
                        candidatos.push_back({ eucli(base + (size_t)id * dim, query, dim), id });
                    }
                }
            }

            //si nos piden saber cuantos puntos se revisaron
            if(escaneados){
                *escaneados = candidatos.size();
            }
            //si hay menos candidatos que k devolvemos los que haya
            if(k > (int)candidatos.size()){
                k = (int)candidatos.size();
            }
            partial_sort(candidatos.begin(), candidatos.begin() + k, candidatos.end());
            vector<int> ids(k);
            for(int i = 0; i < k; i++){
                ids[i] = candidatos[i].second;
            }
            return ids;
        }
                //igual que buscar pero las sub-celdas se eligen entre todas las de las celdas gruesas visitadas, no nprobe2 por cada una
        vector<int> buscar_global (const float* base, const float* query, int k, int nprobe1, int n_finas_total, long long* escaneados = NULL){
            vector<int> celdas = centroides_cercanos(query, centroids.data(), n_clusters, dim, nprobe1);
            //todas las sub-celdas de las celdas gruesas visitadas, con su distancia a la query
            vector<pair<float, pair<int,int>>> sub_celdas;
            for(int c = 0; c < (int)celdas.size(); c++){
                int zelda = celdas[c];
                int n_finas = (int)(centroids_1[zelda].size() / dim);
                for(int f = 0; f < n_finas; f++){
                    float distancia = eucli(query, centroids_1[zelda].data() + (size_t)f * dim, dim);
                    sub_celdas.push_back({ distancia, { zelda, f } });
                }
            }
            //nos quedamos con las n_finas_total mas cercanas entre todas
            if(n_finas_total > (int)sub_celdas.size()){
                n_finas_total = (int)sub_celdas.size();
            }
            partial_sort(sub_celdas.begin(), sub_celdas.begin() + n_finas_total, sub_celdas.end());

            vector<pair<float, int>> candidatos;
            for(int s = 0; s < n_finas_total; s++){
                const vector<int>& lista = listas[sub_celdas[s].second.first][sub_celdas[s].second.second];
                //distancia exacta contra cada punto de la lista
                for(int i = 0; i < (int)lista.size(); i++){
                    int id = lista[i];
                    candidatos.push_back({ eucli(base + (size_t)id * dim, query, dim), id });
                }
            }

            if(escaneados){
                *escaneados = candidatos.size();
            }
            if(k > (int)candidatos.size()){
                k = (int)candidatos.size();
            }
            partial_sort(candidatos.begin(), candidatos.begin() + k, candidatos.end());
            vector<int> ids(k);
            for(int i = 0; i < k; i++){
                ids[i] = candidatos[i].second;
            }
            return ids;
        }
    };
int main(){
    //leemos la base y la aplanamos a un solo arreglo de floats
    auto base_vv = leer_fvecs("sift/sift_base.fvecs");
    long long n_puntos = base_vv.size();
    int dim = base_vv[0].size();

    vector<float> base(n_puntos * dim);
    for(long long i = 0; i < n_puntos; i++){
        copy(base_vv[i].begin(), base_vv[i].end(), base.begin() + i * dim);
    }
    base_vv.clear();

    //lo mismo con las queries
    auto query_vv = leer_fvecs("sift/sift_query.fvecs");
    long long n_queries_total = query_vv.size();
    vector<float> queries(n_queries_total * dim);
    for(long long i = 0; i < n_queries_total; i++){
        copy(query_vv[i].begin(), query_vv[i].end(), queries.begin() + i * dim);
    }
    query_vv.clear();

    auto gt = leer_ivecs("sift/sift_groundtruth.ivecs");

    //para probar rapido 100 y 16, cuando todo cuadre subimos a 1000 y 32
    int n_clusters = 1000;
    int n_clusters1 = 32;
    mt19937 generador(42);
    IVF2 indice;
    indice.construirlo(base.data(), n_puntos, dim, n_clusters, n_clusters1, 100000, generador);
    cout << "indice listo" << endl;

    int k = 10;
    int n_queries = 1000;

    //prueba de cordura: visitando todo el indice el recall tiene que dar 1
    float recall_total = 0;
    for(int q = 0; q < 20; q++){
        vector<int> res = indice.buscar(base.data(), queries.data() + (size_t)q * dim, k, n_clusters, n_clusters1);
        recall_total += recall_query(res, gt[q], k);
    }
    cout << "recall visitando todo (tiene que dar 1): " << recall_total / 20 << endl;

    //barrido de parametros: recall y cuantos puntos se escanearon en promedio
    int probes1[] = {1, 5, 10, 25, 50, 100, 200};
    int probes2[] = {4, 8, 16, 32};
    for(int a = 0; a < 6; a++){
        for(int b = 0; b < 4; b++){
            float suma_recall = 0;
            double suma_escaneados = 0;
            for(int q = 0; q < n_queries; q++){
                long long escaneados = 0;
                vector<int> res = indice.buscar(base.data(), queries.data() + (size_t)q * dim, k, probes1[a], probes2[b], &escaneados);
                suma_recall += recall_query(res, gt[q], k);
                suma_escaneados += escaneados;
            }
            cout << "nprobe1 " << probes1[a] << " nprobe2 " << probes2[b]
                 << " recall@10 " << suma_recall / n_queries
                 << " escaneados " << suma_escaneados / n_queries << endl;
        }
    }
        //barrido de la version global: sub-celdas totales en vez de nprobe2 por celda
    int probes1_g[] = {50, 100, 200};
    int finas_g[] = {200, 400, 800, 1600};
    for(int a = 0; a < 3; a++){
        for(int b = 0; b < 4; b++){
            float suma_recall = 0;
            double suma_escaneados = 0;
            for(int q = 0; q < n_queries; q++){
                long long escaneados = 0;
                vector<int> res = indice.buscar_global(base.data(), queries.data() + (size_t)q * dim, k, probes1_g[a], finas_g[b], &escaneados);
                suma_recall += recall_query(res, gt[q], k);
                suma_escaneados += escaneados;
            }
            cout << "global nprobe1 " << probes1_g[a] << " finas " << finas_g[b]
                 << " recall@10 " << suma_recall / n_queries
                 << " escaneados " << suma_escaneados / n_queries << endl;
        }
    }
        //el techo: brute force exacto contra el ground truth, si da 0.9991 el techo viene del ground truth y no de tu indice
    float recall_bf = 0;
    for(int q = 0; q < n_queries; q++){
        vector<int> res = get_id(base.data(), n_puntos, dim, queries.data() + (size_t)q * dim, k);
        recall_bf += recall_query(res, gt[q], k);
    }
    cout << "recall brute force: " << recall_bf / n_queries << endl;
    return 0;
}