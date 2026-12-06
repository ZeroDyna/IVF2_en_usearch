#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <shared_mutex>

#include <utility>
#include <vector>


#include <usearch/index.hpp>
namespace unum{
namespace usearch {
namespace ivf_detail {

//lo de la primera clase sino lo hago en el examen me mato un vecctor de floatas con otro vvector de floaatsy se saca la distancia , pero sin la raiz no es necesario
//quiero ver qque tan buena es la disctanccia sioidal si no nmal recuerdo es lq eue el rofe menciono al menos para las docummentales
inline float eucli(const float* x, const float* y, int tam){
    float r = 0;
    for (int i = 0; i < tam; i++){
        float t = x[i] - y[i];
        r += t * t;
    }
    return r;
}
//busca el centroidde mas cercano a x comparandolo , si es enecesario guarda la distancai para saber la dist

inline int cen_cercano(const float* x, const float* centroides, int k, int d, float* dist_min = nullptr){
    int pos = 0;
    float menor = eucli(x, centroides, d);
    for (int i = 1; i < k; i++){
        float dist = eucli(x, centroides + (size_t)i * d, d);
        if (dist < menor){
            menor = dist;
            pos = i;
        }
    }
    if (dist_min){
        *dist_min = menor;
    }
    return pos;
}

//k++ means buscar ls entroides mas lejanos osea para que los centroides y el cluster este mejor en teoria este es el proceso 
//previo al k means es la magia
inline std::vector<float> kmeans_masx2(const float* datos, long long n_puntos, int dim, int n_clusters, std::mt19937& generador){
    std::vector<float> centroides((size_t)n_clusters * dim);
    std::vector<float> dist_min(n_puntos, std::numeric_limits<float>::max());
    std::uniform_int_distribution<long long> sorteo(0, n_puntos - 1);
    long long primero = sorteo(generador);
    std::copy(datos + primero * dim, datos + (primero + 1) * dim, centroides.begin());
    //elijo un centroide nuevo cada bez
    for (int c = 1; c < n_clusters; c++){
        double sum = 0;
        //actualizar los centroides
        for (long long punto = 0; punto < n_puntos; punto++){
            float distancia = eucli(datos + punto * dim, centroides.data() + (size_t)(c - 1) * dim, dim);
            if (distancia < dist_min[punto]){
                dist_min[punto] = distancia;
            }
            sum += dist_min[punto];
        }
        // La suma de distancias funciona como una ruleta ponderada.
        std::uniform_real_distribution<double> ruleta(0.0, sum);
        double num = ruleta(generador);
        double acum = 0;
        long long elegido = n_puntos - 1;
        for (long long punto = 0; punto < n_puntos; punto++){
            acum += dist_min[punto];
            if (acum >= num) {
                //el chosen one
                elegido = punto;
                break;
            }
        }
        std::copy(datos + elegido * dim, datos + (elegido + 1) * dim, centroides.begin() + (size_t)c * dim);
    }
    return centroides;
}

//cada punto a su centroide centroides al promedio y repetir hasta que no cambien
//si me da el tiempo ponerle que empieze con los primeros k me imagino que tardra mas
inline std::vector<float> kmeans(const float* datos, long long n_puntos, int dim, int n_clusters, int max_iter, float tol, unsigned seed, std::vector<int>& asignacion){
    std::mt19937 generador(seed);
    std::vector<float> centroides = kmeans_masx2(datos, n_puntos, dim, n_clusters, generador);
    asignacion.assign(n_puntos, 0);
    std::vector<float> dist_min(n_puntos);
    std::vector<float> nuevo(dim);
    for (int iter = 0; iter < max_iter; iter++){
        std::vector<double> sum((size_t)n_clusters * dim, 0.0);
        std::vector<long long> canti(n_clusters, 0);
        for (long long punto = 0; punto < n_puntos; punto++){

            int cluster = cen_cercano(datos + punto * dim, centroides.data(), n_clusters, dim, &dist_min[punto]);
            asignacion[punto] = cluster;
            canti[cluster]++;

            for (int j = 0; j < dim; j++){
                sum[(size_t)cluster * dim + j] += datos[punto * dim + j];
            }
        }

        // Si hay un cluster vacio, traslado el punto mas alejado de su centroide.
        for (int cluster = 0; cluster < n_clusters; cluster++){
            if (canti[cluster] > 0){
                continue;
            }
            long long lejano = std::max_element(dist_min.begin(), dist_min.end()) - dist_min.begin();
            int anterior = asignacion[lejano];
            canti[anterior]--;
            for (int j = 0; j < dim; j++){
                sum[(size_t)anterior * dim + j] -= datos[lejano * dim + j];
                sum[(size_t)cluster * dim + j] = datos[lejano * dim + j];
            }
            canti[cluster] = 1;
            asignacion[lejano] = cluster;
            dist_min[lejano] = 0;
        }

        // Divido las sumas entre la cantidad de puntos y actualizo los centroides.
        float mov_max = 0;
        for (int cluster = 0; cluster < n_clusters; cluster++){
            for (int j = 0; j < dim; j++){
                nuevo[j] = (float)(sum[(size_t)cluster * dim + j] / canti[cluster]);
            }
            float mov = eucli(nuevo.data(), centroides.data() + (size_t)cluster * dim, dim);
            if (mov > mov_max){
                mov_max = mov;
            }
            std::copy(nuevo.begin(), nuevo.end(), centroides.begin() + (size_t)cluster * dim);
        }

        if (mov_max < tol){
            break;
        }
    }

    for (long long punto = 0; punto < n_puntos; punto++){
        asignacion[punto] = cen_cercano(datos + punto * dim, centroides.data(), n_clusters, dim);
    }
    return centroides;
}

//para entrenar los gruesos saca una muestra al azar para entrenar sin tocar la base original

inline std::vector<float> muestra_aleatoria(const float* const* punteros, long long n_puntos, int dim, long long tam_muestra, std::mt19937& generador){
    std::vector<int> indices(n_puntos);
    for (long long i = 0; i < n_puntos; i++){
        indices[i] = (int)i;
    }
    std::shuffle(indices.begin(), indices.end(), generador); //algo que no sea un ordena
    std::vector<float> muestra((size_t)tam_muestra * dim);
    for (long long i = 0; i < tam_muestra; i++){
        std::copy(punteros[indices[i]], punteros[indices[i]] + dim, muestra.begin() + i * dim);
    }
    return muestra;
}
}

//los paametros propios del IVF estos no son los que se adaptan
struct parametros_ivf_t {
    int n_clusters = 0; //los gruesos jajaja
    int n_clusters1 = 16;//finos dio buenos resultados pero siento que subirlos ybajarlso es una ruleta en teoria mientras mas mejor el clusteing
    long long tam_muestra = 100000; //el numero de puntos para entrenar
    long long min_construir = 2048;//el minimo de vecs
    int max_iter = 30;
    float tol = 1e-4f;
    unsigned seed = 42;
};

//ya adaptarlo al ivf lo que se saca del index de hnsw los template y alias publicos que funcioanan 
template <typename dist = default_distance_t,
          typename id = default_key_t,
          typename pos = default_slot_t,
          typename allocat = std::allocator<byte_t>,
          typename alloc_pos = allocat>
class IVF2 {    
public:
    using distance_t = dist;
    using vector_key_t = id;
    using key_t = id;
    using compressed_slot_t = pos;
    using dynamic_allocator_t = allocat;
    using tape_allocator_t = alloc_pos;
    using member_cref_t = member_cref_gt<vector_key_t>;
    using member_ref_t = member_ref_gt<vector_key_t>;
    //la clase iterador solo cambio la amiga la misma basicamente lo llama el usearch
    template <typename ref_at, typename index_at> 
    class member_iterator_gt {
        using ref_t = ref_at;
        using index_t = index_at;
        friend class IVF2;
        member_iterator_gt() noexcept {}
        member_iterator_gt(index_t* index, compressed_slot_t slot) noexcept : index_(index), slot_(slot){}
        index_t* index_{};
        compressed_slot_t slot_{};
      public:

        using iterator_category = std::random_access_iterator_tag;
        using value_type = ref_t;
        using difference_type = std::ptrdiff_t;
        using pointer = void;
        using reference = ref_t;
        //no le entra llo mismo como son nodos y el nuestro  un simple vec
        reference operator*() const noexcept{
            return ref_t{index_->ptr_clave(slot_), slot_};
        }
        vector_key_t key() const noexcept { 
            return index_->claves[slot_]; 
        }

        //buelve a ser tal cual esta en hnsw
        friend inline compressed_slot_t get_slot(member_iterator_gt const& it) noexcept { return it.slot_; }
        friend inline vector_key_t get_key(member_iterator_gt const& it) noexcept { return it.key(); }

        // clang-format off
        member_iterator_gt operator++(int) noexcept { member_iterator_gt old(index_, slot_); ++(*this); return old; }
        member_iterator_gt operator--(int) noexcept { member_iterator_gt old(index_, slot_); --(*this); return old; }
        member_iterator_gt operator+(difference_type d) noexcept { return member_iterator_gt(index_, static_cast<compressed_slot_t>(static_cast<std::size_t>(slot_) + d)); }
        member_iterator_gt operator-(difference_type d) noexcept { return member_iterator_gt(index_, static_cast<compressed_slot_t>(static_cast<std::size_t>(slot_) - d)); }
        member_iterator_gt& operator++() noexcept { slot_ = static_cast<compressed_slot_t>(static_cast<std::size_t>(slot_) + 1); return *this; }
        member_iterator_gt& operator--() noexcept { slot_ = static_cast<compressed_slot_t>(static_cast<std::size_t>(slot_) - 1); return *this; }
        member_iterator_gt& operator+=(difference_type d) noexcept { slot_ = static_cast<compressed_slot_t>(static_cast<std::size_t>(slot_) + d); return *this; }
        member_iterator_gt& operator-=(difference_type d) noexcept { slot_ = static_cast<compressed_slot_t>(static_cast<std::size_t>(slot_) - d); return *this; }
        bool operator==(member_iterator_gt const& other) const noexcept { return index_ == other.index_ && slot_ == other.slot_; }
        bool operator!=(member_iterator_gt const& other) const noexcept { return index_ != other.index_ || slot_ != other.slot_; }
        // clang-format on
    };

    using member_iterator_t = member_iterator_gt<member_ref_t, IVF2>;
    using member_citerator_t = member_iterator_gt<member_cref_t, IVF2 const>;

    //de nuevo se saco de hnsw 
    struct add_result_t {
        //los datos que quiero saber despues de una insercion aun no me gusta el size_t
        error_t error{};
        std::size_t new_size{};
        std::size_t visited_members{};
        std::size_t computed_distances{};
        //hasta aqui sirve pues distancias obvio va a ser mas
        std::size_t computed_distances_in_refines{};
        std::size_t computed_distances_in_reverse_refines{};
        compressed_slot_t slot{};
        //ver si no hubo error si lo hubo lo guarda
        explicit operator bool() const noexcept{ 
            return !error;
        }
        //guarda el error y lo devuelve
        add_result_t failed(error_t message) noexcept {
            error = std::move(message);
            return std::move(*this);
        }
    };

/*
/ esto es el resultado de una busqueda se saca directo de la de hnsw
*/
    struct match_t {
        member_cref_t member;
        distance_t distance;
        //constructoeres    
        inline match_t() noexcept : member({nullptr, 0}), distance((std::numeric_limits<distance_t>::max)()){}
        
        inline match_t(member_cref_t member, distance_t distance) noexcept : member(member), distance(distance){}

        inline match_t(match_t&& other) noexcept
            : member({other.member.key.ptr(), other.member.slot}), distance(other.distance){}
        
        inline match_t(match_t const& other) noexcept
            : member({other.member.key.ptr(), other.member.slot}), distance(other.distance){}
        //sobbrecarga para asignar 
        inline match_t& operator=(match_t const& other) noexcept {
            member.key.reset(other.member.key.ptr());
            member.slot = other.member.slot;
            distance = other.distance;
            return *this;
        }

        inline match_t& operator=(match_t&& other) noexcept {
            member.key.reset(other.member.key.ptr());
            member.slot = other.member.slot;
            distance = other.distance;
            return *this;
        }
    };
    //aun del hnsw que sirve para adaptarlo
    //a pesar del nombre solo es lo que marca del hnsw -> no es necesario cambiarlo por los centroides
    struct cluster_result_t {
        error_t error{};
        std::size_t visited_members{};
        std::size_t computed_distances{};
        match_t cluster{}; //el importante
        //lo veo esto devvuelve si hubo error 
        explicit operator bool() const noexcept { 
            return !error;
        }

        //y este el resultado y guarda el error

        cluster_result_t failed(error_t message) noexcept {
                error = std::move(message);
            return std::move(*this);
        }
    };

    //tal cual el hnsw


    struct stats_t {

        std::size_t nodes{};
        std::size_t edges{};
        std::size_t max_edges{};
        std::size_t allocated_bytes{};
    };

    //pequeño problemita no  hay aristasd tampoco vecinos
    class neighbors_view_t {
      public:
        std::size_t size() const noexcept {
            return 0; //0como no hay 
        }
    };

    //mismo problema no hay recorrido de nods asi que 
    /*
    class search_result_t {
        node_t const* nodes_{};
        top_candidates_t const* top_{};

        friend class index_gt;
        inline search_result_t(index_gt const& index, top_candidates_t const* top) noexcept
            : nodes_(index.nodes_), top_(top) {}

      public:
        /**  @brief  Number of search results found. 
        std::size_t count{};
        /**  @brief  Number of graph nodes traversed. 
        std::size_t visited_members{};
        /**  @brief  Number of times the distances were computed. 
        std::size_t computed_distances{};
        error_t error{};

        inline search_result_t() noexcept {}
        inline search_result_t(search_result_t&&) = default;
        inline search_result_t& operator=(search_result_t&&) = default;

        explicit operator bool() const noexcept { return !error; }
        search_result_t failed(error_t message) noexcept {
            error = std::move(message);
            return std::move(*this);
        }

        inline operator std::size_t() const noexcept { return count; }
        inline std::size_t size() const noexcept { return count; }
        inline bool empty() const noexcept { return !count; }
        inline match_t operator[](std::size_t i) const noexcept { return at(i); }
        inline match_t front() const noexcept { return at(0); }
        inline match_t back() const noexcept {
            usearch_assert_m(count > 0, "Can't call back() on an empty result set");
            return at(count - 1);
        }
        inline bool contains(vector_key_t key) const noexcept {
            for (std::size_t i = 0; i != count; ++i)
                if (at(i).member.key == key)
                    return true;
            return false;
        }
        inline match_t at(std::size_t i) const noexcept {
            candidate_t const* top_ordered = top_->data();
            candidate_t candidate = top_ordered[i];
            node_t node = nodes_[candidate.slot];
            return {member_cref_t{node.ckey(), candidate.slot}, candidate.distance};
        }

        /**
         *  @brief  Extracts the search results into a user-provided buffer, that unlike `dump_to`,
         *          may already contain some data, so the new and old results are merged together.
         *  @return The number of results stored in the buffer.
         *  @param[in] keys The buffer to store the keys of the search results.
         *  @param[in] distances The buffer to store the distances to the search results.
         *  @param[in] old_count The number of results already stored in the buffers.
         *  @param[in] max_count The maximum number of results that can be stored in the buffers.
         
        inline std::size_t merge_into(                 //
            vector_key_t* keys, distance_t* distances, //
            std::size_t old_count, std::size_t max_count) const noexcept {

            std::size_t merged_count = old_count;
            for (std::size_t i = 0; i != count; ++i) {
                match_t result = operator[](i);
                distance_t* merged_end = distances + merged_count;
                std::size_t offset = std::lower_bound(distances, merged_end, result.distance) - distances;
                if (offset == max_count)
                    continue;

                std::size_t count_worse = merged_count - offset - (max_count == merged_count);
                std::memmove(keys + offset + 1, keys + offset, count_worse * sizeof(vector_key_t));
                std::memmove(distances + offset + 1, distances + offset, count_worse * sizeof(distance_t));
                keys[offset] = result.member.key;
                distances[offset] = result.distance;
                merged_count += merged_count != max_count;
            }
            return merged_count;
        }

        /**
         *  @brief  Extracts the search results into a user-provided buffer.
         *  @return The number of results stored in the buffer.
         *  @param[in] keys The buffer to store the keys of the search results.
         *  @param[in] distances The buffer to store the distances to the search results.
         
        inline std::size_t dump_to(vector_key_t* keys, distance_t* distances) const noexcept {
            for (std::size_t i = 0; i != count; ++i) {
                match_t result = operator[](i);
                keys[i] = result.member.key;
                distances[i] = result.distance;
            }
            return count;
        }

        /**
         *  @brief  Extracts the search results into a user-provided buffer.
         *  @return The number of results stored in the buffer.
         *  @pam[in] keys The buffer to store the keys of the search results.
         
        inline std::size_t dump_to(vector_key_t* keys) const noexcept {
            for (std::size_t i = 0; i != count; ++i) {
                match_t result = operator[](i);
                keys[i] = result.member.key;
            }
            return count;
        }

        /**
         *  @brief  Extracts the search results into a user-provided buffer.
         *  @return The number of results stored in the buffer.
         *  @param[in] keys The buffer to store the keys of the search results.
         *  @param[in] distances The buffer to store the distances to the search results.
         *  @param[in] capacity The maximum number of results that can be stored in the buffers.
        
        inline std::size_t dump_to(vector_key_t* keys, distance_t* distances, std::size_t capacity) const noexcept {
            std::size_t i = 0;
            std::size_t initialized_count = (std::min)(count, capacity);
            for (; i != initialized_count; ++i) {
                match_t result = operator[](i);
                keys[i] = result.member.key;
                distances[i] = result.distance;
            }
            for (; i != capacity; ++i) {
                keys[i] = vector_key_t{};
                distances[i] = std::numeric_limits<distance_t>::has_signaling_NaN
                                   ? std::numeric_limits<distance_t>::signaling_NaN()
                                   : (std::numeric_limits<distance_t>::max)();
            }
            return initialized_count;
        }

        /**
         *  @brief  Extracts the search results into a user-provided buffer.
         *  @return The number of results stored in the buffer.
         *  @param[in] keys The buffer to store the keys of the search results.
         *  @param[in] capacity The maximum number of results that can be stored in the buffers.
         
        inline std::size_t dump_to(vector_key_t* keys, std::size_t capacity) const noexcept {
            std::size_t i = 0;
            std::size_t initialized_count = (std::min)(this->count, capacity);
            for (; i != initialized_count; ++i) {
                match_t result = operator[](i);
                keys[i] = result.member.key;
            }
            for (; i != capacity; ++i)
                keys[i] = vector_key_t{};

            return initialized_count;
        }
    };

    
    */
    class search_result_t {
        //en vez ed nodos mejor en pares de la distancia y posiciicion
        std::vector<std::pair<distance_t, compressed_slot_t>> resultados{};
        vector_key_t const* claves_res{};

        friend class IVF2;

        //el pos o slot permite sacar la direccion de la clave
        inline byte_t* ptr_clave(compressed_slot_t slot) const noexcept {
            return reinterpret_cast<byte_t*> (const_cast<vector_key_t*>(claves_res + slot));
        }

      public:
        //manejo de errores y datos de interes? bueno usearch lo pide tal cual her en hsw
        std::size_t count{};
        std::size_t visited_members{};
        std::size_t computed_distances{};
        error_t error{};
        //compilando, no compila en ligada  
        //
        inline search_result_t() noexcept {}//imagino caso vacio
        //mover los resultados sin compiarlos
        inline search_result_t(search_result_t&&) = default;
        inline search_result_t& operator=(search_result_t&&) = default;
        //hubo error? 
        explicit operator bool() const noexcept { return !error; }
        search_result_t failed(error_t message) noexcept {
            error = std::move(message);
            return std::move(*this);
        }
        //aca vole
        //vecinos encontrados los da y cheuea si no encontro
        inline operator std::size_t() const noexcept { return count; }
        inline std::size_t size() const noexcept { return count; }
        inline bool empty() const noexcept { return !count; }
        inline match_t operator[](std::size_t i) const noexcept { return at(i); }//lo devuelve el i
        inline match_t front() const noexcept { return at(0); }//mas cerca
        inline match_t back() const noexcept { return at(count - 1); }//mas lejos
        inline bool contains(vector_key_t key) const noexcept {
            for(std::size_t i = 0; i != count; ++i){
                if(at(i).member.key == key){
                    return true;
                }
            }
            return false;
        }
        // la distancia y el resultado del iesimo
        inline match_t at(std::size_t i) const noexcept {
            auto res = resultados[i];
            return {member_cref_t{ptr_clave(res.second), res.second}, res.first};
        }
        //comoo es edel hnsw entender esto no es coom el mio
        //por lo que entendi es mezclar los vecinos con los ya encontrados
        inline std::size_t merge_into(                 //
            vector_key_t* keys, distance_t* distances, 
            std::size_t old_count, std::size_t max_count) const noexcept {
                //los qqque ya se tienen
            std::size_t merged_count = old_count;
            //vusca los nuevos veecinos que se encontraron
            for(std::size_t i = 0; i != count; ++i){
                match_t result = operator[](i);
                distance_t* merged_end = distances + merged_count;//el ultimo de los actuales
                //siguen sinedo cositas de nodos donde va el nuevo vecino
                std::size_t offset = std::lower_bound(distances, merged_end, result.distance) - distances;
                if(offset == max_count){    //si no es bueno muere
                    continue;
                }
                    //N de resultados que se debe mover a la derecha   
                std::size_t count_worse = merged_count - offset - (max_count == merged_count);
                std::memmove(keys + offset + 1, keys + offset, count_worse * sizeof(vector_key_t));
                std::memmove(distances + offset + 1, distances + offset, count_worse * sizeof(distance_t));
                keys[offset] = result.member.key;
                distances[offset] = result.distance;
                merged_count += merged_count != max_count;
            }
            return merged_count;
        }
        //copiar las claves y distancias a los arrays del usuario
        inline std::size_t dump_to(vector_key_t* keys, distance_t* distances) const noexcept {
            for(std::size_t i = 0; i != count; ++i){
                match_t result = operator[](i);
                keys[i] = result.member.key;
                distances[i] = result.distance;
            }
            return count;
        }
        //lo ismo pero sin distancias
        inline std::size_t dump_to(vector_key_t* keys) const noexcept {
            for(std::size_t i = 0; i != count; ++i){
                keys[i] = at(i).member.key;
            }
            return count;
        }
    };

private:
    //  original del usearch
    index_config_t config_{};
    index_limits_t limits_{};
    parametros_ivf_t parametros{};//la clase que se creo arriba


    std::vector<vector_key_t> claves{};
    std::atomic<long long> n_vectores{0};
    mutable std::shared_mutex mutex_{}; //el acceso de varios hilos no es paralella pero no estaria mal como trabajo a futuro
    int dim = 0;

    //centroides se crean en la primera busqueda que llega al min
    //   mutable permite construir el indice desde search() que es const
    mutable bool construido = false;
    mutable int n_clusters = 0;
    mutable std::vector<float> cent_gruesos{};//y aqui la magi, en el dibujo se entiende mas
    mutable std::vector<std::vector<float>> cent_finos{};//cada grues tiene su conjunto de finos
    //guardar los gruesos y luego los finos con los slots
    mutable std::vector<std::vector<std::vector<compressed_slot_t>>> listas{};

    //esto del hnsw para acceder al nodo ahra  a la clave del slot
    inline byte_t* ptr_clave(compressed_slot_t slot) const noexcept {
        return reinterpret_cast<byte_t*>(const_cast<vector_key_t*>(claves.data() + slot));
    }

    template <typename M>
    bool construirlo(M&& metric) const;
    template <typename M>
    void asegurar_construido(M&& metric) const;

public:
    //debe de recibir lo mismos parmametros para que usearch lo lea
    explicit IVF2(index_config_t config = {}, dynamic_allocator_t = {}, tape_allocator_t = {}) noexcept : config_(config){}
    IVF2(IVF2 const&) = delete;//para que no se copie el indice 
    IVF2& operator=(IVF2 const&) = delete;
    //usearch passa la dimension
    void set_dimensions(std::size_t dimension) noexcept {
        dim = (int)dimension;
    }
    //esto es para modificar os parametros desde afuera y  para saver si ya esta construido
    parametros_ivf_t& params() noexcept {
        return parametros;
    }
    bool is_construido() const noexcept {
        
        return construido;
    }
    //cosas que neesito obtener de la original
    std::size_t connectivity() const noexcept {
        return config_.connectivity;
    }
    index_limits_t const& limits() const noexcept{
        return limits_;
    }
    //no hay nodos ni niveles de grafo entonces
    std::size_t size() const noexcept{
        return (std::size_t)n_vectores.load();
    }
    std::size_t capacity() const noexcept{
        return limits_.members;
    }
    std::size_t max_level() const noexcept {
        return 0;
    }
    bool is_immutable() const noexcept{
        return false;
    }
    double inverse_log_connectivity() const noexcept{
        return 0;
    }
    std::size_t neighbors_base_bytes() const noexcept{
        return 0;
    }
    std::size_t neighbors_bytes() const noexcept{
        return 0;
    }
//en vez de aristaas pasamos los datos de los centroides keys y listas
        //calculo la memoria de las estructuras del ivf
    std::size_t memory_usage(std::size_t = 0) const noexcept;
    //devuelve las estadisticas del indice
    stats_t stats() const noexcept;

    //original y adaptado del hnsw recorro los elementos por sus slots
    //empiezo desde el primer elem o slot
    member_iterator_t begin() noexcept{
    return {this, 0};
    }
    //apunto a la posicion despues del ultimo
    member_iterator_t end() noexcept {
        return {this, static_cast<compressed_slot_t>(size())};
    }
    //lo mismo pero para solo lectura
    member_citerator_t cbegin() const noexcept {
        return {this, 0};
    }
    member_citerator_t cend() const noexcept {
        return {this, static_cast<compressed_slot_t>(size())};
    }
    member_citerator_t begin() const noexcept {
        return cbegin();
    }
    member_citerator_t end() const noexcept{
        return cend();
    }
    //creo un iterador desde el slot que me pasan
    member_iterator_t iterator_at(std::size_t slot) noexcept{
        return {this, static_cast<compressed_slot_t>(slot)};
    }
    //lo mismo pero sin modificar
    member_citerator_t citerator_at(std::size_t slot) const noexcept {
        return {this, static_cast<compressed_slot_t>(slot)};
    }
    member_citerator_t iterator_at(std::size_t slot) const noexcept{
        return citerator_at(slot);
    }
    //recupero la referencia al miembro directamente por su slot
    member_ref_t at(std::size_t slot) noexcept {
        return {ptr_clave(static_cast<compressed_slot_t>(slot)), slot};
    }
    //lo mismo pero para solo lectura
    member_cref_t at(std::size_t slot) const noexcept {
        return {ptr_clave(static_cast<compressed_slot_t>(slot)), slot};
    }

    //sacado del hnsw solo reservo espacio para las claves
    bool try_reserve(index_limits_t limits);
    bool reserve(index_limits_t limits){
        return try_reserve(limits);
    }
    //borro los elementos y centroides
    void clear();
    //limpiadode memoria
    void reset();

    //del hnsw no cambio la firma pero inserto con la logica del ivf
    template <typename V, typename M, typename C = dummy_callback_t,
              typename P = dummy_prefetch_t>
    add_result_t add(vector_key_t clave, V&& valor, M&& metrica,
                     index_update_config_t = {}, C&& aviso = C{}, P&& = P{});

    //mantengo la funcion del hnsw pero aun no puedo reutilizar slots liberados
    template <typename V, typename M, typename C = dummy_callback_t>
    add_result_t update(member_iterator_t, vector_key_t, V&&, M&&, index_update_config_t = {},
                        C&& = C{}){
        return add_result_t{}.failed("El IV2F no deja reutilizar slots liberados");
    }
    //nuevamnete del hnsw pero adaptado pensar que en aed no me gustaba el adaptor
    template <typename V, typename M, typename F = dummy_predicate_t,
              typename P = dummy_prefetch_t>
    search_result_t search(V&& q, std::size_t cant, M&& metrica,
                           index_search_config_t config = {}, F&& filtro = F{}, P&& = P{}) const;
};

//implementaciones de las funcs de arriba
//dejo los templates en el mismo archivo para que se puedan usar

//propio del ivf construyo los gruesos los finos y las listas ahroa el fino creo que afecta mas a la presicion eso a tener en cuenta
template <typename dist, typename id, typename pos, typename allocat, typename alloc_pos>
template <typename M>
bool IVF2<dist, id, pos, allocat, alloc_pos>::construirlo(M&& metrica) const {
        long long n_puntos = n_vectores.load();
    if (!dim || n_puntos < parametros.min_construir){
        return false;
    }
    //usearch ya tiene los vectores recupero la direccion de cada uno
//se tiene las claves pero no el contenido 
    std::vector<const float*> base(n_puntos);
    for (long long punto = 0; punto < n_puntos; punto++){
        member_cref_t miembro{ptr_clave(static_cast<compressed_slot_t>(punto)), static_cast<std::size_t>(punto)};
        base[punto] = reinterpret_cast<const float*>(metrica.v(miembro));
    }

    //si no me indican cuantos gruesos usar saco la raiz de la cantidad despues de unas pruegas se dedicio que es emrjo no ir por el adaptativo
    std::mt19937 generador(parametros.seed);
    int k_grueso = parametros.n_clusters ? parametros.n_clusters : (int)std::sqrt((double)n_puntos); //si me la dan
    k_grueso = std::max(1, (int)std::min<long long>(k_grueso, n_puntos));//min uno max la cantidad final
    n_clusters = k_grueso;
    long long tam_muestra = std::min(parametros.tam_muestra, n_puntos);
    //la buena muestra aleatoria siento que sin esto tardaria mucho mas si empiezo desede los k primeroos
    std::vector<float> muestra = ivf_detail::muestra_aleatoria(base.data(), n_puntos, dim, tam_muestra, generador);
    std::vector<int> asig_muestra;
    cent_gruesos = ivf_detail::kmeans(muestra.data(), tam_muestra, dim, n_clusters, parametros.max_iter, parametros.tol, parametros.seed, asig_muestra);
    //recorro toda la base y guardo cada slot en el grupo de su grueso mas cercano
    std::vector<std::vector<long long>> grupos(n_clusters);
    for (long long punto = 0; punto < n_puntos; punto++){
        int celda = ivf_detail::cen_cercano(base[punto], cent_gruesos.data(), n_clusters, dim);
        grupos[celda].push_back(punto);
    }
    //cada grueso tendra sus propios finos y listas
    cent_finos.assign(n_clusters, {});
    listas.assign(n_clusters, {});
    //hago un kmeans por cada grueso usando solo sus propios puntos
    for (int celda = 0; celda < n_clusters; celda++){
        long long cantidad = grupos[celda].size();
        if (cantidad == 0){
            continue;
        }
        //junto las coordenadas de los puntos de este grueso para pasarlas al kmeans
        std::vector<float> datos_celda((size_t)cantidad * dim);
        for (long long i = 0; i < cantidad; i++){
            const float* origen = base[grupos[celda][i]];
            std::copy(origen, origen + dim, datos_celda.begin() + i * dim);
        }
        //que sentido habria en terne mas finos que puntos? muere
        int k_fino = (int)std::min<long long>(parametros.n_clusters1, cantidad);
        std::vector<int> asig_fina;
        cent_finos[celda] = ivf_detail::kmeans(datos_celda.data(), cantidad, dim, k_fino, parametros.max_iter, parametros.tol, parametros.seed, asig_fina);


        //asig_fina me dice a que fino va el punto dando su pos(slot original)
        listas[celda].resize(k_fino);
        for (long long i = 0; i < cantidad; i++){
            listas[celda][asig_fina[i]].push_back(static_cast<compressed_slot_t>(grupos[celda][i]));
        }
    }
    construido = true;
    return true;
}

template <typename dist, typename id, typename pos, typename allocat, typename alloc_pos>
template <typename M>
void IVF2<dist, id, pos, allocat, alloc_pos>::asegurar_construido(M&& metrica) const{
    //primero verifico si hace falta entrenar sin bloquear a los demas lectores
    {
        std::shared_lock<std::shared_mutex> bloqueo(mutex_);
        if (construido || n_vectores.load() < parametros.min_construir){
            return;
        }
    }
    //pido acceso para ver si otro lo construyo
    std::unique_lock<std::shared_mutex> bloqueo(mutex_);
    if (!construido){
        construirlo(metrica);
    }
}

//calculo la memoria de claves centroides y listas sin contar los vectores de usearch
template <typename dist, typename id, typename pos, typename allocat, typename alloc_pos>
std::size_t IVF2<dist, id, pos, allocat, alloc_pos>::memory_usage(std::size_t) const noexcept {
    //sumo la capacidad reservada para las claves y los gruesos
    std::size_t bytes = claves.capacity() * sizeof(vector_key_t) + cent_gruesos.capacity() * sizeof(float);
    //sumo el espacio reservado para los finos de cada grueso
    for (auto const& fino : cent_finos){
        bytes += fino.capacity() * sizeof(float);
    }
    //sumo el espacio reservado para los pos/slosts)
    for (auto const& celda : listas){
        for (auto const& lista : celda){
            bytes += lista.capacity() * sizeof(compressed_slot_t);
        }
    }
    return bytes;
}

template <typename dist, typename id, typename pos, typename allocat, typename alloc_pos>
typename IVF2<dist, id, pos, allocat, alloc_pos>::stats_t IVF2<dist, id, pos, allocat, alloc_pos>::stats() const noexcept {
    stats_t res{};
    //antes eran nodos ahora ya no, vecs
    res.nodes = size();
    res.allocated_bytes = memory_usage();
    return res;
}

template <typename dist, typename id, typename pos, typename allocat, typename alloc_pos>
bool IVF2<dist, id, pos, allocat, alloc_pos>::try_reserve(index_limits_t limits){
    //original del hnsw, no reduzco los limites que ya tenia
    limits.threads_add = (std::max)(limits.threads_add, limits_.threads_add);
    limits.threads_search = (std::max)(limits.threads_search, limits_.threads_search);
    limits.members = (std::max)(limits.members, limits_.members);
    std::unique_lock<std::shared_mutex> bloqueo(mutex_);
    //reservo espacio para las claves sin crear elementos
    claves.reserve(limits.members);
    limits_ = limits;
    return true;
}

template <typename dist, typename id, typename pos, typename allocat, typename alloc_pos>
void IVF2<dist, id, pos, allocat, alloc_pos>::clear(){
    //borro las claves centroides y listas,  pero se mantiene la dimension y los parametros
    std::unique_lock<std::shared_mutex> bloqueo(mutex_);
    claves.clear();
    n_vectores = 0;
    construido = false;
    cent_gruesos.clear();
    cent_finos.clear();
    listas.clear();
}

template <typename dist, typename id, typename pos, typename allocat, typename alloc_pos>
void IVF2<dist, id, pos, allocat, alloc_pos>::reset(){
    //limpiarlo osea la memoria
    clear();
    claves.shrink_to_fit();
    limits_ = index_limits_t{unreserved};
}
//hora el insertion en el base no era tan dificil 
template <typename dist, typename id, typename pos, typename allocat, typename alloc_pos>
template <typename V, typename M, typename C, typename P>
typename IVF2<dist, id, pos, allocat, alloc_pos>::add_result_t IVF2<dist, id, pos, allocat, alloc_pos>::add(vector_key_t clave, V&& valor, M&& metrica, index_update_config_t,C&& aviso, P&&){
    add_result_t res;
    std::unique_lock<std::shared_mutex> bloqueo(mutex_);
    //el nuevo slot es la siguiente pos libre
    std::size_t slot = claves.size();
    if (slot >= limits_.members){
        return res.failed("Reserva espacio antes de intentar meter");
    }//guardo la clave y le AVISO a usearch para que guarde el vec en el pos/slot
    claves.push_back(clave);
    n_vectores = (long long)claves.size();
    aviso(member_ref_t{ptr_clave(static_cast<compressed_slot_t>(slot)), slot});



    //si ya tengo centroides busco donde va el punto como dijo el profe no es necesario reentrenar por cada nuevo punto
    //no ec necesario reentrenar todo por añadir
    if (construido){
        std::vector<float> nuevo(dim);
        std::memcpy(nuevo.data(), reinterpret_cast<byte_t const*>(valor), dim * sizeof(float));
        int celda = ivf_detail::cen_cercano(nuevo.data(), cent_gruesos.data(), n_clusters, dim);
        //si este grueso no tiene finos uso el punto como el fino
        if (cent_finos[celda].empty()){
        cent_finos[celda] = nuevo;
            listas[celda].resize(1);
            listas[celda][0].push_back(static_cast<compressed_slot_t>(slot));
        }
        else {
            //si ya tiene finos busco el mas cerca y bueno es necesario guardar su pos
                int k_fino = (int)(cent_finos[celda].size() / dim);
            int f = ivf_detail::cen_cercano(nuevo.data(), cent_finos[celda].data(), k_fino, dim);
            listas[celda][f].push_back(static_cast<compressed_slot_t>(slot));
        }
    }
    res.new_size = claves.size();
    res.slot = static_cast<compressed_slot_t>(slot);
    return res;
}
//el tercer mas importante
template <typename dist, typename id, typename pos, typename allocat, typename alloc_pos>
template <typename V, typename M, typename F, typename P>
typename IVF2<dist, id, pos, allocat, alloc_pos>::search_result_t IVF2<dist, id, pos, allocat, alloc_pos>::search(V&& q, std::size_t cant, M&& metrica, index_search_config_t config,F&& filtro, P&&) const{
    search_result_t res;
    //si la cantidad es 0 bueno no busca nada
    if (!cant){
        return res;
    }
    if (!config.expansion){
        config.expansion = default_expansion_search();
    
    }
    //verifico si ya se hizo para ver si lo construimos 
    asegurar_construido(metrica);
    //permito que otros hilos tambien puedan leer el indice
    std::shared_lock<std::shared_mutex> bloqueo(mutex_);
    long long n_puntos = n_vectores.load();
    if (!n_puntos){
        return res;
    }
    std::vector<std::pair<distance_t, compressed_slot_t>> candidatos;
    

    //cuento las distancias calculadas contra los centroides
    long long dist_cent = 0;
    //para cada slot verifico si pasa el filtro y calculo la distancia al vector real
    auto considerar = [&](compressed_slot_t slot){
        member_cref_t miembro{ptr_clave(slot), slot};
        if (!filtro(miembro)){
            return;
        }
        candidatos.push_back({metrica(q, miembro), slot});
    };


        //si aun no tengo centroides busco por fuerza bruta
    if (!construido){
        for (long long punto = 0; punto < n_puntos; punto++){
            considerar(static_cast<compressed_slot_t>(punto));
        }
    }
    else {
        std::vector<float> consulta(dim);
        std::memcpy(consulta.data(), reinterpret_cast<byte_t const*>(q), dim * sizeof(float));

        //expansion me dice cuantas listas finas visitar y expansion entre 4 cuantos gruesos mas ya es avaricia osea fuerza bruta
        int vis_gruesos = std::max(1, (int)std::min<std::size_t>(n_clusters, config.expansion / 4));
        int vis_finos = (int)config.expansion;
        std::vector<std::pair<float, int>> celdas(n_clusters);//encuentro las distancias y oordeno los que voy a chequear
        for (int celda = 0; celda < n_clusters; celda++){
            celdas[celda] = { ivf_detail::eucli(consulta.data(), cent_gruesos.data() + (size_t)celda * dim, dim), celda };
        }
        dist_cent += n_clusters;
        std::partial_sort(celdas.begin(), celdas.begin() + vis_gruesos, celdas.end());
        //cojo todos los finos de los gruesos vistos con sus distancias
        std::vector<std::pair<float, std::pair<int,int>>> subceldas;
        for (int c = 0; c < vis_gruesos; c++){
            int celda = celdas[c].second;
            int n_finas = (int)(cent_finos[celda].size() / dim);
            for (int f = 0; f < n_finas; f++){
                float distancia = ivf_detail::eucli(consulta.data(), cent_finos[celda].data() + (size_t)f * dim, dim);
                subceldas.push_back({ distancia, { celda, f } });
            }
        dist_cent += n_finas;
        }
        //elijo los finos mas cercanos entre todos los gruesos y no por cada grueso
        if (vis_finos > (int)subceldas.size()){
            vis_finos = (int)subceldas.size();
        }
        std::partial_sort(subceldas.begin(), subceldas.begin() + vis_finos, subceldas.end());
        //recorro los pos de las listas escogidas y calculo las distancia a cada point

        for (int s = 0; s < vis_finos; s++){
            int c = subceldas[s].second.first;
            int f = subceldas[s].second.second;
            const std::vector<compressed_slot_t>& lista = listas[c][f];
            for (std::size_t i = 0; i < lista.size(); i++){
                considerar(lista[i]);
            }
        }
    }

    //ordeno los k mejores candidatos y elimino los que sobran
std::size_t visitados = candidatos.size();
std::size_t k = std::min(cant, candidatos.size());
std::partial_sort(candidatos.begin(), candidatos.begin() + k, candidatos.end());
candidatos.resize(k);


    //devuelvo los resultados con el formato de usearch 
    res.resultados = std::move(candidatos);

    //guardo la direccion de las claves para recuperarlas por su slot/pos
    res.claves_res = claves.data();
    res.count = k;
    res.visited_members = visitados;
    //sumo las distancias a los puntos y a los centroides
    res.computed_distances = visitados + (std::size_t)dist_cent;
    return res;
}

}
}