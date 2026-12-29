#include "MLP.h"

/*
################################################################
# RILASCIO DELLA MEMORIA DELLA MLP                             #
################################################################
*/

static void _clear_gradients(node* nodo){
    if(nodo->gradiente_input_1 != NULL) af_release_array(nodo->gradiente_input_1);
    if(nodo->gradiente_input_2 != NULL) af_release_array(nodo->gradiente_input_2);
    nodo->gradiente_input_1 = NULL;
    nodo->gradiente_input_2 = NULL;
}

static void _free_vector(vector* vec){
    if(vec != NULL){
        free(vec->nodes);
        free(vec);
    }
}

void _clear_mlp(vector* graph){
    vector* nodi = create_vector(graph->length > 0 ? graph->length : 1);
    for(int i = 0; i < graph->length; i++) add_node(nodi, graph->nodes[i]);

    // Raccogli i nodi prima di liberarli, evitando di visitare due volte quelli condivisi.
    for(int i = 0; i < nodi->length; i++){
        vector* figli = nodi->nodes[i]->childs;
        if(figli == NULL) continue;
        for(int j = 0; j < figli->length; j++){
            node* figlio = figli->nodes[j];
            int presente = 0;
            for(int k = 0; k < nodi->length; k++){
                if(nodi->nodes[k] == figlio) presente = 1;
            }
            if(!presente){
                if(nodi->length == nodi->size) nodi = resize_vector(nodi);
                add_node(nodi, figlio);
            }
        }
    }

    for(int i = 0; i < nodi->length; i++){
        node* corrente = nodi->nodes[i];
        _clear_gradients(corrente);
        _free_vector(corrente->childs);
        _free_vector(corrente->fathers);
        corrente->childs = NULL;
        corrente->fathers = NULL;
        corrente->in_queue = 0;
        corrente->gradients_to_be_received = 0;
        if(i >= graph->length){
            if(corrente->valore != NULL) af_release_array(corrente->valore);
            free(corrente);
        }
    }
    _free_vector(nodi);
}

void _free_mlp(vector* graph){
    _clear_mlp(graph);
    for(int i = 0; i < graph->length; i++){
        if(graph->nodes[i]->valore != NULL) af_release_array(graph->nodes[i]->valore);
        free(graph->nodes[i]);
    }
    _free_vector(graph);
}

/*
################################################################
# MLP                                                          #
################################################################
*/

vector* init_graph(int layers[], int nlayers, af_array input){
    vector* graph = create_vector(2 * nlayers + 1);

    for(int i = 0; i < graph->size; i++){
        af_array valore = 0;
        node_type tipo;

        if(i == graph->size - 1){
            tipo = TYPE_INPUT;
            if(input != NULL) af_retain_array(&valore, input);
        }else if(i % 2 == 0){
            tipo = TYPE_WEIGHT;
            valore = init_weights(layers[(i / 2) - 1], layers[i / 2]);
        }else{
            tipo = TYPE_BIAS;
            dim_t dims[] = {1, layers[i / 2]};
            af_constant(&valore, 0.0, 2, dims, f64);
        }

        node* nodo = alloc_node(tipo);
        init_node(nodo, valore, NULL, NULL, OP_NULL, tipo, NULL, NULL);
        add_node(graph, nodo);
    }
    return graph;
}

void _update_weights(vector* graph){
    for(int i = 0; i < graph->length; i++){
        node* current = graph->nodes[i];
        if(current->tipo == TYPE_WEIGHT || current->tipo == TYPE_BIAS){
            sgd(&current->valore, current->gradiente_input_1, 0.01);
        }
    }
}

void train_mlp(loss_fun loss, af_array target, vector* graph, activation_fun activation, activation_fun output_fun){
    node* prediction = forward_mlp(graph, activation, output_fun);
    node* node_loss = NULL;

    if(loss == CROSS_ENTROPY)
        node_loss = add_op(prediction, NULL, target, OP_CROSS_ENTROPY);

    node* nodi[] = {node_loss};
    vector leafs = {.nodes = nodi, .size = 1, .length = 1};
    backwards(&leafs, target);
    _update_weights(graph);
}

node* forward_mlp(vector* graph, activation_fun activation, activation_fun output_fun){
    _clear_mlp(graph);
    node* current = graph->nodes[graph->length - 1];

    for(int i = 0; i < graph->length - 1; i += 2){
        // Il primo padre e l'ingresso, il secondo e il peso o il bias.
        current = add_op(current, graph->nodes[i], NULL, OP_MATMUL);
        current = add_op(current, graph->nodes[i + 1], NULL, OP_SUM);
        if(i + 2 < graph->length - 1 && activation == RELU){
            current = add_op(current, NULL, NULL, OP_RELU);
        }
    }
    if(output_fun == RELU) return add_op(current, NULL, NULL, OP_RELU);

    return add_op(current, NULL, NULL, OP_SOFTMAX);
}

void train_loop(loss_fun loss, af_array target, vector* graph, activation_fun activation, int epochs, int batch_size){
    
    if(epochs <= 0) return;
    if(graph == NULL || graph->length == 0 || target == NULL || batch_size <= 0){
        fprintf(stderr, "[!] Input, target o dimensione del batch non validi\n");
        return;
    }

    node* input_node = graph->nodes[graph->length - 1];
    af_array input = input_node->valore;
    dim_t input_dims[4], target_dims[4];

    if(input == NULL ||
       af_get_dims(&input_dims[0], &input_dims[1], &input_dims[2], &input_dims[3], input) != AF_SUCCESS ||
       af_get_dims(&target_dims[0], &target_dims[1], &target_dims[2], &target_dims[3], target) != AF_SUCCESS ||
       input_dims[0] != target_dims[0] || input_dims[0] == 0 ||
       input_dims[2] != 1 || input_dims[3] != 1 || target_dims[2] != 1 || target_dims[3] != 1){
        fprintf(stderr, "[!] Input e target devono essere matrici con lo stesso numero di righe\n");
        return;
    }

    int eseguito = 0;
    for(int epoch = 0; epoch < epochs; epoch++){
        for(dim_t inizio = 0; inizio < input_dims[0];){
            dim_t rimasti = input_dims[0] - inizio;
            dim_t numero = rimasti < batch_size ? rimasti : batch_size;
            af_seq indici[] = {af_make_seq((double)inizio, (double)(inizio + numero - 1), 1), af_span};
            af_array input_batch = NULL, target_batch = NULL;

            if(af_index(&input_batch, input, 2, indici) != AF_SUCCESS ||
               af_index(&target_batch, target, 2, indici) != AF_SUCCESS){
                if(input_batch != NULL) af_release_array(input_batch);
                if(target_batch != NULL) af_release_array(target_batch);
                fprintf(stderr, "[!] Impossibile creare il batch\n");
                if(eseguito) _clear_mlp(graph);
                return;
            }

            input_node->valore = input_batch;
            train_mlp(loss, target_batch, graph, activation, SOFTMAX);
            input_node->valore = input;
            af_release_array(input_batch);
            af_release_array(target_batch);
            eseguito = 1;
            inizio += numero;
        }
    }
    if(eseguito) _clear_mlp(graph);
}


