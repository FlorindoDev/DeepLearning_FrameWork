#include "MLP.h"
#include "../../optimizers/optimizer.h"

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

void train(loss_fun loss, af_array target, vector* graph, activation_fun activation){
    node* output = forward(graph, activation);
    node* node_loss = NULL;

    if(loss == CROSS_ENTROPY)
        node_loss = add_op(output, NULL, target, OP_CROSS_ENTROPY);

    node* nodi[] = {node_loss};
    vector leafs = {.nodes = nodi, .size = 1, .length = 1};
    backwards(&leafs, target);
    _update_weights(graph);
}

node* forward(vector* graph, activation_fun activation){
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
    return add_op(current, NULL, NULL, OP_SOFTMAX);
}


