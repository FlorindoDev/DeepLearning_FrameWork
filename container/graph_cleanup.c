#include "graph_cleanup.h"

/*
################################################################
# Helper                                                       #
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

/*
################################################################
# cleaner                                                      #
################################################################
*/

void clear_graph(vector* graph){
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

void free_graph(vector* graph){
    clear_graph(graph);
    for(int i = 0; i < graph->length; i++){
        if(graph->nodes[i]->valore != NULL) af_release_array(graph->nodes[i]->valore);
        free(graph->nodes[i]);
    }
    _free_vector(graph);
}
