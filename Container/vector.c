#include "vector.h"
#include "graph.h"
#include <limits.h>

/*
################################################################
# CREAZIONE E RIDIMENSIONAMENTO                                #
################################################################
*/

vector* create_vector(int size){

    if(size < 0) return NULL;
    vector* vec = calloc(1, sizeof(vector));

    vec->nodes = calloc(size > 0 ? size : 1, sizeof(node*));

    if(vec->nodes == NULL){
        free(vec);
        return NULL;
    }

    vec->length = 0;
    vec->size = size;
    return vec;
}

vector* resize_vector(vector* vec){

    vector* new_vec = create_vector(vec->size * 2);

    for(int i = 0; i < vec->length; i++){
        new_vec->nodes[i] = vec->nodes[i];
    }

    new_vec->length = vec->length;

    free(vec->nodes);
    free(vec);
    return new_vec;
}

/*
################################################################
# INSERIMENTO DEI NODI                                         #
################################################################
*/

void add_node(vector* vec, node* node){
    if(vec->length < vec->size){
        vec->nodes[vec->length] = node;
        vec->length++;  
    }

}

/*
################################################################
# ACCESSO AI NODI                                              #
################################################################
*/

int isEmpty(vector* vec){

    if(vec->length == 0 || vec->size  == 0 || vec->nodes == NULL){
        return 1;
    }

    return 0;

}

node* head(vector* vec){
    if(vec->length >= 1){
        return vec->nodes[0];
    }

    return NULL;

}

node* first_different(vector* vec, node* excluded){
    for(int i = 0; i < vec->length; i++){
        if(vec->nodes[i] != NULL && vec->nodes[i] != excluded){
            return vec->nodes[i];
        }
    }
    return NULL;
}

node* find_by_type(vector* vec, int type){
    for(int i = 0; i < vec->length; i++){
        if(vec->nodes[i] != NULL && (int)vec->nodes[i]->tipo == type){
            return vec->nodes[i];
        }
    }
    return NULL;
}

node* find_by_operation(vector* vec, int operation){
    for(int i = 0; i < vec->length; i++){
        if(vec->nodes[i] != NULL && (int)vec->nodes[i]->operazione == operation){
            return vec->nodes[i];
        }
    }
    return NULL;
}

node* get_index(vector* vec, int index){
    if(vec->length >= index){
        return vec->nodes[index];
    }

    return NULL;

}

af_array head_values(vector* vec){
    if(vec->length >= 1){
        return vec->nodes[0]->valore;
    }

    return NULL;

}


/*
################################################################
# UNIONE DEI VETTORI                                           #
################################################################
*/

vector* join_vectors(vector* vec1, vector* vec2){
    vector* result = create_vector((vec1->length + vec2->length) * 2);

    for(int i = 0; i < vec1->length; i++){
        add_node(result, vec1->nodes[i]);
    }
    for(int i = 0; i < vec2->length; i++){
        add_node(result, vec2->nodes[i]);
    }

    free(vec1->nodes);
    free(vec1);
    free(vec2->nodes);
    free(vec2);
    return result;
}

void right_join(vector* vec1, vector* vec2){
    if(vec1->length <= (vec2->size - vec2->length)){
        for (int i = 0; i < vec1->length; i++){
            add_node(vec2, vec1->nodes[i]);
        }        
    }
    return;
}

void left_join(vector* vec1, vector* vec2){
    if (vec2->length <= (vec1->size - vec1->length)){
        for (int i = 0; i < vec2->length; i++){
            add_node(vec1, vec2->nodes[i]);
        }
    }
    return;
}
