#include "graph.h"
#include "vector.h"
#include <limits.h>
#include <math.h>
#include <stdlib.h>

/*
################################################################
# INIZIALIZZAZIONE PESI                                        #
################################################################
*/

af_array init_weights(dim_t righe, dim_t colonne){

    dim_t dims[] = {righe, colonne};
    dim_t scalare[] = {1};
    af_array casuali = 0, scala = 0, pesi = 0;

   
    af_randn(&casuali, 2, dims, f64);
    af_constant(&scala, sqrt(2.0 / (double)righe), 1, scalare, f64);
    af_mul(&pesi, casuali, scala, true);
    

    af_release_array(casuali);
    af_release_array(scala);

    return pesi;
}

/*
################################################################
# GESTIONE DEI NODI                                            #
################################################################
*/

node* alloc_node(node_type type)
{
    node* nodo = calloc(1, sizeof *nodo);
    if (nodo != NULL) {
        nodo->tipo = type;
    }
    return nodo;
}

void init_node(node* nodo, af_array valore,
               af_array gradiente_input_1, af_array gradiente_input_2, op operazione,
               node_type tipo, vector* childs,vector* fathers){
    
    nodo->valore = valore;
    nodo->gradiente_input_1 = gradiente_input_1;
    nodo->gradiente_input_2 = gradiente_input_2;
    nodo->operazione = operazione;
    nodo->tipo = tipo;
    nodo->childs = childs;
    nodo->fathers = fathers;
    nodo->in_queue = 0;
    if(childs != NULL)
        nodo->gradients_to_be_received = childs->length - 1;
    else
        nodo->gradients_to_be_received =  0;

}


node* create_val(af_array val,node_type type){
    if(type > 0 && type <= 4){
        node* node = alloc_node(type);
        init_node(node,val,NULL,NULL,OP_NULL,type,NULL,NULL);
        return node;
    }else{
        node* node = alloc_node(type);
        init_node(node,val,NULL,NULL,OP_NULL,TYPE_VAL,NULL,NULL);
        return node;
    }
}

void add_child(node* father,node* child){
    if(father->childs == NULL){
        father->childs = create_vector(1);

    }else if(father->childs->length >= father->childs->size){
        father->childs = resize_vector(father->childs);
    }

    if(child->fathers == NULL){
        child->fathers = create_vector(1);
    }else if(child->fathers->length >= child->fathers->size){
        child->fathers = resize_vector(child->fathers);
    }

    add_node(father->childs, child);
    add_node(child->fathers, father);
    father->gradients_to_be_received++;
}

void decrement_gradients_to_be_received(vector* nodes){
    for(int i = 0; i < nodes->length; i++)
        nodes->nodes[i]->gradients_to_be_received--;
}

int get_gradient(node* pre_node, node* cur_node, af_array* gradiente){
    if(get_index(pre_node->fathers, 0) == cur_node)
        *gradiente = pre_node->gradiente_input_1 != NULL ? pre_node->gradiente_input_1 : pre_node->gradiente_input_2;

    else if(get_index(pre_node->fathers, 1) == cur_node)
        *gradiente = pre_node->gradiente_input_2 != NULL ? pre_node->gradiente_input_2 : pre_node->gradiente_input_1;

    else return 0;

    return 1;
}

/*
################################################################
# COSTRUZIONE DELLE OPERAZIONI                                 #
################################################################
*/

node* add_op(node* left_node,node* right_node, af_array target,op op){

    switch (op){
    case OP_MATMUL:
        return add_matmul(left_node,right_node,op);
    case OP_MUL:
        return add_mul(left_node,right_node,op);
    case OP_SUM:
        return add_sum(left_node,right_node,op);
    case OP_DIV:
        return add_div(left_node,right_node,op);
    case OP_TRANSPOSE:
        return add_transpose(left_node,op);
    case OP_RELU:
        return add_activation(left_node,relu,op);
    case OP_RMSNORM:
        return add_rms_norm(left_node,right_node,op);
    case OP_SOFTMAX:
        return add_softmax(left_node,op);
    case OP_CROSS_ENTROPY:
        return add_loss(left_node,target,cross_entropy,op);
    default:
        return NULL;
    }

}

node* add_matmul(node* left_node,node* right_node,op op){

    af_array A = 0;
    dim_t left_dims[4], right_dims[4];

    af_get_dims(&left_dims[0], &left_dims[1],&left_dims[2], &left_dims[3],left_node->valore); 
    af_get_dims(&right_dims[0], &right_dims[1],&right_dims[2], &right_dims[3],right_node->valore);

    if (left_dims[1] != right_dims[0]) {
        printf("[!] dimensioni non copatibili");
    }

    af_matmul(&A,left_node->valore,right_node->valore,AF_MAT_NONE,AF_MAT_NONE);

    node* node = alloc_node(TYPE_OP);
    init_node(node,A,NULL,NULL,op,TYPE_OP,NULL,NULL);
    add_child(left_node,node);
    add_child(right_node,node);
    return node;
}

node* add_mul(node* left_node,node* right_node,op op){
    af_array A = 0;
    af_mul(&A, left_node->valore, right_node->valore, true);

    node* node = alloc_node(TYPE_OP);
    init_node(node,A,NULL,NULL,op,TYPE_OP,NULL,NULL);
    add_child(left_node,node);
    add_child(right_node,node);
    return node;
}

node* add_sum(node* left_node,node* right_node,op op){

    af_array A = 0;

    af_add(&A, left_node->valore,right_node->valore, true);

    node* node = alloc_node(TYPE_OP);
    init_node(node,A,NULL,NULL,op,TYPE_OP,NULL,NULL);
    add_child(left_node,node);
    add_child(right_node,node);
    return node;
}

node* add_div(node* left_node,node* right_node,op op){

    af_array A = 0;
    af_div(&A, left_node->valore, right_node->valore, true);

    node* node = alloc_node(TYPE_OP);
    init_node(node,A,NULL,NULL,op,TYPE_OP,NULL,NULL);
    add_child(left_node,node);
    add_child(right_node,node);
    return node;
}

node* add_transpose(node* input_node, op op){
    af_array A = 0;
    af_transpose(&A, input_node->valore, false);

    node* node = alloc_node(TYPE_OP);
    init_node(node,A,NULL,NULL,op,TYPE_OP,NULL,NULL);
    add_child(input_node,node);
    return node;
}

node* add_activation(node* input_node, af_array (*fun)(af_array),op op){

    af_array A = fun(input_node->valore);

    node* node = alloc_node(TYPE_OP);
    init_node(node,A,NULL,NULL,op,TYPE_OP,NULL,NULL);
    add_child(input_node,node);
    return node;
}

node* add_rms_norm(node* to_norm,node* gamma,op op){
    node* normalizzato = add_activation(to_norm, rms_norm, op);
    return add_mul(normalizzato, gamma, OP_MUL);
}

node* add_softmax(node* input_node,op op){

    af_array A = 0;
    af_copy_array(&A, input_node->valore);

    A = softmax(A,1);

    node* node = alloc_node(TYPE_OP);
    init_node(node,A,NULL,NULL,op,TYPE_OP,NULL,NULL);
    add_child(input_node,node);
    return node;
}

node* add_loss(node* input_node,af_array target,af_array (*fun)(af_array,af_array),op op){

    af_array A = fun(input_node->valore,target);

    node* node = alloc_node(TYPE_OP);
    init_node(node,A,NULL,NULL,op,TYPE_OP,NULL,NULL);
    add_child(input_node,node);
    return node;
}

/*
################################################################
# RICERCA DELLE FOGLIE                                         #
################################################################
*/


/*
################################################################
# UTILITA                                                      #
################################################################
*/

