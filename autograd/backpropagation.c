#include "backpropagation.h"

/*
################################################################
# DICHIARAZIONI DEGLI HELPER                                   #
################################################################
*/

static void _accumulate_first_gradient(node* node, af_array gradiente);
static void _accumulate_second_gradient(node* node, af_array gradiente);
static void _weight_node_gradient(node* pre_node, node* cur_node);
static void _input_node_gradient(node* pre_node, node* cur_node);
static af_array _softmax_gradient_helper(af_array predizioni, af_array gradiente_loss);

/*
################################################################
# VISITA DEL GRAFO                                             #
################################################################
*/

void backwards(vector* leafs, af_array targets){

    for(int i=0;i<leafs->length;i++){
        backwards_helper(leafs->nodes[i],NULL,targets);
    }

}

void backwards_helper(node* cur_node, node* pre_node, af_array targets){

    if(cur_node->tipo == TYPE_WEIGHT){
        _weight_node_gradient(pre_node, cur_node);
    }else if(cur_node->tipo == TYPE_BIAS){
        bias_gradient(pre_node, cur_node);
    }else if(cur_node->tipo == TYPE_INPUT){
        _input_node_gradient(pre_node, cur_node);
    }

    switch (cur_node->operazione){
    case OP_MATMUL:
        matmul_gradient(pre_node, cur_node);
        break;
    case OP_SUM:
        sum_gradient(pre_node, cur_node);
        break;

    case OP_RELU:
        activation_fun_gradient(pre_node,cur_node,relu_derivative);
        break;

    case OP_SOFTMAX:
        softmax_gradient(pre_node, cur_node);
        break;

    case OP_CROSS_ENTROPY:
        cross_entropy_gradient(cur_node, targets);
        break;

    case OP_NULL:
        break;

    }

    if(cur_node->fathers == NULL || isEmpty(cur_node->fathers)){
        return;
    }

    for(int i=0; i < cur_node->fathers->length; i++){
        backwards_helper(get_index(cur_node->fathers, i),cur_node, NULL);  
    }

    return;

}

/*
################################################################
# GRADIENTI DELLE OPERAZIONI                                   #
################################################################
*/

void matmul_gradient(node* pre_node, node* node){
    struct node* weight = find_by_type(node->fathers, TYPE_WEIGHT);
    struct node* input = first_different(node->fathers, weight);

    if(input == NULL) input = first_different(node->fathers, weight);
    if(input == NULL || weight == NULL) return;

    af_array gradiente_input = input_gradient(pre_node->gradiente_input_1, weight);
    af_array gradiente_weight = weight_gradient(pre_node->gradiente_input_1, input);

    if(gradiente_input != NULL) _accumulate_first_gradient(node, gradiente_input);
    if(gradiente_weight != NULL) _accumulate_second_gradient(node, gradiente_weight);
}

void sum_gradient(node* pre_node, node* node){
    // Handle distinto: l'accumulo puo' rilasciarlo senza invalidare il figlio.
    af_array gradeinte_child = 0;
    if(af_retain_array(&gradeinte_child, pre_node->gradiente_input_1) != AF_SUCCESS) return;
    _accumulate_first_gradient(node, gradeinte_child);

}

void activation_fun_gradient(node* pre_node, node* node,af_array (*fun)(af_array)){

    af_array accumulate_grad = pre_node->gradiente_input_1;
    af_array jacobiana_fun = fun(head_values(node->fathers));
    af_array gradiente_fun = 0;
    af_mul(&gradiente_fun, accumulate_grad, jacobiana_fun, false);
    af_release_array(jacobiana_fun);

    _accumulate_first_gradient(node, gradiente_fun);

}

void softmax_gradient(node* pre_node, node* node){
    af_array gradeinte_child = pre_node->gradiente_input_1;
    
    af_array gradiente = _softmax_gradient_helper(node->valore, gradeinte_child);
    _accumulate_first_gradient(node, gradiente);
}

void cross_entropy_gradient(node* node, af_array targets){
    af_array gradiente = cross_entropy_derivative(head_values(node->fathers),targets);
    _accumulate_first_gradient(node, gradiente);
}

/*
################################################################
# GRADIENTI DEI PARAMETRI                                      #
################################################################
*/

af_array weight_gradient(af_array gradiente, node* input){
    af_array valore_input = 0, risultato = 0;
    af_dtype tipo;
    af_get_type(&tipo, gradiente);
    af_cast(&valore_input, input->valore, tipo);

    // Y = X * W: grad(W) =  H^T * grad(Y) .
    af_matmul(&risultato, valore_input, gradiente, AF_MAT_TRANS, AF_MAT_NONE);
    
    af_release_array(valore_input);
    return risultato;
}

af_array input_gradient(af_array gradiente, node* weight){
    af_array valore_weight = 0, risultato = 0;
    af_dtype tipo;
    af_get_type(&tipo, gradiente);
    af_cast(&valore_weight, weight->valore, tipo);

    // Y = X * W: grad(X) = grad(Y)*W^T.
    af_matmul(&risultato, gradiente, valore_weight, AF_MAT_NONE, AF_MAT_TRANS);
    
    af_release_array(valore_weight);
    return risultato;
}

void bias_gradient(node* pre_node, node* node){
    af_array gradiente_bias = 0;
    af_sum(&gradiente_bias, pre_node->gradiente_input_1, 0);
    _accumulate_first_gradient(node, gradiente_bias);
}

/*
################################################################
# HELPER INTERNI                                               #
################################################################
*/



static void _weight_node_gradient(node* pre_node, node* cur_node){
    af_array gradiente = 0;
    if(af_retain_array(&gradiente, pre_node->gradiente_input_2) != AF_SUCCESS) return;
    _accumulate_first_gradient(cur_node, gradiente);
}

static void _input_node_gradient(node* pre_node, node* cur_node){
    af_array gradiente = 0;
    if(af_retain_array(&gradiente, pre_node->gradiente_input_1) != AF_SUCCESS) return;
    _accumulate_first_gradient(cur_node, gradiente);
}

static void _accumulate_gradient_slot(node* node, af_array* slot, af_array gradiente){
    if(*slot != NULL && node->childs != NULL && node->childs->length > 1){
        af_array somma = 0;
        af_add(&somma, *slot, gradiente, false);
        af_release_array(*slot);
        af_release_array(gradiente);
        *slot = somma;
    }else{
        if(*slot != NULL) af_release_array(*slot);
        *slot = gradiente;
    }
}

static void _accumulate_first_gradient(node* node, af_array gradiente){
    _accumulate_gradient_slot(node, &node->gradiente_input_1, gradiente);
}

static void _accumulate_second_gradient(node* node, af_array gradiente){
    _accumulate_gradient_slot(node, &node->gradiente_input_2, gradiente);
}

static af_array _softmax_gradient_helper(af_array predizioni, af_array gradiente_loss){
    af_array derivata = softmax_derivative(predizioni);
    af_array convertita = 0, derivate_batch = 0, gradiente_batch = 0;
    af_array prodotto = 0, risultato = 0;
    af_dtype tipo;
    af_get_type(&tipo, gradiente_loss);
    af_cast(&convertita, derivata, tipo);

    // [campioni, i, j] -> [i, j, campioni].
    af_reorder(&derivate_batch, convertita, 1, 2, 0, 3);
    // [campioni, i] -> [1, i, campioni].
    af_reorder(&gradiente_batch, gradiente_loss, 2, 1, 0, 3);
    af_matmul(&prodotto, gradiente_batch, derivate_batch, AF_MAT_NONE, AF_MAT_NONE);
    // [1, j, campioni] -> [campioni, j].
    af_reorder(&risultato, prodotto, 2, 1, 0, 3);

    af_release_array(derivata);
    af_release_array(convertita);
    af_release_array(derivate_batch);
    af_release_array(gradiente_batch);
    af_release_array(prodotto);
    return risultato;
}
