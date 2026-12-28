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

    case OP_DIV:
        div_gradient(pre_node, cur_node);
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

    case OP_TRANSPOSE:
        transpose_gradient(pre_node, cur_node);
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

    struct node* left_node = get_index(node->fathers, 0);
    struct node* right_node = get_index(node->fathers, 1);

    af_array gradiente;
    if(get_index(pre_node->fathers, 0) == node)
        gradiente = pre_node->gradiente_input_1;
    else if(get_index(pre_node->fathers, 1) == node)
        gradiente = pre_node->gradiente_input_2;
    else return;

    af_array gradiente_left = matmul_left_gradient(gradiente, right_node);
    af_array gradiente_right = matmul_right_gradient(gradiente, left_node);

    if(gradiente_left != NULL) _accumulate_first_gradient(node, gradiente_left);
    if(gradiente_right != NULL) _accumulate_second_gradient(node, gradiente_right);
}

void div_gradient(node* pre_node, node* node){

    struct node* left_node = get_index(node->fathers, 0);
    struct node* right_node = get_index(node->fathers, 1);

    af_array gradiente;
    if(get_index(pre_node->fathers, 0) == node)
        gradiente = pre_node->gradiente_input_1;
    else if(get_index(pre_node->fathers, 1) == node)
        gradiente = pre_node->gradiente_input_2;
    else return;
   
    af_array gradiente_left = div_left_gradient(gradiente, right_node);
    af_array gradiente_right = div_right_gradient(gradiente, left_node, right_node);

    if(gradiente_left != NULL) _accumulate_first_gradient(node, gradiente_left);
    if(gradiente_right != NULL) _accumulate_second_gradient(node, gradiente_right);

}

void transpose_gradient(node* pre_node, node* node){
    af_array gradiente;
    if(get_index(pre_node->fathers, 0) == node)
        gradiente = pre_node->gradiente_input_1;
    else if(get_index(pre_node->fathers, 1) == node)
        gradiente = pre_node->gradiente_input_2;
    else return;

    af_array trasposto = 0;
    if(af_transpose(&trasposto, gradiente, false) != AF_SUCCESS) return;
    _accumulate_first_gradient(node, trasposto);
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

af_array div_left_gradient(af_array gradiente, node* right_node){
    af_array risultato = 0;
    
    // Y = A / B: grad(A) = grad(Y) / B.
    af_div(&risultato, gradiente, right_node->valore, true);
    return risultato;
}

af_array div_right_gradient(af_array gradiente, node* left_node, node* right_node){
    af_array quadrato = 0, rapporto = 0, prodotto = 0, meno_uno = 0, risultato = 0;
    af_dtype tipo;
    dim_t dimensione = 1;

    // Y = A / B: grad(B) = -grad(Y) * A / B^2.
    af_mul(&quadrato, right_node->valore, right_node->valore, true);
    af_div(&rapporto, left_node->valore, quadrato, true);
    af_mul(&prodotto, gradiente, rapporto, true);
    af_get_type(&tipo, prodotto);
    af_constant(&meno_uno, -1.0, 1, &dimensione, tipo);
    af_mul(&risultato, prodotto, meno_uno, true);

    af_release_array(quadrato);
    af_release_array(rapporto);
    af_release_array(prodotto);
    af_release_array(meno_uno);
    return risultato;
}

af_array matmul_right_gradient(af_array gradiente, node* left_node){
    af_array valore_left = 0, risultato = 0;
    af_dtype tipo;
    af_get_type(&tipo, gradiente);
    af_cast(&valore_left, left_node->valore, tipo);

    // Y = X * W: grad(W) =  H^T * grad(Y) .
    af_matmul(&risultato, valore_left, gradiente, AF_MAT_TRANS, AF_MAT_NONE);
    
    af_release_array(valore_left);
    return risultato;
}

af_array matmul_left_gradient(af_array gradiente, node* right_node){
    af_array valore_right = 0, risultato = 0;
    af_dtype tipo;
    af_get_type(&tipo, gradiente);
    af_cast(&valore_right, right_node->valore, tipo);

    // Y = X * W: grad(X) = grad(Y)*W^T.
    af_matmul(&risultato, gradiente, valore_right, AF_MAT_NONE, AF_MAT_TRANS);
    
    af_release_array(valore_right);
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
