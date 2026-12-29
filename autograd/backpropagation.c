#include "backpropagation.h"

/*
################################################################
# DICHIARAZIONI DEGLI HELPER                                   #
################################################################
*/

static void _weight_node_gradient(node* cur_node);
static void _input_node_gradient(node* cur_node);
static af_array _softmax_gradient_helper(af_array predizioni, af_array gradiente_loss);

/*
################################################################
# VISITA DEL GRAFO                                             #
################################################################
*/

void backwards(vector* queue, af_array targets){

    vector* iniziale = queue;

    //init queue allocata con malloc(per evitare problemi con queue non allocare con malloc)
    queue = create_vector(iniziale->length > 0 ? iniziale->length : 1);
    for(int i = 0; i < iniziale->length; i++){
        add_node(queue, get_index(iniziale, i));
    }
    vector* visitati = create_vector(1);

    quicksort(queue, 0, queue->length - 1);

    while(queue->length > 0){

        node* cur_node = head(queue);

        if(visitati->length == visitati->size)
            visitati = resize_vector(visitati);
        add_node(visitati, cur_node);


        backwards_helper(cur_node, targets);


        if(cur_node->fathers != NULL){
            decrement_gradients_to_be_received(cur_node->fathers);

            while((queue->size - queue->length) <= cur_node->fathers->length){
                queue = resize_vector(queue);
            }
            for (int i = 0; i < cur_node->fathers->length; i++){
                node* father = get_index(cur_node->fathers,i);
                if(!father->in_queue){
                    add_node(queue,get_index(cur_node->fathers,i));
                    father->in_queue = 1;
                }
            }
            pop_head(queue);
            quicksort(queue, 0, queue->length - 1);
        }else{
            pop_head(queue);
        }


    }

    for(int i = 0; i < visitati->length; i++){
        get_index(visitati, i)->in_queue = 0;
        get_index(visitati, i)->gradients_to_be_received = 0;
    }

    free(visitati->nodes);
    free(visitati);
    free(queue->nodes);
    free(queue);
}

void backwards_helper(node* cur_node, af_array targets){

    if(cur_node->tipo == TYPE_WEIGHT){
        _weight_node_gradient(cur_node);
    }else if(cur_node->tipo == TYPE_BIAS){
        bias_gradient(cur_node);
    }else if(cur_node->tipo == TYPE_INPUT){
        _input_node_gradient(cur_node);
    }

    switch (cur_node->operazione){
    case OP_MATMUL:
        matmul_gradient(cur_node);
        break;
    case OP_MUL:
        mul_gradient(cur_node);
        break;
    case OP_SUM:
        sum_gradient(cur_node);
        break;
    case OP_DIV:
        div_gradient(cur_node);
        break;
    case OP_TRANSPOSE:
        transpose_gradient(cur_node);
        break;
    case OP_RMSNORM:
        rms_norm_gradient(cur_node);
        break;
    case OP_RELU:
        activation_fun_gradient(cur_node,relu_derivative);
        break;
    case OP_SOFTMAX:
        softmax_gradient(cur_node);
        break;
    case OP_CROSS_ENTROPY:
        cross_entropy_gradient(cur_node, targets);
        break;
    case OP_NULL:
        break;

    }



    return;

}

/*
################################################################
# GRADIENTI DELLE OPERAZIONI                                   #
################################################################
*/

af_array sum_child_gradients(node* cur_node){
    af_array totale = 0;
    if(cur_node->childs == NULL) return NULL;

    for(int i = 0; i < cur_node->childs->length; i++){

        node* figlio = get_index(cur_node->childs, i);

        af_array contributo = 0;
        if(!get_gradient(figlio, cur_node, &contributo)) continue;

        /*
        Se il nodo e' entrambi i padri
        X ──┐
            ├──→ Y = X / X
        X ──┘
        */
        for(int j = 0; j < i; j++){
            if(get_index(cur_node->childs, j) == figlio){
                contributo = figlio->gradiente_input_2 != NULL ? figlio->gradiente_input_2 : figlio->gradiente_input_1;
                break;
            }
        }

        if(totale == NULL){
            af_retain_array(&totale, contributo);
        }else{
            af_array somma = 0;
            af_add(&somma, totale, contributo, false);
            af_release_array(totale);
            totale = somma;
        }
    }
    return totale;
}

void matmul_gradient(node* cur_node){

    struct node* left_node = get_index(cur_node->fathers, 0);
    struct node* right_node = get_index(cur_node->fathers, 1);

    af_array gradiente =  sum_child_gradients(cur_node);


    af_array gradiente_left = matmul_left_gradient(gradiente, right_node);
    af_array gradiente_right = matmul_right_gradient(gradiente, left_node);

    cur_node->gradiente_input_1 = gradiente_left;
    cur_node->gradiente_input_2 = gradiente_right;

    af_release_array(gradiente);
}

void mul_gradient(node* cur_node){

    struct node* left_node = get_index(cur_node->fathers, 0);
    struct node* right_node = get_index(cur_node->fathers, 1);

    af_array gradiente =  sum_child_gradients(cur_node);

    af_array gradiente_left = 0, gradiente_right = 0;
    af_mul(&gradiente_left, gradiente, right_node->valore, false);
    af_mul(&gradiente_right, gradiente, left_node->valore, false);

    cur_node->gradiente_input_1 = gradiente_left;
    cur_node->gradiente_input_2 = gradiente_right;

    af_release_array(gradiente);
}

void div_gradient(node* cur_node){

    struct node* left_node = get_index(cur_node->fathers, 0);
    struct node* right_node = get_index(cur_node->fathers, 1);

    af_array gradiente =  sum_child_gradients(cur_node);

   
    af_array gradiente_left = div_left_gradient(gradiente, right_node);
    af_array gradiente_right = div_right_gradient(gradiente, left_node, right_node);

    cur_node->gradiente_input_1 = gradiente_left;
    cur_node->gradiente_input_2 = gradiente_right;

    af_release_array(gradiente);
}

void transpose_gradient(node* cur_node){

    af_array gradiente =  sum_child_gradients(cur_node);

    af_array trasposto = 0;
    if(af_transpose(&trasposto, gradiente, false) != AF_SUCCESS) return;
    cur_node->gradiente_input_1 = trasposto;

    af_release_array(gradiente);
}

void sum_gradient(node* cur_node){
    cur_node->gradiente_input_1 = sum_child_gradients(cur_node);
}

void rms_norm_gradient(node* cur_node){

    af_array gradiente =  sum_child_gradients(cur_node);

    af_array jacobiana = rms_norm_derivative(head_values(cur_node->fathers));
    af_array convertita = 0, jacobiana_batch = 0, gradiente_batch = 0;
    af_array prodotto = 0, risultato = 0;
    af_dtype tipo;
    af_get_type(&tipo, gradiente);
    af_cast(&convertita, jacobiana, tipo);
    af_reorder(&jacobiana_batch, convertita, 1, 2, 0, 3);
    af_reorder(&gradiente_batch, gradiente, 2, 1, 0, 3);
    af_matmul(&prodotto, gradiente_batch, jacobiana_batch, AF_MAT_NONE, AF_MAT_NONE);
    af_reorder(&risultato, prodotto, 2, 1, 0, 3);

    af_release_array(jacobiana);
    af_release_array(convertita);
    af_release_array(jacobiana_batch);
    af_release_array(gradiente_batch);
    af_release_array(prodotto);
    af_release_array(gradiente);
    cur_node->gradiente_input_1 = risultato;

}

void activation_fun_gradient(node* cur_node,af_array (*fun)(af_array)){

    af_array accumulate_grad = sum_child_gradients(cur_node);
    af_array jacobiana_fun = fun(head_values(cur_node->fathers));
    af_array gradiente_fun = 0;
    af_mul(&gradiente_fun, accumulate_grad, jacobiana_fun, false);
    af_release_array(jacobiana_fun);
    af_release_array(accumulate_grad);

    cur_node->gradiente_input_1 = gradiente_fun;

}

void softmax_gradient(node* cur_node){
    af_array gradeinte_child = sum_child_gradients(cur_node);
    af_array gradiente = _softmax_gradient_helper(cur_node->valore, gradeinte_child);
    af_release_array(gradeinte_child);
    cur_node->gradiente_input_1 = gradiente;
}

void cross_entropy_gradient(node* cur_node, af_array targets){
    af_array gradiente = cross_entropy_derivative(head_values(cur_node->fathers),targets);
    cur_node->gradiente_input_1 = gradiente;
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

void bias_gradient(node* cur_node){
    af_array gradiente_bias = 0;
    af_array gradiente = sum_child_gradients(cur_node);
    af_sum(&gradiente_bias, gradiente, 0);
    af_release_array(gradiente);
    cur_node->gradiente_input_1 = gradiente_bias;
}

/*
################################################################
# HELPER INTERNI                                               #
################################################################
*/


static void _weight_node_gradient(node* cur_node){
    cur_node->gradiente_input_1 = sum_child_gradients(cur_node);
}

static void _input_node_gradient(node* cur_node){
    cur_node->gradiente_input_1 = sum_child_gradients(cur_node);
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
