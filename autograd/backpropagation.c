#include "backpropagation.h"

/*
################################################################
# DICHIARAZIONI DEGLI HELPER                                   #
################################################################
*/

static void _weight_node_gradient(node* cur_node);
static void _input_node_gradient(node* cur_node);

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

    // x: valori ricevuti dalla RMSNorm
    // g: gradiente che arriva dal nodo successivo
    af_array x = head_values(cur_node->fathers);
    af_array g = sum_child_gradients(cur_node);

    af_dtype tipo;
    af_get_type(&tipo, g);

    af_array x_convertito = NULL;
    af_array quadrati = NULL, media_quadrati = NULL;
    af_array epsilon = NULL, somma = NULL, r = NULL;
    af_array gx = NULL, media_gx = NULL;
    af_array r_quadrato = NULL, r_cubo = NULL;
    af_array primo_termine = NULL, secondo_termine = NULL;
    af_array prodotto = NULL, risultato = NULL;

    dim_t dimensione = 1;

    af_cast(&x_convertito, x, tipo);

    af_mul(&quadrati, x_convertito, x_convertito, false);
    af_mean(&media_quadrati, quadrati, 1);
    af_constant(&epsilon, 1e-5, 1, &dimensione, tipo);
    af_add(&somma, media_quadrati, epsilon, true);
    af_sqrt(&r, somma);

    af_mul(&gx, g, x_convertito, false);
    af_mean(&media_gx, gx, 1);

    af_div(&primo_termine, g, r, true);

    af_mul(&r_quadrato, r, r, false);
    af_mul(&r_cubo, r_quadrato, r, false);
    af_mul(&prodotto, x_convertito, media_gx, true);
    af_div(&secondo_termine, prodotto, r_cubo, true);

    // gradiente_x = primo termine - secondo termine.
    af_sub(&risultato, primo_termine, secondo_termine, false);

    cur_node->gradiente_input_1 = risultato;

    af_release_array(x_convertito);
    af_release_array(g);
    af_release_array(quadrati);
    af_release_array(media_quadrati);
    af_release_array(epsilon);
    af_release_array(somma);
    af_release_array(r);
    af_release_array(gx);
    af_release_array(media_gx);
    af_release_array(r_quadrato);
    af_release_array(r_cubo);
    af_release_array(primo_termine);
    af_release_array(prodotto);
    af_release_array(secondo_termine);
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
    af_array gradiente = softmax_derivative(cur_node->valore, gradeinte_child);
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
