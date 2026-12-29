#ifndef BACK_PROPAGATION_HEADER
    #define BACK_PROPAGATION_HEADER 0
    #include "../general.h"
    #include "../activation_functions/activation_function.h"
    #include "../loss/loss.h"
    #include "../normalization/norm.h"
    #include "../container/graph.h"
    #include "../container/vector.h"

    /* input:
        - `queue` al inzio sono tutte le  foglie
        - `target` la risposta coretta serva per la loss
    */
    void backwards(vector* queue, af_array targets);
    void backwards_helper(node* cur_node, af_array targets);
    void matmul_gradient(node* cur_node);
    void mul_gradient(node* cur_node);
    void sum_gradient(node* cur_node);
    void div_gradient(node* cur_node);
    void transpose_gradient(node* cur_node);
    void activation_fun_gradient(node* cur_node,af_array (*fun)(af_array));
    void softmax_gradient(node* cur_node);
    void cross_entropy_gradient(node* cur_node, af_array targets);
    void rms_norm_gradient(node* cur_node);
    void bias_gradient(node* cur_node);

    af_array matmul_right_gradient(af_array gradiente, node* left_node);
    af_array matmul_left_gradient(af_array gradiente, node* right_node);
    af_array div_left_gradient(af_array gradiente, node* right_node);
    af_array div_right_gradient(af_array gradiente, node* left_node, node* right_node);

    // Restituisce un array da rilasciare, oppure NULL se non ci sono contributi.
    af_array sum_child_gradients(node* cur_node);

#endif
