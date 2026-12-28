#ifndef BACK_PROPAGATION_HEADER
    #define BACK_PROPAGATION_HEADER 0
    #include "../general.h"
    #include "../activation_functions/activation_function.h"
    #include "../loss/loss.h"
    #include "../container/graph.h"
    #include "../container/vector.h"

    void backwards(vector* leafs, af_array targets);
    void backwards_helper(node* cur_node, node* pre_node, af_array targets);

    void matmul_gradient(node* pre_node, node* node);
    void sum_gradient(node* pre_node, node* node);
    void div_gradient(node* pre_node, node* node);
    void transpose_gradient(node* pre_node, node* node);
    void activation_fun_gradient(node* pre_node, node* node,af_array (*fun)(af_array));
    void softmax_gradient(node* pre_node, node* node);
    void cross_entropy_gradient(node* node, af_array targets);

    af_array matmul_right_gradient(af_array gradiente, node* left_node);
    af_array matmul_left_gradient(af_array gradiente, node* right_node);
    af_array div_left_gradient(af_array gradiente, node* right_node);
    af_array div_right_gradient(af_array gradiente, node* left_node, node* right_node);
    void bias_gradient(node* pre_node, node* node);

#endif
