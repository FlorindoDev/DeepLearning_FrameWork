#ifndef GRAPH_HEADER
    #define GRAPH_HEADER 0
    #include "../general.h"
    #include "../activation_functions/activation_function.h"
    #include "../loss/loss.h"
    #include "../normalization/norm.h"
    
    typedef struct vector vector;

    typedef enum op{
        OP_SUM,
        OP_MATMUL,
        OP_RELU,
        OP_SOFTMAX,
        OP_CROSS_ENTROPY,
        OP_DIV,
        OP_TRANSPOSE,
        OP_RMSNORM,
        OP_MUL,
        OP_NULL
    }op;

    typedef enum node_type{
        TYPE_OP,
        TYPE_WEIGHT,
        TYPE_BIAS,
        TYPE_INPUT,
        TYPE_VAL
    } node_type;

    typedef struct node node;

    struct node{
        af_array valore;
        af_array gradiente_input_1;
        af_array gradiente_input_2;
        op operazione;
        node_type tipo;
        vector* childs;
        vector* fathers;
        int gradients_to_be_received;
        int in_queue;
    };

    // init He
    af_array init_weights(dim_t righe, dim_t colonne);

    node* alloc_node(node_type);
    void init_node(node* nodo, af_array valore, af_array gradiente_input_1, af_array gradiente_input_2, op operazione, node_type tipo, vector* childs, vector* fathers);

    node* create_val(af_array,node_type);
    void add_child(node*,node*);
    void decrement_gradients_to_be_received(vector* nodes);
    int get_gradient(node* pre_node, node* cur_node, af_array* gradiente);
    vector* find_leaf(vector* nodes, vector* leaf);

    node* add_op(node* left_node,node* right_node,af_array target,op);
    node* add_matmul(node*,node*,op);
    node* add_mul(node*,node*,op);
    node* add_sum(node*,node*,op);
    node* add_div(node*,node*,op);
    node* add_transpose(node*,op);
    node* add_rms_norm(node*,node*,op);
    node* add_activation(node*,af_array (*fun)(af_array),op);
    node* add_softmax(node*,op);
    node* add_loss(node*,af_array,af_array (*fun)(af_array,af_array),op);



    
    


#endif
