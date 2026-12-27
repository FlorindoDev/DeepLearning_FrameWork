#ifndef MLP_HEADER
    #define MLP_HEADER 0
    #include "../../general.h"
    #include "../../Container/graph.h"
    #include "../../autograd/backpropagation.h"

    // layers[-1] e la dimensione dell'input; layers[0..n-1] sono i livelli.
    // return: [weight,bias,weight,bias,...,input]
    vector* init_graph(int layers[], int n, af_array input);


    // L'output resta valido fino al prossimo forward, clear_mlp o free_mlp.
    node* forward(vector* graph, activation_fun);

    // Per la catena creata da forward: libera operazioni e gradienti, conserva pesi, bias e input.
    void _clear_mlp(vector* graph);

    // Libera l'intera MLP, compreso il suo handle dell'input.
    void _free_mlp(vector* graph);

    void _update_weights(vector* graph);

    void train(loss_fun loss ,af_array target, vector* graph, activation_fun activation);
 

#endif
