#include "Transformer.h"
#include <math.h>

/*
################################################################
# PULIZIA DEL GRAFO                                            #
################################################################
*/

// I nodi iniziali di entrambi i grafi vanno conservati durante la pulizia.
static void _clear_transformer(transformer* model){
    vector* nodi = create_vector(model->attention->length + model->mlp->length + model->layer_norm->length + model->output_projection->length);
    for(int i = 0; i < model->attention->length; i++)
        add_node(nodi, get_index(model->attention, i));
    for(int i = 0; i < model->mlp->length; i++)
        add_node(nodi, get_index(model->mlp, i));
    for(int i = 0; i < model->layer_norm->length; i++)
        add_node(nodi, get_index(model->layer_norm, i));
    for(int i = 0; i < model->output_projection->length; i++)
        add_node(nodi, get_index(model->output_projection, i));
    clear_graph(nodi);
    free(nodi->nodes);
    free(nodi);
}

/*
################################################################
# INIZIALIZZAZIONE                                             #
################################################################
*/

transformer* init_transformer_graph(af_array input, const int hidden_layers[], int n_hidden, int n_outputs){
    dim_t tokens, d_model, dim2, dim3;

    // Dimensioni dell'input: [token, d_model].
    af_get_dims(&tokens, &d_model, &dim2, &dim3, input);

    transformer* model = malloc(sizeof *model);

    int* layers = malloc(((size_t)n_hidden + 2) * sizeof *layers);

    // attention: [W_q, W_k, W_v, input, sqrt(d_model)].
    model->attention = create_vector(5);
    for(int i = 0; i < 3; i++)
        add_node(model->attention, create_val(init_weights(d_model, d_model), TYPE_WEIGHT));

    // Il modello conserva il proprio handle dell'input.
    af_array input_retenuto = NULL;
    af_retain_array(&input_retenuto, input);
    add_node(model->attention, create_val(input_retenuto, TYPE_INPUT));

    // Fattore sqrt(d_model) per scalare i punteggi dell'attenzione.
    af_array scala = NULL;
    dim_t dimensione = 1;
    af_constant(&scala, sqrt((double)d_model), 1, &dimensione, f64);
    add_node(model->attention, create_val(scala, TYPE_VAL));

    // Un parametro gamma per ciascuna RMSNorm, inizializzato a 1.
    model->layer_norm = create_vector(2);
    dim_t dims_gamma[] = {1, d_model};
    for(int i = 0; i < 2; i++){
        af_array gamma = NULL;
        af_constant(&gamma, 1.0, 2, dims_gamma, f64);
        add_node(model->layer_norm, create_val(gamma, TYPE_BIAS));
    }

    // Proiezione finale da d_model al numero di uscite richiesto.
    //logits = norm_mlp × W_out + b_out
    model->output_projection = create_vector(2);
    add_node(model->output_projection, create_val(init_weights(d_model, n_outputs), TYPE_WEIGHT));

    af_array bias = NULL;
    dim_t dims_bias[] = {1, n_outputs};
    af_constant(&bias, 0.0, 2, dims_bias, f64);
    add_node(model->output_projection, create_val(bias, TYPE_BIAS));

    // layers: [d_model, layer nascosti..., d_model].
    layers[0] = (int)d_model;
    for(int i = 0; i < n_hidden; i++) layers[i + 1] = hidden_layers[i];
    layers[n_hidden + 1] = (int)d_model;


    // init_graph legge la dimensione iniziale in layers[-1]; 
    model->mlp = init_graph(&layers[1], n_hidden + 1, NULL);
    free(layers);
    return model;
}

/*
################################################################
# FORWARD                                                      #
################################################################
*/

node* forward_transformer(transformer* model){
    _clear_transformer(model);
    node* input = get_index(model->attention, 3);

    //Q,K,V
    node* q = add_op(input, get_index(model->attention, 0), NULL, OP_MATMUL);
    node* k = add_op(input, get_index(model->attention, 1), NULL, OP_MATMUL);
    node* v = add_op(input, get_index(model->attention, 2), NULL, OP_MATMUL);
    node* k_trasposta = add_op(k, NULL, NULL, OP_TRANSPOSE);

    //Attenzione
    node* punteggi = add_op(q, k_trasposta, NULL, OP_MATMUL);
    node* scalati = add_op(punteggi, get_index(model->attention, 4), NULL, OP_DIV);
    node* probabilita = add_op(scalati, NULL, NULL, OP_SOFTMAX);
    node* attenzione = add_op(probabilita, v, NULL, OP_MATMUL);

    //post-norm att
    node* residuo_att = add_op(input, attenzione, NULL, OP_SUM);
    node* norm_att = add_op(residuo_att, get_index(model->layer_norm, 0), NULL, OP_RMSNORM);

    node* input_mlp = find_by_type(model->mlp, TYPE_INPUT);
    if(input_mlp->valore != NULL) af_release_array(input_mlp->valore);
    af_retain_array(&input_mlp->valore, norm_att->valore);
    node* output = forward_mlp(model->mlp, RELU, RELU);

    // Collega i grafi del mlp e del transformer per la backporp dopo la pulizia eseguita da forward_mlp.
    add_child(norm_att, input_mlp);

    //post-norm MLP
    node* residuo_mlp = add_op(norm_att, output, NULL, OP_SUM);
    node* norm_mlp = add_op(residuo_mlp, get_index(model->layer_norm, 1), NULL, OP_RMSNORM);

    // Proiezione finale e distribuzione sulle classi.
    //logits = norm_mlp × W_out + b_out
    //output = softmax(logits)
    node* logits = add_op(norm_mlp, get_index(model->output_projection, 0), NULL, OP_MATMUL);
    logits = add_op(logits, get_index(model->output_projection, 1), NULL, OP_SUM);
    return add_op(logits, NULL, NULL, OP_SOFTMAX);
}

/*
################################################################
# TRAINING                                                     #
################################################################
*/

void train_transformer(loss_fun loss, af_array target, transformer* model){

    op op = 0;
    if(loss == CROSS_ENTROPY) op = OP_CROSS_ENTROPY;

    node* output = forward_transformer(model);

    node* node_loss = add_op(output, NULL, target, op);

    node* nodi[] = {node_loss};
    vector leafs = {.nodes = nodi, .size = 1, .length = 1};

    backwards(&leafs, target);
    update_weights_transformer(model);

}

void train_loop_transformer(loss_fun loss, const af_array inputs[], const af_array targets[],int n_sequences, transformer* model, int epochs){
  
    node* input = get_index(model->attention, 3);
    
    af_array originale = NULL;
    af_retain_array(&originale, input->valore);

    for(int epoch = 0; epoch < epochs; epoch++){
        for(int i = 0; i < n_sequences; i++){
            af_array prossimo = NULL;
            af_retain_array(&prossimo, inputs[i]);
            af_release_array(input->valore);
            input->valore = prossimo;
            train_transformer(loss, targets[i], model);
        }
    }
    _clear_transformer(model);
    af_release_array(input->valore);
    input->valore = originale;
}

/*
################################################################
# AGGIORNAMENTO PESI                                           #
################################################################
*/

void update_weights_transformer(transformer* model){
    _update_weights_transformer_helper(model->mlp);
    _update_weights_transformer_helper(model->attention);
    _update_weights_transformer_helper(model->layer_norm);
    _update_weights_transformer_helper(model->output_projection);
}

void _update_weights_transformer_helper(vector* graph){
    for(int i = 0; i < graph->length; i++){
        node* current = graph->nodes[i];
        if(current->tipo == TYPE_WEIGHT || current->tipo == TYPE_BIAS){
            sgd(&current->valore, current->gradiente_input_1, 0.01);
        }
    }
}

/*
################################################################
# RILASCIO DELLA MEMORIA                                       #
################################################################
*/

void free_transformer(transformer* model){
    _clear_transformer(model);
    free_graph(model->mlp);
    free_graph(model->attention);
    free_graph(model->layer_norm);
    free_graph(model->output_projection);
    free(model);
}
