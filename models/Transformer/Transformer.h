#ifndef TRANSFORMER_HEADER
#define TRANSFORMER_HEADER

#include "../MLP/MLP.h"
#include "../../general.h"
#include "../../optimizers/optimizer.h"

typedef struct transformer{
    vector* attention;
    vector* mlp;
    vector* layer_norm;
    vector* output_projection;
} transformer;

// Input [token, d_model]; la MLP va da d_model ai layer nascosti e torna a d_model.
// L'output ha n_outputs colonne. Il modello conserva il proprio handle dell'input.
transformer* init_transformer_graph(af_array input, const int hidden_layers[], int n_hidden, int n_outputs);

// L'output resta valido fino al prossimo forward, train o free del Transformer.
node* forward_transformer(transformer* model);

// Esegue forward, cross entropy, backward e aggiornamento dei pesi di attenzione e MLP.
void train_transformer(loss_fun loss, af_array target, transformer* model);

// Ripete il training sulle sequenze e ripristina l'input iniziale del modello.
void train_loop_transformer(loss_fun loss, const af_array inputs[], const af_array targets[],
                            int n_sequences, transformer* model, int epochs);

// Libera il grafo collegato e l'intero modello, compreso il suo handle dell'input.
void free_transformer(transformer* model);

void update_weights_transformer(transformer* model);

void _update_weights_transformer_helper(vector* graph);

#endif
