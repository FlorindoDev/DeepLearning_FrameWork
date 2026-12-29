#include "test_common.h"
#include <stdio.h>

static void set_weights(vector* graph){
    const double weights[] = {0.1, 0.2, 0.3, 0.4};
    af_release_array(graph->nodes[0]->valore);
    graph->nodes[0]->valore = test_array(weights, 2, 2);
}

static void train_manually(vector* graph, af_array target){
    node* input_node = graph->nodes[graph->length - 1];
    af_array input = input_node->valore;
    for(int epoch = 0; epoch < 2; epoch++){
        for(int start = 0; start < 3; start += 2){
            int end = start + 1 < 3 ? start + 1 : 2;
            af_seq indices[] = {af_make_seq(start, end, 1), af_span};
            af_array xb = NULL, yb = NULL;
            test_assert(af_index(&xb, input, 2, indices) == AF_SUCCESS, "batch input");
            test_assert(af_index(&yb, target, 2, indices) == AF_SUCCESS, "batch target");
            input_node->valore = xb;
            train_mlp(CROSS_ENTROPY, yb, graph, RELU, SOFTMAX);
            input_node->valore = input;
            af_release_array(xb); af_release_array(yb);
        }
    }
}

void test_batches(void){
    test_begin("Training con mini-batch");
    int dimensions[] = {2, 2};
    const double x[] = {0.2, 0.5, 0.8, 0.8, 0.1, 0.4};
    const double y[] = {1, 0, 1, 0, 1, 0};
    af_array input = test_array(x, 3, 2), target = test_array(y, 3, 2);
    vector* loop = init_graph(&dimensions[1], 1, input);
    vector* manual = init_graph(&dimensions[1], 1, input);
    set_weights(loop); set_weights(manual);
    train_loop(CROSS_ENTROPY, target, loop, RELU, 2, 2);
    train_manually(manual, target);
    double expected_weights[4], expected_bias[2];
    test_assert(af_get_data_ptr(expected_weights, manual->nodes[0]->valore) == AF_SUCCESS, "pesi manuali");
    test_assert(af_get_data_ptr(expected_bias, manual->nodes[1]->valore) == AF_SUCCESS, "bias manuale");
    test_array_close(loop->nodes[0]->valore, expected_weights, 2, 2, "mini-batch: pesi");
    test_array_close(loop->nodes[1]->valore, expected_bias, 1, 2, "mini-batch: bias");
    test_array_close(loop->nodes[2]->valore, x, 3, 2, "mini-batch: input ripristinato");
    test_assert(loop->nodes[2]->childs == NULL, "mini-batch: operazioni liberate");
    test_micro("Mini-batch: operazioni temporanee liberate");
    test_pass("2 epoche, 3 esempi e batch da 2: confrontati pesi, bias e input.");

    test_begin("Training: zero epoche e batch completo");
    train_loop(CROSS_ENTROPY, target, loop, RELU, 0, 2);
    test_array_close(loop->nodes[0]->valore, expected_weights, 2, 2, "zero epoche");

    // Un batch più grande del dataset equivale a una chiamata a train_mlp.
    train_loop(CROSS_ENTROPY, target, loop, RELU, 1, 10);
    train_mlp(CROSS_ENTROPY, target, manual, RELU, SOFTMAX);
    test_assert(af_get_data_ptr(expected_weights, manual->nodes[0]->valore) == AF_SUCCESS, "pesi batch completo");
    test_array_close(loop->nodes[0]->valore, expected_weights, 2, 2, "batch più grande del dataset");
    free_graph(loop); free_graph(manual);
    af_release_array(input); af_release_array(target);
    test_pass("Nessun aggiornamento con zero epoche; batch grande come train singolo.");
}
