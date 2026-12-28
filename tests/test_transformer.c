#include "test_common.h"
#include "../models/Transformer/Transformer.h"
#include <math.h>
#include <stdio.h>

static void set_matrix(node* nodo, const double* values, dim_t rows, dim_t cols){
    if(nodo->valore != NULL) af_release_array(nodo->valore);
    nodo->valore = test_array(values, rows, cols);
}

static double transformer_loss(transformer* model, af_array target){
    node* output = forward_transformer(model);
    af_array retained = NULL;
    test_assert(af_retain_array(&retained, output->valore) == AF_SUCCESS, "input softmax Transformer");
    af_array probabilities = softmax(retained, 1);
    af_array loss = cross_entropy(probabilities, target);
    double value = 0;
    test_assert(af_get_scalar(&value, loss) == AF_SUCCESS, "loss Transformer");
    af_release_array(loss);
    af_release_array(probabilities);
    return value;
}

static node* parent_with_op(node* nodo, int index, op operation){
    test_assert(nodo != NULL && nodo->fathers != NULL && index < nodo->fathers->length,
                "padre del grafo Transformer");
    node* parent = get_index(nodo->fathers, index);
    test_assert(parent != NULL && parent->operazione == operation, "operazione del grafo Transformer");
    return parent;
}

void test_transformer_graph(void){
    test_begin("Transformer: struttura e forward");
    const double x[] = {0.8, 0.3, 0.2, 0.7};
    const double wq[] = {0.7, 0.2, 0.1, 0.6};
    const double wk[] = {0.4, 0.3, 0.2, 0.8};
    const double wv[] = {0.9, 0.1, 0.3, 0.7};
    const double wm[] = {0.8, 0.2, 0.1, 0.7};
    const double bias[] = {0.2, 0.1};
    const double labels[] = {1, 0, 0, 1};
    double q[4] = {0}, k[4] = {0}, v[4] = {0};
    double scores[4] = {0}, probabilities[4], attention[4] = {0}, expected[4] = {0};
    af_array input = test_array(x, 2, 2), target = test_array(labels, 2, 2);
    transformer* model = init_transformer_graph(input, NULL, 0);
    set_matrix(get_index(model->attention, 0), wq, 2, 2);
    set_matrix(get_index(model->attention, 1), wk, 2, 2);
    set_matrix(get_index(model->attention, 2), wv, 2, 2);
    set_matrix(get_index(model->mlp, 0), wm, 2, 2);
    set_matrix(get_index(model->mlp, 1), bias, 1, 2);

    node* output = forward_transformer(model);
    test_assert(output->operazione == OP_RELU, "uscita ReLU Transformer");
    node* sum = parent_with_op(output, 0, OP_SUM);
    node* mlp_product = parent_with_op(sum, 0, OP_MATMUL);
    node* input_mlp = parent_with_op(mlp_product, 0, OP_NULL);
    test_assert(input_mlp == find_by_type(model->mlp, TYPE_INPUT), "input della MLP");
    node* attention_node = parent_with_op(input_mlp, 0, OP_MATMUL);
    node* attention_softmax = parent_with_op(attention_node, 0, OP_SOFTMAX);
    node* v_node = parent_with_op(attention_node, 1, OP_MATMUL);
    node* division = parent_with_op(attention_softmax, 0, OP_DIV);
    node* matmul_scores = parent_with_op(division, 0, OP_MATMUL);
    node* q_node = parent_with_op(matmul_scores, 0, OP_MATMUL);
    node* k_transpose = parent_with_op(matmul_scores, 1, OP_TRANSPOSE);
    node* k_node = parent_with_op(k_transpose, 0, OP_MATMUL);
    node* model_input = get_index(model->attention, 3);
    test_assert(get_index(q_node->fathers, 0) == model_input &&
                get_index(k_node->fathers, 0) == model_input &&
                get_index(v_node->fathers, 0) == model_input, "input condiviso da Q, K e V");
    test_assert(get_index(q_node->fathers, 1) == get_index(model->attention, 0) &&
                get_index(k_node->fathers, 1) == get_index(model->attention, 1) &&
                get_index(v_node->fathers, 1) == get_index(model->attention, 2), "pesi Q, K e V");
    test_assert(get_index(division->fathers, 1) == get_index(model->attention, 4) &&
                get_index(mlp_product->fathers, 1) == get_index(model->mlp, 0) &&
                get_index(sum->fathers, 1) == get_index(model->mlp, 1), "scala e parametri MLP");
    test_micro("Ordine dei padri, input condiviso e collegamento attenzione-MLP");

    for(int col = 0; col < 2; col++) for(int row = 0; row < 2; row++) for(int j = 0; j < 2; j++){
        int i = row + 2*col;
        q[i] += x[row + 2*j] * wq[j + 2*col];
        k[i] += x[row + 2*j] * wk[j + 2*col];
        v[i] += x[row + 2*j] * wv[j + 2*col];
    }
    for(int col = 0; col < 2; col++) for(int row = 0; row < 2; row++) for(int j = 0; j < 2; j++)
        scores[row + 2*col] += q[row + 2*j] * k[col + 2*j] / sqrt(2.0);
    for(int row = 0; row < 2; row++){
        double p0 = exp(scores[row]), p1 = exp(scores[row + 2]);
        probabilities[row] = p0 / (p0 + p1);
        probabilities[row + 2] = p1 / (p0 + p1);
    }
    for(int col = 0; col < 2; col++) for(int row = 0; row < 2; row++) for(int j = 0; j < 2; j++)
        attention[row + 2*col] += probabilities[row + 2*j] * v[j + 2*col];
    for(int col = 0; col < 2; col++) for(int row = 0; row < 2; row++){
        int i = row + 2*col;
        expected[i] = bias[col];
        for(int j = 0; j < 2; j++) expected[i] += attention[row + 2*j] * wm[j + 2*col];
        if(expected[i] < 0) expected[i] = 0;
    }
    test_array_close(q_node->valore, q, 2, 2, "forward Transformer: Q");
    test_array_close(k_node->valore, k, 2, 2, "forward Transformer: K");
    test_array_close(v_node->valore, v, 2, 2, "forward Transformer: V");
    test_array_close(division->valore, scores, 2, 2, "forward Transformer: punteggi scalati");
    test_array_close(attention_softmax->valore, probabilities, 2, 2, "forward Transformer: probabilita attenzione");
    test_array_close(attention_node->valore, attention, 2, 2, "forward Transformer: attenzione");
    test_array_close(output->valore, expected, 2, 2, "forward Transformer: uscita MLP");

    double e0 = exp(expected[0]), e1 = exp(expected[2]);
    double e2 = exp(expected[1]), e3 = exp(expected[3]);
    double expected_loss = -(log(e0 / (e0 + e1)) + log(e3 / (e2 + e3))) / 2;
    node* output_probabilities = add_op(output, NULL, NULL, OP_SOFTMAX);
    node* loss = add_op(output_probabilities, NULL, target, OP_CROSS_ENTROPY);
    test_array_close(loss->valore, &expected_loss, 1, 1, "forward Transformer: loss");
    free_transformer(model);
    af_release_array(input);
    af_release_array(target);
    test_pass("Grafo e risultati confrontati con calcoli indipendenti in C.");
}

static void check_hidden_layer(void){
    double x[] = {0.8, 0.3, 0.2, 0.7};
    double attention_weights[] = {0.8, 0.1, 0.2, 0.7};
    double w1[] = {0.6, 0.2, 0.1, 0.5, 0.3, 0.4};
    double b1[] = {0.2, 0.1, 0.3};
    double w2[] = {0.4, 0.3, 0.2, 0.1, 0.5, 0.6};
    double b2[] = {0.2, 0.1};
    const double labels[] = {1, 0, 0, 1};
    int hidden[] = {3};
    af_array input = test_array(x, 2, 2), target = test_array(labels, 2, 2);
    transformer* model = init_transformer_graph(input, hidden, 1);
    for(int i = 0; i < 3; i++) set_matrix(get_index(model->attention, i), attention_weights, 2, 2);
    node* params[] = {get_index(model->mlp, 0), get_index(model->mlp, 1),
                      get_index(model->mlp, 2), get_index(model->mlp, 3)};
    double* values[] = {w1, b1, w2, b2};
    const char* names[] = {"peso nascosto", "bias nascosto", "peso uscita", "bias uscita"};
    int rows[] = {2, 1, 3, 1}, cols[] = {3, 3, 2, 2}, counts[] = {6, 3, 6, 2};
    double analytic[4][6] = {{0}}, numerical[4][6] = {{0}};
    for(int i = 0; i < 4; i++) set_matrix(params[i], values[i], rows[i], cols[i]);

    node* output = forward_transformer(model);
    node* probabilities = add_op(output, NULL, NULL, OP_SOFTMAX);
    node* loss = add_op(probabilities, NULL, target, OP_CROSS_ENTROPY);
    node* nodes[] = {loss};
    vector leafs = {.nodes = nodes, .size = 1, .length = 1};
    backwards(&leafs, target);
    for(int group = 0; group < 4; group++){
        dim_t d0, d1, d2, d3;
        af_array gradient = params[group]->gradiente_input_1;
        test_assert(gradient && af_get_dims(&d0, &d1, &d2, &d3, gradient) == AF_SUCCESS &&
                    d0 == rows[group] && d1 == cols[group] && d2 == 1 && d3 == 1, names[group]);
        test_assert(af_get_data_ptr(analytic[group], gradient) == AF_SUCCESS, names[group]);
    }

    const double epsilon = 1e-6;
    for(int group = 0; group < 4; group++){
        for(int i = 0; i < counts[group]; i++){
            values[group][i] += epsilon;
            set_matrix(params[group], values[group], rows[group], cols[group]);
            double plus = transformer_loss(model, target);
            values[group][i] -= 2 * epsilon;
            set_matrix(params[group], values[group], rows[group], cols[group]);
            double minus = transformer_loss(model, target);
            values[group][i] += epsilon;
            set_matrix(params[group], values[group], rows[group], cols[group]);
            numerical[group][i] = (plus - minus) / (2 * epsilon);
            char label[80];
            snprintf(label, sizeof label, "gradiente Transformer %s[%d]", names[group], i);
            test_close(analytic[group][i], numerical[group][i], 2e-6, label);
        }
        printf("    [OK] Gradiente %s: %d valori rispetto a differenze finite\n", names[group], counts[group]);
    }
    train_transformer(CROSS_ENTROPY, target, model);
    for(int group = 0; group < 4; group++){
        double expected[6];
        for(int i = 0; i < counts[group]; i++) expected[i] = values[group][i] - 0.01 * numerical[group][i];
        test_array_close(params[group]->valore, expected, rows[group], cols[group], names[group]);
    }
    free_transformer(model);
    af_release_array(input);
    af_release_array(target);
}

void test_transformer(void){
    test_begin("Transformer: gradienti e aggiornamento dei pesi");
    double x[] = {0.8, 0.3, 0.2, 0.7};
    double wq[] = {0.7, 0.2, 0.1, 0.6};
    double wk[] = {0.4, 0.3, 0.2, 0.8};
    double wv[] = {0.9, 0.1, 0.3, 0.7};
    double wm[] = {0.8, 0.2, 0.1, 0.7};
    double bias[] = {0.2, 0.1};
    const double labels[] = {1, 0, 0, 1};
    af_array input = test_array(x, 2, 2);
    af_array target = test_array(labels, 2, 2);
    transformer* model = init_transformer_graph(input, NULL, 0);
    node* params[] = {get_index(model->attention, 0), get_index(model->attention, 1),
                      get_index(model->attention, 2), get_index(model->mlp, 0),
                      get_index(model->mlp, 1), get_index(model->attention, 3)};
    double* values[] = {wq, wk, wv, wm, bias, x};
    const char* names[] = {"W_q", "W_k", "W_v", "peso MLP", "bias MLP", "input"};
    int rows[] = {2, 2, 2, 2, 1, 2};
    int counts[] = {4, 4, 4, 4, 2, 4};
    double analytic[6][4] = {{0}}, numerical[6][4] = {{0}};
    for(int group = 0; group < 5; group++) set_matrix(params[group], values[group], rows[group], 2);

    node* output = forward_transformer(model);
    node* input_mlp = find_by_type(model->mlp, TYPE_INPUT);
    test_assert(input_mlp->fathers != NULL && input_mlp->fathers->length == 1,
                "collegamento tra attenzione e input MLP");
    test_micro("Output dell'attenzione collegato all'input della MLP");
    node* probabilities = add_op(output, NULL, NULL, OP_SOFTMAX);
    node* loss = add_op(probabilities, NULL, target, OP_CROSS_ENTROPY);
    node* loss_nodes[] = {loss};
    vector leafs = {.nodes = loss_nodes, .size = 1, .length = 1};
    backwards(&leafs, target);
    for(int group = 0; group < 6; group++){
        dim_t d0, d1, d2, d3;
        test_assert(params[group]->gradiente_input_1 != NULL, names[group]);
        test_assert(af_get_dims(&d0, &d1, &d2, &d3, params[group]->gradiente_input_1) == AF_SUCCESS &&
                    d0 == rows[group] && d1 == 2 && d2 == 1 && d3 == 1, names[group]);
        test_assert(af_get_data_ptr(analytic[group], params[group]->gradiente_input_1) == AF_SUCCESS, names[group]);
    }

    const double epsilon = 1e-6;
    for(int group = 0; group < 6; group++){
        for(int i = 0; i < counts[group]; i++){
            values[group][i] += epsilon;
            set_matrix(params[group], values[group], rows[group], 2);
            double plus = transformer_loss(model, target);
            values[group][i] -= 2 * epsilon;
            set_matrix(params[group], values[group], rows[group], 2);
            double minus = transformer_loss(model, target);
            values[group][i] += epsilon;
            set_matrix(params[group], values[group], rows[group], 2);
            numerical[group][i] = (plus - minus) / (2 * epsilon);
            char label[80];
            snprintf(label, sizeof label, "gradiente Transformer %s[%d]", names[group], i);
            test_close(analytic[group][i], numerical[group][i], 2e-6, label);
        }
        printf("    [OK] Gradiente %s: %d valori rispetto a differenze finite\n", names[group], counts[group]);
    }

    double loss_before = transformer_loss(model, target);
    train_transformer(CROSS_ENTROPY, target, model);
    for(int group = 0; group < 5; group++){
        double expected[4];
        for(int i = 0; i < counts[group]; i++) expected[i] = values[group][i] - 0.01 * numerical[group][i];
        test_array_close(params[group]->valore, expected, rows[group], 2, names[group]);
    }
    double loss_after = transformer_loss(model, target);
    test_assert(loss_after < loss_before, "la loss deve diminuire dopo il training");
    train_transformer(CROSS_ENTROPY, target, model);
    test_assert(transformer_loss(model, target) < loss_after, "la loss deve diminuire al secondo passo");
    test_micro("Due passi consecutivi riducono la loss");
    free_transformer(model);
    af_release_array(input);
    af_release_array(target);
    check_hidden_layer();
    test_pass("Backward completo e SGD su attenzione e MLP.");
}
