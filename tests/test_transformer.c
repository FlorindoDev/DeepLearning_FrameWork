#include "test_common.h"
#include "../models/Transformer/Transformer.h"
#include "../data/contains_b.h"
#include "../data/majority_ab.h"
#include <math.h>
#include <stdio.h>

static void set_matrix(node* nodo, const double* values, dim_t rows, dim_t cols){
    if(nodo->valore != NULL) af_release_array(nodo->valore);
    nodo->valore = test_array(values, rows, cols);
}

static double transformer_loss(transformer* model, af_array target){
    node* output = forward_transformer(model);
    af_array loss = cross_entropy(output->valore, target);
    double value = 0;
    test_assert(af_get_scalar(&value, loss) == AF_SUCCESS, "loss Transformer");
    af_release_array(loss);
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
    const double gamma1[] = {1.1, 0.9}, gamma2[] = {0.8, 1.2};
    const double projection[] = {0.6, -0.2, 0.3, 0.9}, projection_bias[] = {0.1, -0.1};
    const double labels[] = {1, 0, 0, 1};
    double q[4] = {0}, k[4] = {0}, v[4] = {0};
    double scores[4] = {0}, probabilities[4], attention[4] = {0}, expected[4];
    double residual1[4], normalized1[4], scaled1[4], logits[4];
    double mlp_output[4], residual2[4], normalized2[4], scaled2[4];
    af_array input = test_array(x, 2, 2), target = test_array(labels, 2, 2);
    transformer* model = init_transformer_graph(input, NULL, 0, 2);
    set_matrix(get_index(model->attention, 0), wq, 2, 2);
    set_matrix(get_index(model->attention, 1), wk, 2, 2);
    set_matrix(get_index(model->attention, 2), wv, 2, 2);
    set_matrix(get_index(model->mlp, 0), wm, 2, 2);
    set_matrix(get_index(model->mlp, 1), bias, 1, 2);
    set_matrix(get_index(model->layer_norm, 0), gamma1, 1, 2);
    set_matrix(get_index(model->layer_norm, 1), gamma2, 1, 2);
    set_matrix(get_index(model->output_projection, 0), projection, 2, 2);
    set_matrix(get_index(model->output_projection, 1), projection_bias, 1, 2);

    node* output = forward_transformer(model);
    test_assert(output->operazione == OP_SOFTMAX, "uscita softmax Transformer");
    node* projected_sum = parent_with_op(output, 0, OP_SUM);
    node* projected = parent_with_op(projected_sum, 0, OP_MATMUL);
    node* scaled2_node = parent_with_op(projected, 0, OP_MUL);
    test_assert(get_index(projected->fathers, 1) == get_index(model->output_projection, 0) &&
                get_index(projected_sum->fathers, 1) == get_index(model->output_projection, 1), "parametri della proiezione finale");
    node* norm2_node = parent_with_op(scaled2_node, 0, OP_RMSNORM);
    node* residual2_node = parent_with_op(norm2_node, 0, OP_SUM);
    node* scaled1_node = parent_with_op(residual2_node, 0, OP_MUL);
    node* mlp_output_node = parent_with_op(residual2_node, 1, OP_RELU);
    node* sum = parent_with_op(mlp_output_node, 0, OP_SUM);
    node* mlp_product = parent_with_op(sum, 0, OP_MATMUL);
    node* input_mlp = parent_with_op(mlp_product, 0, OP_NULL);
    test_assert(input_mlp == find_by_type(model->mlp, TYPE_INPUT), "input della MLP");
    test_assert(parent_with_op(input_mlp, 0, OP_MUL) == scaled1_node, "residuo MLP condiviso");
    node* norm1_node = parent_with_op(scaled1_node, 0, OP_RMSNORM);
    node* residual1_node = parent_with_op(norm1_node, 0, OP_SUM);
    node* attention_node = parent_with_op(residual1_node, 1, OP_MATMUL);
    node* attention_softmax = parent_with_op(attention_node, 0, OP_SOFTMAX);
    node* v_node = parent_with_op(attention_node, 1, OP_MATMUL);
    node* division = parent_with_op(attention_softmax, 0, OP_DIV);
    node* matmul_scores = parent_with_op(division, 0, OP_MATMUL);
    node* q_node = parent_with_op(matmul_scores, 0, OP_MATMUL);
    node* k_transpose = parent_with_op(matmul_scores, 1, OP_TRANSPOSE);
    node* k_node = parent_with_op(k_transpose, 0, OP_MATMUL);
    node* model_input = get_index(model->attention, 3);
    test_assert(get_index(residual1_node->fathers, 0) == model_input, "residuo attenzione");
    test_assert(get_index(scaled1_node->fathers, 1) == get_index(model->layer_norm, 0) &&
                get_index(scaled2_node->fathers, 1) == get_index(model->layer_norm, 1), "parametri gamma");
    test_assert(get_index(q_node->fathers, 0) == model_input &&
                get_index(k_node->fathers, 0) == model_input &&
                get_index(v_node->fathers, 0) == model_input, "input condiviso da Q, K e V");
    test_assert(get_index(q_node->fathers, 1) == get_index(model->attention, 0) &&
                get_index(k_node->fathers, 1) == get_index(model->attention, 1) &&
                get_index(v_node->fathers, 1) == get_index(model->attention, 2), "pesi Q, K e V");
    test_assert(get_index(division->fathers, 1) == get_index(model->attention, 4) &&
                get_index(mlp_product->fathers, 1) == get_index(model->mlp, 0) &&
                get_index(sum->fathers, 1) == get_index(model->mlp, 1), "scala e parametri MLP");
    test_micro("Attenzione, residuali, RMSNorm, gamma e collegamento MLP");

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
    for(int row = 0; row < 2; row++){
        residual1[row] = x[row] + attention[row];
        residual1[row + 2] = x[row + 2] + attention[row + 2];
        double r = sqrt((residual1[row]*residual1[row] + residual1[row + 2]*residual1[row + 2]) / 2 + 1e-5);
        for(int col = 0; col < 2; col++){
            int i = row + 2*col;
            normalized1[i] = residual1[i] / r;
            scaled1[i] = normalized1[i] * gamma1[col];
        }
    }
    for(int col = 0; col < 2; col++) for(int row = 0; row < 2; row++){
        int i = row + 2*col;
        logits[i] = bias[col];
        for(int j = 0; j < 2; j++) logits[i] += scaled1[row + 2*j] * wm[j + 2*col];
        mlp_output[i] = fmax(0, logits[i]);
        residual2[i] = scaled1[i] + mlp_output[i];
    }
    for(int row = 0; row < 2; row++){
        double r = sqrt((residual2[row]*residual2[row] + residual2[row + 2]*residual2[row + 2]) / 2 + 1e-5);
        for(int col = 0; col < 2; col++){
            int i = row + 2*col;
            normalized2[i] = residual2[i] / r;
            scaled2[i] = normalized2[i] * gamma2[col];
        }
        double p0 = exp(scaled2[row] * projection[0] + scaled2[row + 2] * projection[1] + projection_bias[0]);
        double p1 = exp(scaled2[row] * projection[2] + scaled2[row + 2] * projection[3] + projection_bias[1]);
        expected[row] = p0 / (p0 + p1);
        expected[row + 2] = p1 / (p0 + p1);
    }
    test_array_close(q_node->valore, q, 2, 2, "forward Transformer: Q");
    test_array_close(k_node->valore, k, 2, 2, "forward Transformer: K");
    test_array_close(v_node->valore, v, 2, 2, "forward Transformer: V");
    test_array_close(division->valore, scores, 2, 2, "forward Transformer: punteggi scalati");
    test_array_close(attention_softmax->valore, probabilities, 2, 2, "forward Transformer: probabilita attenzione");
    test_array_close(attention_node->valore, attention, 2, 2, "forward Transformer: attenzione");
    test_array_close(residual1_node->valore, residual1, 2, 2, "forward Transformer: residuo attenzione");
    test_array_close(norm1_node->valore, normalized1, 2, 2, "forward Transformer: prima RMSNorm");
    test_array_close(scaled1_node->valore, scaled1, 2, 2, "forward Transformer: primo gamma");
    test_array_close(sum->valore, logits, 2, 2, "forward Transformer: MLP prima di ReLU");
    test_array_close(mlp_output_node->valore, mlp_output, 2, 2, "forward Transformer: uscita MLP");
    test_array_close(residual2_node->valore, residual2, 2, 2, "forward Transformer: residuo MLP");
    test_array_close(norm2_node->valore, normalized2, 2, 2, "forward Transformer: seconda RMSNorm");
    test_array_close(scaled2_node->valore, scaled2, 2, 2, "forward Transformer: secondo gamma");
    test_array_close(output->valore, expected, 2, 2, "forward Transformer: softmax finale");

    double expected_loss = -(log(expected[0]) + log(expected[3])) / 2;
    node* loss = add_op(output, NULL, target, OP_CROSS_ENTROPY);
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
    transformer* model = init_transformer_graph(input, hidden, 1, 2);
    for(int i = 0; i < 3; i++) set_matrix(get_index(model->attention, i), attention_weights, 2, 2);
    node* params[] = {get_index(model->mlp, 0), get_index(model->mlp, 1),
                      get_index(model->mlp, 2), get_index(model->mlp, 3)};
    double* values[] = {w1, b1, w2, b2};
    const char* names[] = {"peso nascosto", "bias nascosto", "peso uscita", "bias uscita"};
    int rows[] = {2, 1, 3, 1}, cols[] = {3, 3, 2, 2}, counts[] = {6, 3, 6, 2};
    double analytic[4][6] = {{0}}, numerical[4][6] = {{0}};
    for(int i = 0; i < 4; i++) set_matrix(params[i], values[i], rows[i], cols[i]);

    node* output = forward_transformer(model);
    node* loss = add_op(output, NULL, target, OP_CROSS_ENTROPY);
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
    transformer* model = init_transformer_graph(input, NULL, 0, 2);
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
    node* loss = add_op(output, NULL, target, OP_CROSS_ENTROPY);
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

static void set_transformer_input(transformer* model, af_array value){
    node* input = get_index(model->attention, 3);
    af_array retained = NULL;
    test_assert(af_retain_array(&retained, value) == AF_SUCCESS, "input sequenza Transformer");
    af_release_array(input->valore);
    input->valore = retained;
}

void test_transformer_loop(void){
    test_begin("Transformer: training sulle sequenze A e B");
    contains_b_data data;
    test_assert(contains_b_init(&data), "creazione sequenze A e B");
    const double input_values[][4] = {{1,1,0,0}, {1,0,0,1}, {0,1,1,0}, {0,0,1,1}};
    const double target_values[][4] = {{1,1,0,0}, {0,0,1,1}};
    for(int i = 0; i < CONTAINS_B_SEQUENCES; i++){
        test_array_close(data.inputs[i], input_values[i], 2, 2, "sequenza A/B");
        test_array_close(data.targets[i], target_values[i != 0], 2, 2, "target presenza B");
    }

    int hidden[] = {4};
    af_set_seed(42);
    transformer* loop = init_transformer_graph(data.inputs[0], hidden, 1, 2);
    af_set_seed(42);
    transformer* manual = init_transformer_graph(data.inputs[0], hidden, 1, 2);
    double before[4];
    test_assert(af_get_data_ptr(before, get_index(loop->attention, 0)->valore) == AF_SUCCESS, "peso iniziale");
    train_loop_transformer(CROSS_ENTROPY, data.inputs, data.targets, CONTAINS_B_SEQUENCES, loop, 0);
    test_array_close(get_index(loop->attention, 0)->valore, before, 2, 2, "zero epoche: pesi invariati");

    train_loop_transformer(CROSS_ENTROPY, data.inputs, data.targets, CONTAINS_B_SEQUENCES, loop, 2);
    for(int epoch = 0; epoch < 2; epoch++) for(int i = 0; i < CONTAINS_B_SEQUENCES; i++){
        set_transformer_input(manual, data.inputs[i]);
        train_transformer(CROSS_ENTROPY, data.targets[i], manual);
    }
    for(int i = 0; i < 3; i++){
        double expected[4];
        test_assert(af_get_data_ptr(expected, get_index(manual->attention, i)->valore) == AF_SUCCESS, "peso attenzione manuale");
        test_array_close(get_index(loop->attention, i)->valore, expected, 2, 2, "loop: peso attenzione");
    }
    for(int i = 0; i < 4; i++){
        node* expected_node = get_index(manual->mlp, i);
        dim_t rows, cols, dim2, dim3;
        double expected[8];
        test_assert(af_get_dims(&rows, &cols, &dim2, &dim3, expected_node->valore) == AF_SUCCESS &&
                    rows * cols <= 8 && dim2 == 1 && dim3 == 1, "forma parametro MLP");
        test_assert(af_get_data_ptr(expected, expected_node->valore) == AF_SUCCESS, "parametro MLP manuale");
        test_array_close(get_index(loop->mlp, i)->valore, expected, rows, cols, "loop: parametro MLP");
    }
    node* restored = get_index(loop->attention, 3);
    test_array_close(restored->valore, input_values[0], 2, 2, "loop: input originale ripristinato");
    test_assert(restored->childs == NULL, "loop: grafo temporaneo liberato");
    test_micro("Due epoche corrispondono al training manuale");

    train_loop_transformer(CROSS_ENTROPY, data.inputs, data.targets, CONTAINS_B_SEQUENCES, loop, 998);
    for(int i = 0; i < CONTAINS_B_SEQUENCES; i++){
        set_transformer_input(loop, data.inputs[i]);
        node* output = forward_transformer(loop);
        double scores[4];
        test_assert(af_get_data_ptr(scores, output->valore) == AF_SUCCESS, "predizione sequenza");
        test_assert((scores[2] > scores[0]) == (i != 0) &&
                    (scores[3] > scores[1]) == (i != 0), "classificazione sequenza A/B");
    }
    test_micro("Le quattro sequenze sono classificate correttamente dopo 1000 epoche");
    free_transformer(loop);
    free_transformer(manual);
    contains_b_free(&data);
    test_pass("Dataset, ciclo di training, ripristino dell'input e predizioni verificati.");
}

void test_transformer_majority(void){
    test_begin("Transformer: maggioranza su sequenze di cinque token");
    majority_data data;
    test_assert(majority_ab_init(&data), "creazione dataset maggioranza");
    test_assert(data.train.count == MAJORITY_TRAIN_SEQUENCES &&
                data.test.count == MAJORITY_TEST_SEQUENCES, "dimensioni train e test");
    int seen[1 << MAJORITY_TOKENS] = {0};
    majority_split* splits[] = {&data.train, &data.test};
    for(int s = 0; s < 2; s++){
        int positive = 0;
        for(int i = 0; i < splits[s]->count; i++){
            int mask = splits[s]->masks[i], count_b = 0;
            dim_t d0, d1, d2, d3;
            double input[MAJORITY_TOKENS * 2], target[MAJORITY_TOKENS * 2];
            test_assert(mask >= 0 && mask < (1 << MAJORITY_TOKENS) && !seen[mask],
                        "sequenze distinte tra train e test");
            seen[mask] = 1;
            for(int t = 0; t < MAJORITY_TOKENS; t++) count_b += (mask >> t) & 1;
            int majority_b = count_b > MAJORITY_TOKENS / 2;
            positive += majority_b;
            test_assert(af_get_dims(&d0, &d1, &d2, &d3, splits[s]->inputs[i]) == AF_SUCCESS &&
                        d0 == MAJORITY_TOKENS && d1 == 2 && d2 == 1 && d3 == 1, "forma input maggioranza");
            test_assert(af_get_dims(&d0, &d1, &d2, &d3, splits[s]->targets[i]) == AF_SUCCESS &&
                        d0 == MAJORITY_TOKENS && d1 == 2 && d2 == 1 && d3 == 1, "forma target maggioranza");
            test_assert(af_get_data_ptr(input, splits[s]->inputs[i]) == AF_SUCCESS &&
                        af_get_data_ptr(target, splits[s]->targets[i]) == AF_SUCCESS, "lettura sequenza maggioranza");
            for(int t = 0; t < MAJORITY_TOKENS; t++){
                int b = (mask >> t) & 1;
                test_assert(input[t] == 1 - b && input[t + MAJORITY_TOKENS] == b &&
                            target[t] == 1 - majority_b && target[t + MAJORITY_TOKENS] == majority_b,
                            "codifica di token e maggioranza");
            }
        }
        test_assert(positive * 2 == splits[s]->count, "classi bilanciate");
    }
    test_micro("32 sequenze distinte, train/test separati e classi bilanciate");

    int hidden[] = {4};
    af_set_seed(42);
    transformer* model = init_transformer_graph(data.train.inputs[0], hidden, 1, 2);
    train_loop_transformer(CROSS_ENTROPY, data.train.inputs, data.train.targets,
                           data.train.count, model, 1000);
    int correct = 0, baseline = 0;
    for(int i = 0; i < data.test.count; i++){
        int mask = data.test.masks[i], count_b = 0;
        for(int t = 0; t < MAJORITY_TOKENS; t++) count_b += (mask >> t) & 1;
        int majority_b = count_b > MAJORITY_TOKENS / 2;
        set_transformer_input(model, data.test.inputs[i]);
        node* output = forward_transformer(model);
        dim_t d0, d1, d2, d3;
        double values[MAJORITY_TOKENS * 2];
        test_assert(af_get_dims(&d0, &d1, &d2, &d3, output->valore) == AF_SUCCESS &&
                    d0 == MAJORITY_TOKENS && d1 == 2 && d2 == 1 && d3 == 1, "forma output maggioranza");
        test_assert(af_get_data_ptr(values, output->valore) == AF_SUCCESS, "predizione maggioranza");
        for(int t = 0; t < MAJORITY_TOKENS; t++){
            correct += (values[t + MAJORITY_TOKENS] > values[t]) == majority_b;
            baseline += ((mask >> t) & 1) == majority_b;
        }
    }
    test_assert(baseline == 24, "baseline senza contesto sul test");
    test_assert(correct == data.test.count * MAJORITY_TOKENS, "maggioranza sul test non visto");
    test_micro("Test non visto: 40/40 token; baseline sul singolo token: 24/40");
    free_transformer(model);
    majority_ab_free(&data);
    test_pass("Dataset e riconoscimento della maggioranza verificati.");
}
