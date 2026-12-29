#include "test_common.h"
#include <math.h>
#include <stdio.h>

/* Due token, tre feature e due classi; matrici memorizzate per colonne. */
static void project(const double* x, const double* w, double* h){
    for(int col = 0; col < 3; col++) for(int row = 0; row < 2; row++){
        h[row + 2*col] = 0;
        for(int k = 0; k < 3; k++) h[row + 2*col] += x[row + 2*k] * w[k + 3*col];
    }
}

static double projected_loss(const double* h, const double* gamma, const double* v){
    double loss = 0;
    for(int row = 0; row < 2; row++){
        double squares = 0, logits[2] = {0, 0};
        for(int k = 0; k < 3; k++) squares += h[row + 2*k] * h[row + 2*k];
        double r = sqrt(squares / 3.0 + 1e-5);
        for(int col = 0; col < 2; col++) for(int k = 0; k < 3; k++)
            logits[col] += h[row + 2*k] / r * gamma[k] * v[k + 3*col];
        double max = fmax(logits[0], logits[1]);
        loss += max + log(exp(logits[0] - max) + exp(logits[1] - max)) - logits[row];
    }
    return loss / 2.0;
}

static double rms_graph_loss(const double* x, const double* w,
                             const double* gamma, const double* v){
    double h[6];
    project(x, w, h);
    return projected_loss(h, gamma, v);
}

void test_rms_graph(void){
    test_begin("RMSNorm: grafo con parametro allenabile");
    double x[] = {0.4, -0.3, 0.8, 0.5, -0.2, 0.7};
    double w[] = {0.7, -0.2, 0.4, 0.1, 0.8, -0.3, -0.5, 0.2, 0.9};
    double gamma[] = {1.2, 0.7, -0.8};
    double v[] = {0.5, -0.4, 0.3, -0.2, 0.6, 0.8};
    const double ones[] = {1, 1};
    const double labels[] = {1, 0, 0, 1};

    vector* graph = create_vector(5);
    node* nx = create_val(test_array(x, 2, 3), TYPE_INPUT);
    node* nw = create_val(test_array(w, 3, 3), TYPE_WEIGHT);
    node* ngamma = create_val(test_array(gamma, 1, 3), TYPE_WEIGHT);
    node* nones = create_val(test_array(ones, 2, 1), TYPE_VAL);
    node* nv = create_val(test_array(v, 3, 2), TYPE_WEIGHT);
    add_node(graph, nx); add_node(graph, nw); add_node(graph, ngamma);
    add_node(graph, nones); add_node(graph, nv);

    node* projection = add_op(nx, nw, NULL, OP_MATMUL);
    node* norm = add_activation(projection, rms_norm, OP_RMSNORM);
    /* Replicazione di gamma con operazioni del grafo: (2x1) * (1x3). */
    node* gamma_batch = add_op(nones, ngamma, NULL, OP_MATMUL);
    node* scaled = add_op(norm, gamma_batch, NULL, OP_MUL);
    node* logits = add_op(scaled, nv, NULL, OP_MATMUL);
    node* probabilities = add_op(logits, NULL, NULL, OP_SOFTMAX);
    af_array target = test_array(labels, 2, 2);
    node* loss = add_op(probabilities, NULL, target, OP_CROSS_ENTROPY);
    test_assert(loss && loss->valore, "creazione grafo RMSNorm");

    double expected_loss = rms_graph_loss(x, w, gamma, v);
    test_array_close(loss->valore, &expected_loss, 1, 1, "forward RMSNorm: loss");
    node* roots[] = {loss};
    vector leafs = {.nodes = roots, .size = 1, .length = 1};
    backwards(&leafs, target);

    double h[6], grad_h[6], grad_x[6], grad_w[9], grad_gamma[3], grad_v[6];
    project(x, w, h);
    const double step = 1e-6;
    for(int i = 0; i < 6; i++){
        h[i] += step;
        double plus = projected_loss(h, gamma, v);
        h[i] -= 2*step;
        double minus = projected_loss(h, gamma, v);
        h[i] += step;
        grad_h[i] = (plus - minus) / (2*step);
    }
    double* params[] = {gamma, v, w, x};
    double* expected[] = {grad_gamma, grad_v, grad_w, grad_x};
    const int lengths[] = {3, 6, 9, 6};
    for(int group = 0; group < 4; group++) for(int i = 0; i < lengths[group]; i++){
        params[group][i] += step;
        double plus = rms_graph_loss(x, w, gamma, v);
        params[group][i] -= 2*step;
        double minus = rms_graph_loss(x, w, gamma, v);
        params[group][i] += step;
        expected[group][i] = (plus - minus) / (2*step);
    }

    test_array_close(ngamma->gradiente_input_1, grad_gamma, 1, 3, "gradiente gamma RMSNorm");
    test_array_close(nv->gradiente_input_1, grad_v, 3, 2, "gradiente peso dopo RMSNorm");
    test_array_close(norm->gradiente_input_1, grad_h, 2, 3, "gradiente input RMSNorm");
    test_array_close(nw->gradiente_input_1, grad_w, 3, 3, "gradiente peso prima di RMSNorm");
    test_array_close(nx->gradiente_input_1, grad_x, 2, 3, "gradiente input grafo RMSNorm");

    af_release_array(target);
    free_graph(graph);
    test_pass("Forward e gradienti verificati con differenze finite su due token.");
}
