#include "graph_fixture.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Le matrici sono 2x2 e i buffer sono disposti per colonne. */
static const double labels[] = {1, 0, 0, 1};

graph_data graph_default_data(void){
    return (graph_data){
        .x = {0.2, 0.8, 0.4, 0.1},
        .w1 = {0.8, -0.4, 0.2, 0.6}, .b1 = {0.25, -0.25},
        .w2 = {0.4, -0.2, -0.1, 0.3}, .b2 = {0.05, -0.12},
        .w3 = {-0.3, 0.2, 0.25, -0.15}, .b3 = {0.08, -0.05}
    };
}

static node* make_value(test_graph* graph, const double* data, dim_t rows, dim_t columns, node_type type){
    node* value = create_val(test_array(data, rows, columns), type);
    test_assert(value != NULL, "creazione nodo");
    graph->all[graph->count++] = value;
    return value;
}

static node* make_op(test_graph* graph, node* left, node* right, op operation){
    node* result = add_op(left, right, graph->target, operation);
    test_assert(result != NULL && result->valore != NULL, "creazione operazione");
    graph->all[graph->count++] = result;
    return result;
}

test_graph graph_create(const graph_data* data, int shared){
    test_graph g = {0};
    g.target = test_array(labels, 2, 2);
    g.x = make_value(&g, data->x, 2, 2, TYPE_INPUT);
    g.w1 = make_value(&g, data->w1, 2, 2, TYPE_WEIGHT);
    g.b1 = make_value(&g, data->b1, 1, 2, TYPE_BIAS);
    g.w2 = make_value(&g, data->w2, 2, 2, TYPE_WEIGHT);
    g.b2 = make_value(&g, data->b2, 1, 2, TYPE_BIAS);
    if(shared){
        g.w3 = make_value(&g, data->w3, 2, 2, TYPE_WEIGHT);
        g.b3 = make_value(&g, data->b3, 1, 2, TYPE_BIAS);
    }
    g.m1 = make_op(&g, g.x, g.w1, OP_MATMUL);
    g.a1 = make_op(&g, g.m1, g.b1, OP_SUM);
    g.h = make_op(&g, g.a1, NULL, OP_RELU);
    g.m2 = make_op(&g, g.h, g.w2, OP_MATMUL);
    g.a2 = make_op(&g, g.m2, g.b2, OP_SUM);
    node* logits = g.a2;
    if(shared){
        g.m3 = make_op(&g, g.h, g.w3, OP_MATMUL);
        g.a3 = make_op(&g, g.m3, g.b3, OP_SUM);
        g.merge = make_op(&g, g.a2, g.a3, OP_SUM);
        logits = g.merge;
    }
    g.p = make_op(&g, logits, NULL, OP_SOFTMAX);
    g.loss = make_op(&g, g.p, NULL, OP_CROSS_ENTROPY);
    return g;
}

void graph_free(test_graph* graph){
    for(int i = 0; i < graph->count; i++){
        node* current = graph->all[i];
        if(current->valore != NULL) af_release_array(current->valore);
        if(current->gradiente_input_1 != NULL) af_release_array(current->gradiente_input_1);
        if(current->gradiente_input_2 != NULL) af_release_array(current->gradiente_input_2);
        if(current->fathers != NULL){ free(current->fathers->nodes); free(current->fathers); }
        if(current->childs != NULL){ free(current->childs->nodes); free(current->childs); }
        free(current);
    }
    af_release_array(graph->target);
}

static void multiply(const double* a, const double* b, double* out){
    for(int r = 0; r < 2; r++){
        for(int c = 0; c < 2; c++){
            out[r + 2*c] = a[r] * b[2*c] + a[r+2] * b[2*c+1];
        }
    }
}

static void add_bias(const double* a, const double* b, double* out){
    for(int c = 0; c < 2; c++) for(int r = 0; r < 2; r++) out[r+2*c] = a[r+2*c] + b[c];
}

void graph_check_forward(const test_graph* graph, const graph_data* d, int shared){
    double m1[4], a1[4], h[4], m2[4], a2[4], m3[4], a3[4], logits[4], p[4];
    multiply(d->x, d->w1, m1);
    add_bias(m1, d->b1, a1);
    for(int i = 0; i < 4; i++) h[i] = a1[i] > 0 ? a1[i] : 0;
    multiply(h, d->w2, m2);
    add_bias(m2, d->b2, a2);
    memcpy(logits, a2, sizeof logits);
    if(shared){
        multiply(h, d->w3, m3);
        add_bias(m3, d->b3, a3);
        for(int i = 0; i < 4; i++) logits[i] += a3[i];
        test_array_close(graph->m3->valore, m3, 2, 2, "forward: prodotto ramo 2");
        test_array_close(graph->a3->valore, a3, 2, 2, "forward: bias ramo 2");
        test_array_close(graph->merge->valore, logits, 2, 2, "forward: somma dei rami");
    }
    for(int r = 0; r < 2; r++){
        double e0 = exp(logits[r]), e1 = exp(logits[r+2]);
        p[r] = e0 / (e0 + e1); p[r+2] = e1 / (e0 + e1);
    }
    double expected_loss = -(log(p[0]) + log(p[3])) / 2;
    test_array_close(graph->m1->valore, m1, 2, 2, "forward: prodotto livello 1");
    test_array_close(graph->a1->valore, a1, 2, 2, "forward: bias livello 1");
    test_array_close(graph->h->valore, h, 2, 2, "forward: ReLU");
    test_array_close(graph->m2->valore, m2, 2, 2, "forward: prodotto ramo 1");
    test_array_close(graph->a2->valore, a2, 2, 2, "forward: bias ramo 1");
    test_array_close(graph->p->valore, p, 2, 2, "forward: softmax");
    test_array_close(graph->loss->valore, &expected_loss, 1, 1, "forward: cross entropy");
}

static double evaluate_loss(const graph_data* data, int shared){
    test_graph graph = graph_create(data, shared);
    double result = 0;
    test_assert(af_get_scalar(&result, graph.loss->valore) == AF_SUCCESS, "lettura loss");
    graph_free(&graph);
    return result;
}

double graph_check_gradients(const graph_data* data, int shared){
    test_graph graph = graph_create(data, shared);
    node* roots[] = {graph.loss};
    vector leaves = {.nodes = roots, .size = 1, .length = 1};
    backwards(&leaves, graph.target);

    const char* names[] = {"input", "peso 1", "bias 1", "peso 2", "bias 2", "peso 3", "bias 3"};
    node* params[] = {graph.x, graph.w1, graph.b1, graph.w2, graph.b2, graph.w3, graph.b3};
    const int counts[] = {4, 4, 2, 4, 2, 4, 2};
    const int rows[] = {2, 2, 1, 2, 1, 2, 1};
    int groups = shared ? 7 : 5;
    double max_error = 0;
    for(int group = 0; group < groups; group++){
        double actual[4];
        double group_error = 0;
        test_assert(params[group]->gradiente_input_1 != NULL, names[group]);
        dim_t dims[4];
        test_assert(af_get_dims(&dims[0], &dims[1], &dims[2], &dims[3], params[group]->gradiente_input_1) == AF_SUCCESS, names[group]);
        test_assert(dims[0] == rows[group] && dims[1] == 2 && dims[2] == 1 && dims[3] == 1, names[group]);
        test_assert(af_get_data_ptr(actual, params[group]->gradiente_input_1) == AF_SUCCESS, names[group]);
        for(int i = 0; i < counts[group]; i++){
            graph_data plus = *data, minus = *data;
            double* pos[] = {plus.x, plus.w1, plus.b1, plus.w2, plus.b2, plus.w3, plus.b3};
            double* neg[] = {minus.x, minus.w1, minus.b1, minus.w2, minus.b2, minus.w3, minus.b3};
            pos[group][i] += 1e-6;
            neg[group][i] -= 1e-6;
            double numerical = (evaluate_loss(&plus, shared) - evaluate_loss(&minus, shared)) / 2e-6;
            double error = fabs(actual[i] - numerical);
            if(error > max_error) max_error = error;
            if(error > group_error) group_error = error;
            char label[80];
            snprintf(label, sizeof label, "gradiente %s[%d]", names[group], i);
            test_close(actual[i], numerical, 2e-6, label);
        }
        printf("    [OK] Gradiente %s: %d valori, errore massimo %.2e\n",
               names[group], counts[group], group_error);
    }
    graph_free(&graph);
    return max_error;
}
