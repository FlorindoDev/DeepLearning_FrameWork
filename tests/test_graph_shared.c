#include "graph_fixture.h"
#include <math.h>
#include <stdio.h>

static void backwards_with_seed(node* output, node* seed){
    node* children[] = {seed};
    vector seed_childs = {.nodes = children, .size = 1, .length = 1};
    vector* previous_childs = output->childs;
    output->childs = &seed_childs;
    node* roots[] = {output};
    vector queue = {.nodes = roots, .size = 1, .length = 1};
    backwards(&queue, NULL);
    output->childs = previous_childs;
}

void test_shared_graph(void){
    test_begin("Grafo condiviso: struttura e forward");
    graph_data data = graph_default_data();
    test_graph graph = graph_create(&data, 1);
    test_assert(graph.h->childs->length == 2, "rami: attivazione condivisa");
    test_assert(graph.merge->fathers->length == 2, "rami: somma con due ingressi");
    test_assert(graph.merge->fathers->nodes[0] == graph.a2, "rami: primo ingresso");
    test_assert(graph.merge->fathers->nodes[1] == graph.a3, "rami: secondo ingresso");
    test_micro("Struttura: attivazione condivisa e ordine dei rami");
    graph_check_forward(&graph, &data, 1);
    graph_free(&graph);
    test_pass("Due rami con attivazione condivisa, somme, softmax e loss.");

    test_begin("Grafo condiviso: gradienti numerici");
    double error = graph_check_gradients(&data, 1);
    char detail[128];
    snprintf(detail, sizeof detail, "22 derivate di input, pesi e bias; errore massimo %.2e.", error);
    test_pass(detail);
}

/* X e 2x3; W e il risultato sono 3x2. Buffer per colonne. */
static double division_objective(const double* x, const double* w,
                                 const double* upstream){
    double result = 0;
    for(int col = 0; col < 2; col++) for(int row = 0; row < 3; row++){
        int i = row + 3 * col;
        double xt = x[col + 2 * row];
        result += upstream[i] * xt / w[i];
    }
    return result;
}

static void check_division_transpose(void){
    double x[] = {2, 3, 4, 5, 6, 7};
    double w[] = {1.5, 2, 2.5, 3, 3.5, 4};
    const double upstream[] = {0.2, -0.4, 0.7, 1.1, -0.6, 0.9};
    double xt[6], expected[6], grad_left[6], grad_right[6], grad_x[6], grad_w[6];

    vector* graph = create_vector(2);
    node* input = create_val(test_array(x, 2, 3), TYPE_INPUT);
    node* other = create_val(test_array(w, 3, 2), TYPE_WEIGHT);
    add_node(graph, input);
    add_node(graph, other);
    node* transposed = add_op(input, NULL, NULL, OP_TRANSPOSE);
    node* division = add_op(transposed, other, NULL, OP_DIV);
    test_assert(transposed && transposed->valore && division && division->valore, "creazione grafo divisione");
    test_assert(get_index(division->fathers, 0) == transposed,
                "posizione della trasposta");
    test_micro("Trasposta come primo padre");

    for(int col = 0; col < 2; col++) for(int row = 0; row < 3; row++){
        int i = row + 3 * col;
        xt[i] = x[col + 2 * row];
        double a = xt[i];
        double b = w[i];
        expected[i] = a / b;
        grad_left[i] = upstream[i] / b;
        grad_right[i] = -upstream[i] * a / (b * b);
    }
    test_array_close(transposed->valore, xt, 3, 2, "forward: trasposta");
    test_array_close(division->valore, expected, 3, 2, "forward: divisione");

    node* seed_parents[] = {division};
    vector seed_fathers = {.nodes = seed_parents, .size = 1, .length = 1};
    node seed = {.gradiente_input_1 = test_array(upstream, 3, 2), .fathers = &seed_fathers};
    backwards_with_seed(division, &seed);
    test_array_close(division->gradiente_input_1, grad_left, 3, 2, "divisione: gradiente primo padre");
    test_array_close(division->gradiente_input_2, grad_right, 3, 2, "divisione: gradiente secondo padre");

    const double epsilon = 1e-6;
    for(int i = 0; i < 6; i++){
        x[i] += epsilon;
        double plus = division_objective(x, w, upstream);
        x[i] -= 2 * epsilon;
        double minus = division_objective(x, w, upstream);
        x[i] += epsilon;
        grad_x[i] = (plus - minus) / (2 * epsilon);

        w[i] += epsilon;
        plus = division_objective(x, w, upstream);
        w[i] -= 2 * epsilon;
        minus = division_objective(x, w, upstream);
        w[i] += epsilon;
        grad_w[i] = (plus - minus) / (2 * epsilon);
    }
    test_array_close(input->gradiente_input_1, grad_x, 2, 3, "gradiente input: differenze finite");
    test_array_close(other->gradiente_input_1, grad_w, 3, 2, "gradiente altro padre: differenze finite");

    af_release_array(seed.gradiente_input_1);
    free_graph(graph);
}

/* (A * B) / trasposta(X * W), matrici memorizzate per colonne. */
static double complex_division_objective(const double* a, const double* b,
                                         const double* x, const double* w,
                                         const double* upstream){
    double result = 0;
    for(int col = 0; col < 2; col++) for(int row = 0; row < 3; row++){
        int i = row + 3 * col;
        double numerator = 0, denominator = 0;
        for(int k = 0; k < 2; k++) numerator += a[row + 3*k] * b[k + 2*col];
        for(int k = 0; k < 3; k++) denominator += x[col + 2*k] * w[k + 3*row];
        result += upstream[i] * numerator / denominator;
    }
    return result;
}

static void check_complex_division_transpose(void){
    double a[] = {1, 2, 3, 2, 1, 4};
    double b[] = {1.2, 0.3, 0.4, 0.9};
    double x[] = {2, 3, 4, 5, 6, 7};
    double w[] = {1, 0.1, 0.2, 0.2, 1.1, 0.1, 0.1, 0.2, 0.9};
    const double upstream[] = {0.2, -0.4, 0.7, 1.1, -0.6, 0.9};
    double numerator[6], product[6], transposed[6], expected[6];
    double grad_a[6], grad_b[4], grad_x[6], grad_w[9];
    vector* graph = create_vector(4);
    node* na = create_val(test_array(a, 3, 2), TYPE_INPUT);
    node* nb = create_val(test_array(b, 2, 2), TYPE_WEIGHT);
    node* nx = create_val(test_array(x, 2, 3), TYPE_INPUT);
    node* nw = create_val(test_array(w, 3, 3), TYPE_WEIGHT);
    add_node(graph, na); add_node(graph, nb); add_node(graph, nx); add_node(graph, nw);
    node* top = add_op(na, nb, NULL, OP_MATMUL);
    node* bottom = add_op(nx, nw, NULL, OP_MATMUL);
    test_assert(top && top->valore && bottom && bottom->valore, "creazione prodotti grafo 4");
    node* transpose = add_op(bottom, NULL, NULL, OP_TRANSPOSE);
    test_assert(transpose && transpose->valore, "creazione trasposta grafo 4");
    node* output = add_op(top, transpose, NULL, OP_DIV);
    test_assert(output && output->valore, "creazione divisione grafo 4");
    test_assert(get_index(output->fathers, 0) == top && get_index(output->fathers, 1) == transpose,
                "ordine dei padri della divisione");
    test_micro("Prodotto al numeratore e prodotto trasposto al denominatore");

    for(int col = 0; col < 2; col++) for(int row = 0; row < 3; row++){
        int i = row + 3*col;
        numerator[i] = 0;
        transposed[i] = 0;
        for(int k = 0; k < 2; k++) numerator[i] += a[row + 3*k] * b[k + 2*col];
        for(int k = 0; k < 3; k++) transposed[i] += x[col + 2*k] * w[k + 3*row];
        product[col + 2*row] = transposed[i];
        expected[i] = numerator[i] / transposed[i];
    }
    test_array_close(top->valore, numerator, 3, 2, "forward: prodotto numeratore");
    test_array_close(bottom->valore, product, 2, 3, "forward: prodotto denominatore");
    test_array_close(transpose->valore, transposed, 3, 2, "forward: trasposta denominatore");
    test_array_close(output->valore, expected, 3, 2, "forward: divisione");

    double* parameters[] = {a, b, x, w};
    double* gradients[] = {grad_a, grad_b, grad_x, grad_w};
    int lengths[] = {6, 4, 6, 9};
    const double epsilon = 1e-6;
    for(int group = 0; group < 4; group++) for(int i = 0; i < lengths[group]; i++){
        parameters[group][i] += epsilon;
        double plus = complex_division_objective(a, b, x, w, upstream);
        parameters[group][i] -= 2 * epsilon;
        double minus = complex_division_objective(a, b, x, w, upstream);
        parameters[group][i] += epsilon;
        gradients[group][i] = (plus - minus) / (2 * epsilon);
    }
    node* seed_parents[] = {output};
    vector seed_fathers = {.nodes = seed_parents, .size = 1, .length = 1};
    node seed = {.gradiente_input_1 = test_array(upstream, 3, 2), .fathers = &seed_fathers};
    backwards_with_seed(output, &seed);
    test_array_close(na->gradiente_input_1, grad_a, 3, 2, "gradiente A: differenze finite");
    test_array_close(nb->gradiente_input_1, grad_b, 2, 2, "gradiente B: differenze finite");
    test_array_close(nx->gradiente_input_1, grad_x, 2, 3, "gradiente X: differenze finite");
    test_array_close(nw->gradiente_input_1, grad_w, 3, 3, "gradiente W: differenze finite");
    af_release_array(seed.gradiente_input_1);
    free_graph(graph);
}

void test_division_transpose_graphs(void){
    test_begin("Prodotto elemento per elemento");
    const double a[] = {2, -3, 4, 5};
    const double b[] = {1, 2, -1, 3};
    const double upstream[] = {0.5, 1, -2, 0.25};
    const double expected[] = {2, -6, -4, 15};
    const double grad_a[] = {0.5, 2, 2, 0.75};
    const double grad_b[] = {1, -3, -8, 1.25};
    for(int reverse = 0; reverse < 2; reverse++){
        vector* graph = create_vector(2);
        node* left = create_val(test_array(a, 2, 2), reverse == 1 ? TYPE_WEIGHT : TYPE_INPUT);
        node* right = create_val(test_array(b, 2, 2), reverse == 1 ? TYPE_INPUT : TYPE_WEIGHT);
        add_node(graph, left);
        add_node(graph, right);
        node* product = add_op(left, right, NULL, OP_MUL);
        test_assert(product && product->valore, "creazione prodotto elemento per elemento");
        test_array_close(product->valore, expected, 2, 2, "forward: prodotto elemento per elemento");
        node* seed_parents[] = {product};
        vector seed_fathers = {.nodes = seed_parents, .size = 1, .length = 1};
        node seed = {.gradiente_input_1 = test_array(upstream, 2, 2), .fathers = &seed_fathers};
        backwards_with_seed(product, &seed);
        test_array_close(left->gradiente_input_1, grad_a, 2, 2, "gradiente primo fattore");
        test_array_close(right->gradiente_input_1, grad_b, 2, 2, "gradiente secondo fattore");
        af_release_array(seed.gradiente_input_1);
        free_graph(graph);
    }
    test_pass("Valori e gradienti verificati per entrambi gli ingressi.");

    test_begin("Divisione con trasposta al numeratore");
    check_division_transpose();
    test_pass("Valori e gradienti verificati su matrici non quadrate.");

    test_begin("Divisione di due prodotti con trasposta al denominatore");
    check_complex_division_transpose();
    test_pass("Forward e gradienti di tutti e quattro gli ingressi verificati.");
}

/* A / (X * W), matrici 2x2 memorizzate per colonne. */
static double nested_objective(const double* a, const double* x,
                               const double* w, const double* upstream){
    double result = 0;
    for(int col = 0; col < 2; col++) for(int row = 0; row < 2; row++){
        int i = row + 2 * col;
        double product = x[row] * w[2 * col] + x[row + 2] * w[2 * col + 1];
        result += upstream[i] * a[i] / product;
    }
    return result;
}

void test_nested_division_graph(void){
    test_begin("Divisione con prodotto al denominatore");
    double a[] = {2, 3, 4, 5};
    double x[] = {1, 2, 3, 4};
    double w[] = {2, 1, 1, 3};
    const double upstream[] = {0.5, -0.3, 0.7, 1.1};
    double product[4], expected[4], grad_a[4], grad_x[4], grad_w[4];
    vector* graph = create_vector(3);
    node* numerator = create_val(test_array(a, 2, 2), TYPE_INPUT);
    node* input = create_val(test_array(x, 2, 2), TYPE_INPUT);
    node* weight = create_val(test_array(w, 2, 2), TYPE_WEIGHT);
    add_node(graph, numerator);
    add_node(graph, input);
    add_node(graph, weight);
    node* denominator = add_op(input, weight, NULL, OP_MATMUL);
    test_assert(denominator != NULL && denominator->valore != NULL, "creazione prodotto annidato");
    node* output = add_op(numerator, denominator, NULL, OP_DIV);
    test_assert(output != NULL && output->valore != NULL, "creazione divisione annidata");

    for(int col = 0; col < 2; col++) for(int row = 0; row < 2; row++){
        int i = row + 2 * col;
        product[i] = x[row] * w[2 * col] + x[row + 2] * w[2 * col + 1];
        expected[i] = a[i] / product[i];
    }
    test_array_close(denominator->valore, product, 2, 2, "forward: prodotto al denominatore");
    test_array_close(output->valore, expected, 2, 2, "forward: divisione annidata");

    double* parameters[] = {a, x, w};
    double* expected_gradients[] = {grad_a, grad_x, grad_w};
    const double epsilon = 1e-6;
    for(int group = 0; group < 3; group++) for(int i = 0; i < 4; i++){
        parameters[group][i] += epsilon;
        double plus = nested_objective(a, x, w, upstream);
        parameters[group][i] -= 2 * epsilon;
        double minus = nested_objective(a, x, w, upstream);
        parameters[group][i] += epsilon;
        expected_gradients[group][i] = (plus - minus) / (2 * epsilon);
    }

    node* seed_parents[] = {output};
    vector seed_fathers = {.nodes = seed_parents, .size = 1, .length = 1};
    node seed = {.gradiente_input_1 = test_array(upstream, 2, 2), .fathers = &seed_fathers};
    backwards_with_seed(output, &seed);
    test_array_close(numerator->gradiente_input_1, grad_a, 2, 2, "gradiente numeratore: differenze finite");
    test_array_close(input->gradiente_input_1, grad_x, 2, 2, "gradiente input prodotto: differenze finite");
    test_array_close(weight->gradiente_input_1, grad_w, 2, 2, "gradiente peso prodotto: differenze finite");
    af_release_array(seed.gradiente_input_1);
    free_graph(graph);
    test_pass("Forward e gradienti verificati con un prodotto al denominatore.");
}
