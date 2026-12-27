#ifndef GRAPH_FIXTURE_H
#define GRAPH_FIXTURE_H

#include "test_common.h"

typedef struct graph_data{
    double x[4], w1[4], b1[2], w2[4], b2[2], w3[4], b3[2];
} graph_data;

typedef struct test_graph{
    node* all[24];
    int count;
    node *x, *w1, *b1, *w2, *b2, *w3, *b3;
    node *m1, *a1, *h, *m2, *a2, *m3, *a3, *merge, *p, *loss;
    af_array target;
} test_graph;

graph_data graph_default_data(void);
test_graph graph_create(const graph_data* data, int shared);
void graph_free(test_graph* graph);
void graph_check_forward(const test_graph* graph, const graph_data* data, int shared);
double graph_check_gradients(const graph_data* data, int shared);

#endif
