#include "graph_fixture.h"
#include <stdio.h>

void test_classic_graph(void){
    graph_data data = graph_default_data();
    test_graph graph = graph_create(&data, 0);
    test_assert(graph.m1->fathers->length == 2, "MLP: due ingressi per il prodotto");
    test_assert(graph.m1->fathers->nodes[0] == graph.x, "MLP: input a sinistra");
    test_assert(graph.m1->fathers->nodes[1] == graph.w1, "MLP: peso a destra");
    test_assert(graph.a1->fathers->nodes[1] == graph.b1, "MLP: bias a destra");
    test_assert(graph.h->fathers->length == 1, "MLP: ReLU a un ingresso");
    graph_check_forward(&graph, &data, 0);
    graph_free(&graph);
    graph_check_gradients(&data, 0);
    puts("OK: grafo MLP classico, forward e gradienti numerici");
}
