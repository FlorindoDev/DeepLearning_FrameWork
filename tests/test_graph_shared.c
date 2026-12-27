#include "graph_fixture.h"
#include <stdio.h>

void test_shared_graph(void){
    graph_data data = graph_default_data();
    test_graph graph = graph_create(&data, 1);
    test_assert(graph.h->childs->length == 2, "rami: attivazione condivisa");
    test_assert(graph.merge->fathers->length == 2, "rami: somma con due ingressi");
    test_assert(graph.merge->fathers->nodes[0] == graph.a2, "rami: primo ingresso");
    test_assert(graph.merge->fathers->nodes[1] == graph.a3, "rami: secondo ingresso");
    graph_check_forward(&graph, &data, 1);
    graph_free(&graph);
    graph_check_gradients(&data, 1);
    puts("OK: grafo con due rami condivisi, forward e gradienti numerici");
}
