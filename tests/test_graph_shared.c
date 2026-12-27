#include "graph_fixture.h"
#include <stdio.h>

void test_shared_graph(void){
    test_begin("Grafo condiviso: struttura e forward");
    graph_data data = graph_default_data();
    test_graph graph = graph_create(&data, 1);
    test_assert(graph.h->childs->length == 2, "rami: attivazione condivisa");
    test_assert(graph.merge->fathers->length == 2, "rami: somma con due ingressi");
    test_assert(graph.merge->fathers->nodes[0] == graph.a2, "rami: primo ingresso");
    test_assert(graph.merge->fathers->nodes[1] == graph.a3, "rami: secondo ingresso");
    graph_check_forward(&graph, &data, 1);
    graph_free(&graph);
    test_pass("Due rami con attivazione condivisa, somme, softmax e loss.");

    test_begin("Grafo condiviso: gradienti numerici");
    double error = graph_check_gradients(&data, 1);
    char detail[128];
    snprintf(detail, sizeof detail, "22 derivate di input, pesi e bias; errore massimo %.2e.", error);
    test_pass(detail);
}
