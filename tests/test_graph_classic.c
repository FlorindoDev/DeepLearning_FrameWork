#include "graph_fixture.h"
#include <stdio.h>

void test_classic_graph(void){
    test_begin("MLP classica: struttura e forward");
    graph_data data = graph_default_data();
    test_graph graph = graph_create(&data, 0);
    test_assert(graph.m1->fathers->length == 2, "MLP: due ingressi per il prodotto");
    test_assert(graph.m1->fathers->nodes[0] == graph.x, "MLP: input a sinistra");
    test_assert(graph.m1->fathers->nodes[1] == graph.w1, "MLP: peso a destra");
    test_assert(graph.a1->fathers->nodes[1] == graph.b1, "MLP: bias a destra");
    test_assert(graph.h->fathers->length == 1, "MLP: ReLU a un ingresso");
    test_micro("Struttura: ordine dei padri e numero di ingressi");
    graph_check_forward(&graph, &data, 0);
    graph_free(&graph);
    test_pass("Padri, prodotti, bias, ReLU, softmax e loss su 2 esempi.");

    test_begin("MLP classica: gradienti numerici");
    double error = graph_check_gradients(&data, 0);
    char detail[128];
    snprintf(detail, sizeof detail, "16 derivate di input, pesi e bias; errore massimo %.2e.", error);
    test_pass(detail);
}
