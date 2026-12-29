#ifndef GRAPH_CLEANUP_HEADER
    #define GRAPH_CLEANUP_HEADER

    #include "vector.h"

    // Libera le operazioni raggiungibili, conservando i nodi nel vettore.
    void clear_graph(vector* graph);

    // Libera anche i nodi conservati e il vettore allocato dinamicamente.
    void free_graph(vector* graph);

#endif
