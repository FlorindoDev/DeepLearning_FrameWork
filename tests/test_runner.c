#include "test_common.h"
#include <stdio.h>

int main(void){
    setvbuf(stdout, NULL, _IOLBF, 0);
    test_category("Operazioni");
    test_operations();
    test_category("MLP classica");
    test_classic_graph();
    test_category("Grafo condiviso");
    test_shared_graph();
    test_category("Divisione e trasposta");
    test_division_transpose_graphs();
    test_category("Training");
    test_batches();
    test_category("Grafo con operazioni annidate");
    test_nested_division_graph();
    test_category("Transformer");
    test_transformer_backward();
    test_transformer_graph();
    test_transformer();
    test_transformer_loop();
    test_transformer_majority();
    test_category("Grafo RMSNorm");
    test_rms_graph();
    test_summary();
    return 0;
}
