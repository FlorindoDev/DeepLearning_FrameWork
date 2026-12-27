#include "test_common.h"
#include <stdio.h>

int main(void){
    test_operations();
    test_classic_graph();
    test_shared_graph();
    test_batches();
    puts("Tutti i test sono passati.");
    return 0;
}
