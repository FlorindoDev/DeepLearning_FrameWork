#include "contains_b.h"

int contains_b_init(contains_b_data* data){
    // Ogni riga e' un token; i buffer ArrayFire sono disposti per colonne.
    const double inputs[CONTAINS_B_SEQUENCES][4] = {
        {1, 1, 0, 0}, // A A
        {1, 0, 0, 1}, // A B
        {0, 1, 1, 0}, // B A
        {0, 0, 1, 1}  // B B
    };
    const double targets[2][4] = {
        {1, 1, 0, 0}, // nessun B
        {0, 0, 1, 1}  // almeno un B
    };
    dim_t forma[] = {2, 2};
    *data = (contains_b_data){0};
    for(int i = 0; i < CONTAINS_B_SEQUENCES; i++){
        if(af_create_array(&data->inputs[i], inputs[i], 2, forma, f64) != AF_SUCCESS ||
           af_create_array(&data->targets[i], targets[i != 0], 2, forma, f64) != AF_SUCCESS){
            contains_b_free(data);
            return 0;
        }
    }
    return 1;
}

void contains_b_free(contains_b_data* data){
    for(int i = 0; i < CONTAINS_B_SEQUENCES; i++){
        if(data->inputs[i] != NULL) af_release_array(data->inputs[i]);
        if(data->targets[i] != NULL) af_release_array(data->targets[i]);
        data->inputs[i] = NULL;
        data->targets[i] = NULL;
    }
}
