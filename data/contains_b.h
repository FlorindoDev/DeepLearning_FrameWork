#ifndef CONTAINS_B_H
#define CONTAINS_B_H

#include <arrayfire.h>

#define CONTAINS_B_SEQUENCES 4

typedef struct contains_b_data{
    af_array inputs[CONTAINS_B_SEQUENCES];
    af_array targets[CONTAINS_B_SEQUENCES];
} contains_b_data;

int contains_b_init(contains_b_data* data);
void contains_b_free(contains_b_data* data);

#endif
