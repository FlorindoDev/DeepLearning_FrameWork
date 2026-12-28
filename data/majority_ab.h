#ifndef MAJORITY_AB_H
#define MAJORITY_AB_H

#include <arrayfire.h>

#define MAJORITY_TOKENS 5
#define MAJORITY_TRAIN_SEQUENCES 24
#define MAJORITY_TEST_SEQUENCES 8

typedef struct majority_split{
    af_array inputs[MAJORITY_TRAIN_SEQUENCES];
    af_array targets[MAJORITY_TRAIN_SEQUENCES];
    int masks[MAJORITY_TRAIN_SEQUENCES];
    int count;
} majority_split;

typedef struct majority_data{
    majority_split train;
    majority_split test;
} majority_data;

int majority_ab_init(majority_data* data);
void majority_ab_free(majority_data* data);

#endif
