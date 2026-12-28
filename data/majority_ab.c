#include "majority_ab.h"

static int is_test_sequence(int mask){
    // Quattro sequenze con due B e quattro con tre B: i casi piu' vicini alla soglia.
    const int test_masks[] = {3, 6, 9, 24, 7, 14, 19, 28};
    for(int i = 0; i < MAJORITY_TEST_SEQUENCES; i++)
        if(mask == test_masks[i]) return 1;
    return 0;
}

int majority_ab_init(majority_data* data){
    *data = (majority_data){0};
    dim_t forma[] = {MAJORITY_TOKENS, 2};
    for(int mask = 0; mask < (1 << MAJORITY_TOKENS); mask++){
        majority_split* split = is_test_sequence(mask) ? &data->test : &data->train;
        double input[MAJORITY_TOKENS * 2], target[MAJORITY_TOKENS * 2];
        int b_count = 0;
        for(int token = 0; token < MAJORITY_TOKENS; token++) b_count += (mask >> token) & 1;
        int majority_b = b_count > MAJORITY_TOKENS / 2;
        for(int token = 0; token < MAJORITY_TOKENS; token++){
            int b = (mask >> token) & 1;
            input[token] = 1 - b;
            input[token + MAJORITY_TOKENS] = b;
            target[token] = 1 - majority_b;
            target[token + MAJORITY_TOKENS] = majority_b;
        }
        int index = split->count++;
        split->masks[index] = mask;
        if(af_create_array(&split->inputs[index], input, 2, forma, f64) != AF_SUCCESS ||
           af_create_array(&split->targets[index], target, 2, forma, f64) != AF_SUCCESS){
            majority_ab_free(data);
            return 0;
        }
    }
    return 1;
}

void majority_ab_free(majority_data* data){
    majority_split* splits[] = {&data->train, &data->test};
    for(int s = 0; s < 2; s++){
        majority_split* split = splits[s];
        for(int i = 0; i < split->count; i++){
            if(split->inputs[i] != NULL) af_release_array(split->inputs[i]);
            if(split->targets[i] != NULL) af_release_array(split->targets[i]);
            split->inputs[i] = NULL;
            split->targets[i] = NULL;
        }
        split->count = 0;
    }
}
