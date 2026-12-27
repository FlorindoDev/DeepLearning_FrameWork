#ifndef MNIST_LOADER_H
#define MNIST_LOADER_H

#include <arrayfire.h>

typedef struct mnist_data{
    af_array input;
    af_array target;
    unsigned char* labels;
    int count;
} mnist_data;

// Legge al massimo limit esempi dai file IDX di train o t10k.
int mnist_load(const char* split, int limit, mnist_data* data);
void mnist_free(mnist_data* data);

#endif
