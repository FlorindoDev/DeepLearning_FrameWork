#ifndef TEST_COMMON_H
#define TEST_COMMON_H

#include "../models/MLP/MLP.h"

#define TEST_TOLERANCE 1e-6

void test_assert(int condition, const char* message);
void test_close(double actual, double expected, double tolerance, const char* message);
af_array test_array(const double* values, dim_t rows, dim_t columns);
void test_array_close(af_array array, const double* expected, dim_t rows, dim_t columns, const char* message);
void test_operations(void);
void test_classic_graph(void);
void test_shared_graph(void);
void test_batches(void);

#endif
