#ifndef TEST_COMMON_H
#define TEST_COMMON_H

#include "../models/MLP/MLP.h"

#define TEST_TOLERANCE 1e-6
#define TEST_TOTAL 21

void test_category(const char* name);
void test_micro(const char* detail);
void test_begin(const char* name);
void test_pass(const char* detail);
void test_summary(void);
void test_assert(int condition, const char* message);
void test_close(double actual, double expected, double tolerance, const char* message);
af_array test_array(const double* values, dim_t rows, dim_t columns);
void test_array_close(af_array array, const double* expected, dim_t rows, dim_t columns, const char* message);
void test_operations(void);
void test_classic_graph(void);
void test_shared_graph(void);
void test_division_transpose_graphs(void);
void test_nested_division_graph(void);
void test_batches(void);
void test_transformer(void);
void test_transformer_graph(void);
void test_transformer_loop(void);
void test_transformer_majority(void);
void test_rms_graph(void);
void test_transformer_backward(void);

#endif
