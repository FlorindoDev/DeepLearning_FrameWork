#include "test_common.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int started = 0;
static int passed = 0;

void test_category(const char* name){
    printf("\n=== %s ===\n", name);
}

void test_micro(const char* detail){
    printf("    [OK] %s\n", detail);
}

void test_begin(const char* name){
    started++;
    printf("\n[%d/%d] %s\n", started, TEST_TOTAL, name);
    fflush(stdout);
}

void test_pass(const char* detail){
    passed++;
    printf("    Test completato: %s\n", detail);
}

void test_summary(void){
    test_assert(started == TEST_TOTAL && passed == TEST_TOTAL, "numero di test completati");
    printf("\nTutti i %d test sono passati.\n", passed);
}

void test_assert(int condition, const char* message){
    if(!condition){
        fprintf(stderr, "ERRORE: %s\n", message);
        exit(EXIT_FAILURE);
    }
}

void test_close(double actual, double expected, double tolerance, const char* message){
    if(!isfinite(actual) || !isfinite(expected) || fabs(actual - expected) > tolerance){
        fprintf(stderr, "ERRORE: %s: ottenuto %.12g, atteso %.12g\n", message, actual, expected);
        exit(EXIT_FAILURE);
    }
}

af_array test_array(const double* values, dim_t rows, dim_t columns){
    af_array result = NULL;
    dim_t dims[] = {rows, columns};
    test_assert(af_create_array(&result, values, 2, dims, f64) == AF_SUCCESS, "creazione matrice");
    return result;
}

void test_array_close(af_array array, const double* expected, dim_t rows, dim_t columns, const char* message){
    dim_t dims[4];
    test_assert(array != NULL, message);
    test_assert(af_get_dims(&dims[0], &dims[1], &dims[2], &dims[3], array) == AF_SUCCESS, message);
    test_assert(dims[0] == rows && dims[1] == columns && dims[2] == 1 && dims[3] == 1, message);
    double* actual = malloc((size_t)(rows * columns) * sizeof *actual);
    test_assert(actual != NULL, "allocazione test");
    test_assert(af_get_data_ptr(actual, array) == AF_SUCCESS, message);
    for(dim_t i = 0; i < rows * columns; i++){
        char label[256];
        snprintf(label, sizeof label, "%s [%lld,%lld]", message,
                 (long long)(i % rows), (long long)(i / rows));
        test_close(actual[i], expected[i], TEST_TOLERANCE, label);
    }
    free(actual);
    printf("    [OK] %s: %lld valori (%lld x %lld)\n", message,
           (long long)(rows * columns), (long long)rows, (long long)columns);
}
