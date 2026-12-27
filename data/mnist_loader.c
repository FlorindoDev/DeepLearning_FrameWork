#include "mnist_loader.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define MNIST_FEATURES 784
#define MNIST_CLASSES 10

static int read_u32(FILE* file, uint32_t* value){
    unsigned char bytes[4];
    if(fread(bytes, 1, sizeof bytes, file) != sizeof bytes) return 0;
    *value = ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
             ((uint32_t)bytes[2] << 8) | (uint32_t)bytes[3];
    return 1;
}

void mnist_free(mnist_data* data){
    if(data->input != NULL) af_release_array(data->input);
    if(data->target != NULL) af_release_array(data->target);
    free(data->labels);
    *data = (mnist_data){0};
}

int mnist_load(const char* split, int limit, mnist_data* data){
    if(split == NULL || data == NULL || limit <= 0) return 0;
    *data = (mnist_data){0};
    char path[128];
    snprintf(path, sizeof path, "data/mnist/%s-images-idx3-ubyte", split);
    FILE* images = fopen(path, "rb");
    snprintf(path, sizeof path, "data/mnist/%s-labels-idx1-ubyte", split);
    FILE* labels = fopen(path, "rb");
    if(images == NULL || labels == NULL){
        fprintf(stderr, "[!] File MNIST '%s' non trovati in data/mnist\n", split);
        if(images != NULL) fclose(images);
        if(labels != NULL) fclose(labels);
        return 0;
    }

    uint32_t image_magic, image_count, rows, columns, label_magic, label_count;
    int valid = read_u32(images, &image_magic) && read_u32(images, &image_count) &&
                read_u32(images, &rows) && read_u32(images, &columns) &&
                read_u32(labels, &label_magic) && read_u32(labels, &label_count);
    if(!valid || image_magic != 2051 || label_magic != 2049 ||
       rows != 28 || columns != 28 || image_count != label_count || image_count == 0){
        fprintf(stderr, "[!] Intestazione MNIST '%s' non valida\n", split);
        fclose(images); fclose(labels);
        return 0;
    }

    int count = image_count < (uint32_t)limit ? (int)image_count : limit;
    double* input = malloc((size_t)count * MNIST_FEATURES * sizeof *input);
    double* target = calloc((size_t)count * MNIST_CLASSES, sizeof *target);
    data->labels = malloc((size_t)count);
    if(input == NULL || target == NULL || data->labels == NULL){
        fprintf(stderr, "[!] Memoria insufficiente per MNIST\n");
        free(input); free(target); fclose(images); fclose(labels); mnist_free(data);
        return 0;
    }

    unsigned char pixels[MNIST_FEATURES];
    for(int row = 0; row < count; row++){
        if(fread(pixels, 1, sizeof pixels, images) != sizeof pixels ||
           fread(&data->labels[row], 1, 1, labels) != 1 || data->labels[row] >= MNIST_CLASSES){
            fprintf(stderr, "[!] Dati MNIST '%s' incompleti o non validi\n", split);
            free(input); free(target); fclose(images); fclose(labels); mnist_free(data);
            return 0;
        }
        for(int feature = 0; feature < MNIST_FEATURES; feature++){
            input[row + (size_t)feature * count] = pixels[feature] / 255.0;
        }
        target[row + (size_t)data->labels[row] * count] = 1.0;
    }
    fclose(images); fclose(labels);

    dim_t input_shape[] = {count, MNIST_FEATURES}, target_shape[] = {count, MNIST_CLASSES};
    af_err input_error = af_create_array(&data->input, input, 2, input_shape, f64);
    af_err target_error = af_create_array(&data->target, target, 2, target_shape, f64);
    free(input); free(target);
    if(input_error != AF_SUCCESS || target_error != AF_SUCCESS){
        fprintf(stderr, "[!] Impossibile creare le matrici MNIST\n");
        mnist_free(data);
        return 0;
    }
    data->count = count;
    return 1;
}
