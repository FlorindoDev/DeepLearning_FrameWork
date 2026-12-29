#include "models/MLP/MLP.h"
#include "models/Transformer/Transformer.h"
#include "data/mnist_loader.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

// Scegli MODEL_MLP, MODEL_TRANSFORMER oppure MODEL_ENTRAMBI.
typedef enum {MODEL_MLP, MODEL_TRANSFORMER, MODEL_ENTRAMBI} model_choice;
#define MODEL_TO_RUN  MODEL_ENTRAMBI
#define TRANSFORMER_EPOCHS 10
// Numero di input di training da mostrare con il relativo output a fine training.
#define PRINT_FIRST_INPUTS 0
// Layer nascosti della MLP nel Transformer; per esempio {8, 4}.
static const int TRANSFORMER_HIDDEN_LAYERS[] = {64,32};
// Layer nascosti della MLP classica; per esempio {128, 64}.
static const int MLP_HIDDEN_LAYERS[] = {64};

#define MNIST_FEATURES 784
#define MNIST_CLASSES 10
#define DEFAULT_EPOCHS 5
#define DEFAULT_BATCH_SIZE 1
#define DEFAULT_TRAIN_EXAMPLES 60000
#define DEFAULT_TEST_EXAMPLES 10000

static int positive_number(const char* text, int* value){
    char* end = NULL;
    long parsed = strtol(text, &end, 10);
    if(*text == '\0' || *end != '\0' || parsed <= 0 || parsed > INT_MAX) return 0;
    *value = (int)parsed;
    return 1;
}

static int evaluate(vector* model, const mnist_data* data, const char* name){
    node* input_node = model->nodes[model->length - 1];
    af_array training_input = input_node->valore;
    input_node->valore = data->input;

    node* output = forward_mlp(model, RELU, SOFTMAX);
    af_array loss = cross_entropy(output->valore, data->target);
    double* predictions = malloc((size_t)data->count * MNIST_CLASSES * sizeof *predictions);
    double loss_value = 0;
    int ok = predictions != NULL && loss != NULL &&
             af_get_scalar(&loss_value, loss) == AF_SUCCESS &&
             af_get_data_ptr(predictions, output->valore) == AF_SUCCESS;

    if(ok){
        int correct = 0;
        for(int row = 0; row < data->count; row++){
            int best = 0;
            for(int c = 1; c < MNIST_CLASSES; c++){
                if(predictions[row + (size_t)c * data->count] >
                   predictions[row + (size_t)best * data->count]) best = c;
            }
            if(best == data->labels[row]) correct++;
        }
        printf("  %s - Loss: %.4f  |  Accuratezza: %.2f%% (%d/%d esempi corretti)\n",
               name, loss_value, 100.0 * correct / data->count, correct, data->count);
    }else{
        fprintf(stderr, "[!] Impossibile valutare il modello\n");
    }

    free(predictions);
    if(loss != NULL) af_release_array(loss);
    clear_graph(model);
    input_node->valore = training_input;
    return ok;
}

static int print_mlp_examples(vector* model, const mnist_data* data, int count){
    if(count <= 0) return 1;
    if(count > data->count) count = data->count;
    node* input = find_by_type(model, TYPE_INPUT);
    af_array originale = input->valore;

    printf("\nPrimi %d input di training della MLP:\n", count);
    for(int i = 0; i < count; i++){
        af_seq indici[] = {af_make_seq(i, i, 1), af_span};
        af_array esempio = NULL;
        if(af_index(&esempio, originale, 2, indici) != AF_SUCCESS){
            fprintf(stderr, "[!] Impossibile leggere l'input MNIST %d\n", i + 1);
            return 0;
        }
        input->valore = esempio;
        node* output = forward_mlp(model, RELU, SOFTMAX);
        printf("Esempio %d (cifra attesa: %d)\n", i + 1, data->labels[i]);
        double pixel[MNIST_FEATURES];
        if(af_get_data_ptr(pixel, esempio) == AF_SUCCESS){
            const char livelli[] = " .:+#";
            printf("Immagine MNIST (28 x 28, # indica i pixel piu' intensi):\n");
            for(int riga = 0; riga < 28; riga++){
                for(int colonna = 0; colonna < 28; colonna++){
                    double valore = pixel[riga * 28 + colonna];
                    int livello = valore >= 0.75 ? 4 : valore >= 0.5 ? 3 : valore >= 0.25 ? 2 : valore > 0 ? 1 : 0;
                    putchar(livelli[livello]);
                    putchar(livelli[livello]);
                }
                putchar('\n');
            }
        }
        printf("Dimensioni ArrayFire: [righe colonne dim3 dim4]; dim3 e dim4 valgono 1.\n");
        printf("Input [1 784 1 1]: un esempio con 784 pixel.\n");
        af_print_array_gen("Input MNIST", esempio, 4);
        printf("Output [1 10 1 1]: probabilita' delle cifre da 0 a 9.\n");
        af_print_array_gen("Output MLP (probabilita)", output->valore, 4);
        clear_graph(model);
        input->valore = originale;
        af_release_array(esempio);
    }
    return 1;
}

static int run_mlp(int argc, char** argv){
    int epochs = DEFAULT_EPOCHS, batch_size = DEFAULT_BATCH_SIZE;
    int train_limit = DEFAULT_TRAIN_EXAMPLES, test_limit = DEFAULT_TEST_EXAMPLES;
    if((argc > 1 && !positive_number(argv[1], &epochs)) ||
       (argc > 2 && !positive_number(argv[2], &batch_size)) ||
       (argc > 3 && !positive_number(argv[3], &train_limit)) ||
       (argc > 4 && !positive_number(argv[4], &test_limit))){
        fprintf(stderr, "Uso: %s [epoche] [batch_size] [esempi_train] [esempi_test] [layer_nascosto ...]\n", argv[0]);
        return EXIT_FAILURE;
    }

    const int* hidden = MLP_HIDDEN_LAYERS;
    int n_hidden = (int)(sizeof MLP_HIDDEN_LAYERS / sizeof MLP_HIDDEN_LAYERS[0]);
    int hidden_args[argc > 5 ? argc - 5 : 1];
    if(argc > 5){
        n_hidden = argc - 5;
        for(int i = 0; i < n_hidden; i++){
            if(!positive_number(argv[i + 5], &hidden_args[i])){
                fprintf(stderr, "[!] Le dimensioni dei layer devono essere positive\n");
                return EXIT_FAILURE;
            }
        }
        hidden = hidden_args;
    }

    mnist_data training = {0}, test = {0};
    if(!mnist_load("train", train_limit, &training)) return EXIT_FAILURE;
    if(!mnist_load("t10k", test_limit, &test)){
        mnist_free(&training);
        return EXIT_FAILURE;
    }

    af_set_seed(42);
    int layers[n_hidden + 2];
    layers[0] = MNIST_FEATURES;
    for(int i = 0; i < n_hidden; i++) layers[i + 1] = hidden[i];
    layers[n_hidden + 1] = MNIST_CLASSES;
    vector* model = init_graph(&layers[1], n_hidden + 1, training.input);
    printf("MNIST: %d esempi di training, %d di test\n", training.count, test.count);
    printf("MLP: %d", layers[0]);
    for(int i = 0; i <= n_hidden; i++) printf(" -> %d", layers[i + 1]);
    printf(" | epoche: %d | batch: %d\n", epochs, batch_size);

    int ok = 1;
    for(int epoch = 0; epoch < epochs; epoch++){
        train_loop(CROSS_ENTROPY, training.target, model, RELU, 1, batch_size);
        printf("Epoca %d/%d\n", epoch + 1, epochs);
        if(!evaluate(model, &training, "Training") || !evaluate(model, &test, "Test")){
            ok = 0;
            break;
        }
    }

    if(ok && !print_mlp_examples(model, &training, PRINT_FIRST_INPUTS)) ok = 0;
    free_graph(model);
    mnist_free(&training);
    mnist_free(&test);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

enum { PATCHES = 16, PATCH_SIDE = 7, PATCH_FEATURES = PATCH_SIDE * PATCH_SIDE + 1 };
typedef enum { LEARNED, UNIFORM, LOCAL } attention_mode;

// I 49 pixel della patch e la sua posizione nella griglia 4 x 4.
static af_array patch_input(const mnist_data* data, int index){
    af_seq slice[] = {af_make_seq(index, index, 1), af_span};
    af_array row = NULL, input = NULL;
    double pixels[MNIST_FEATURES], features[PATCHES * PATCH_FEATURES] = {0};
    if(af_index(&row, data->input, 2, slice) != AF_SUCCESS) return NULL;
    af_err status = af_get_data_ptr(pixels, row);
    af_release_array(row);
    if(status != AF_SUCCESS) return NULL;
    for(int patch = 0; patch < PATCHES; patch++){
        int origin = (patch / 4 * 28 + patch % 4) * PATCH_SIDE;
        for(int y = 0; y < PATCH_SIDE; y++){
            for(int x = 0; x < PATCH_SIDE; x++){
                int feature = y * PATCH_SIDE + x;
                features[feature * PATCHES + patch] = pixels[origin + y * 28 + x];
            }
        }
        features[(PATCH_FEATURES - 1) * PATCHES + patch] = patch / 15.0;
    }
    dim_t shape[] = {PATCHES, PATCH_FEATURES};
    if(af_create_array(&input, features, 2, shape, f64) != AF_SUCCESS) return NULL;
    return input;
}

// Trasferisce al nodo pubblico del Transformer la proprietà del nuovo handle.
static void replace_value(node* parameter, af_array value){
    af_release_array(parameter->valore);
    parameter->valore = value;
}

static int zero_projection(transformer* model, int projection){
    dim_t shape[] = {PATCH_FEATURES, PATCH_FEATURES};
    af_array zero = NULL;
    if(af_constant(&zero, 0, 2, shape, f64) != AF_SUCCESS) return 0;
    replace_value(model->attention->nodes[projection], zero);
    return 1;
}

static int evaluate_patches(transformer* model, const mnist_data* test, const char* name){
    int correct = 0;
    for(int i = 0; i < test->count; i++){
        af_array input = patch_input(test, i);
        if(!input) return 0;
        replace_value(model->attention->nodes[3], input);
        double probabilities[PATCHES * MNIST_CLASSES];
        if(af_get_data_ptr(probabilities, forward_transformer(model)->valore) != AF_SUCCESS) return 0;
        double scores[MNIST_CLASSES] = {0};
        int best = 0;
        for(int digit = 0; digit < MNIST_CLASSES; digit++){
            for(int patch = 0; patch < PATCHES; patch++)
                scores[digit] += probabilities[digit * PATCHES + patch];
            if(scores[digit] > scores[best]) best = digit;
        }
        correct += best == test->labels[i];
    }
    printf("%s | test %d/%d immagini (%.2f%%)\n", name, correct, test->count, 100.0 * correct / test->count);
    return 1;
}

static int run_transformer(int epochs, int train_limit, int test_limit){
    mnist_data train = {0}, test = {0};
    af_array targets[MNIST_CLASSES] = {0};
    dim_t shape[] = {PATCHES, MNIST_CLASSES};
    int ok = mnist_load("train", train_limit, &train) && mnist_load("t10k", test_limit, &test);
    for(int digit = 0; ok && digit < MNIST_CLASSES; digit++){
        double target[PATCHES * MNIST_CLASSES] = {0};
        for(int patch = 0; patch < PATCHES; patch++) target[digit * PATCHES + patch] = 1;
        ok = af_create_array(&targets[digit], target, 2, shape, f64) == AF_SUCCESS;
    }
    const char* names[] = {"Attenzione appresa", "Attenzione uniforme", "Patch indipendenti"};
    for(attention_mode mode = LEARNED; ok && mode <= LOCAL; mode++){
        af_array initial = patch_input(&train, 0);
        if(!initial){ ok = 0; break; }
        af_set_seed(42);
        transformer* model = init_transformer_graph(initial, TRANSFORMER_HIDDEN_LAYERS,
            sizeof TRANSFORMER_HIDDEN_LAYERS / sizeof TRANSFORMER_HIDDEN_LAYERS[0], MNIST_CLASSES);
        af_release_array(initial);
        // Con Q e K entrambe nulle, anche i loro gradienti restano nulli.
        if(mode == UNIFORM) ok = zero_projection(model, 0) && zero_projection(model, 1);
        for(int epoch = 0; ok && epoch < epochs; epoch++){
            for(int i = 0; ok && i < train.count; i++){
                af_array input = patch_input(&train, i);
                if(!input){ ok = 0; break; }
                replace_value(model->attention->nodes[3], input);
                if(mode == LOCAL) ok = zero_projection(model, 2);
                if(ok) train_transformer(CROSS_ENTROPY, targets[train.labels[i]], model);
            }
        }
        if(ok && mode == LOCAL) ok = zero_projection(model, 2);
        if(ok) ok = evaluate_patches(model, &test, names[mode]);
        if(ok && mode == LEARNED)
            ok = zero_projection(model, 2) && evaluate_patches(model, &test, "Modello appreso con attenzione spenta");
        free_transformer(model);
    }
    for(int i = 0; i < MNIST_CLASSES; i++) if(targets[i]) af_release_array(targets[i]);
    mnist_free(&train);
    mnist_free(&test);
    if(!ok) fprintf(stderr, "Esperimento MNIST non completato\n");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char** argv){
    int epochs = TRANSFORMER_EPOCHS, train_limit = 1000, test_limit = 200;
    if(MODEL_TO_RUN == MODEL_TRANSFORMER &&
       (argc > 4 || (argc > 1 && !positive_number(argv[1], &epochs)) ||
        (argc > 2 && !positive_number(argv[2], &train_limit)) ||
        (argc > 3 && !positive_number(argv[3], &test_limit)))){
        fprintf(stderr, "Uso: %s [epoche] [esempi_train] [esempi_test]\n", argv[0]);
        return EXIT_FAILURE;
    }
    int result = EXIT_SUCCESS;
    if(MODEL_TO_RUN != MODEL_TRANSFORMER) result = run_mlp(argc, argv);
    if(MODEL_TO_RUN != MODEL_MLP && run_transformer(epochs, train_limit, test_limit) != EXIT_SUCCESS)
        result = EXIT_FAILURE;
    return result;
}
