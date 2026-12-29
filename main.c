#include "models/MLP/MLP.h"
#include "models/Transformer/Transformer.h"
#include "data/mnist_loader.h"
#include "data/majority_ab.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

// Scegli MODEL_MLP, MODEL_TRANSFORMER oppure MODEL_ENTRAMBI.
typedef enum {MODEL_MLP, MODEL_TRANSFORMER, MODEL_ENTRAMBI} model_choice;
#define MODEL_TO_RUN  MODEL_ENTRAMBI
#define TRANSFORMER_EPOCHS 1000
// Numero di input di training da mostrare con il relativo output a fine training.
#define PRINT_FIRST_INPUTS 0
// Layer nascosti della MLP nel Transformer; per esempio {8, 4}.
static const int TRANSFORMER_HIDDEN_LAYERS[] = {4};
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

static void evaluate_transformer(transformer* model, const majority_split* split,
                                 const char* nome, int mostra_sequenze){
    node* input = get_index(model->attention, 3);
    af_array originale = NULL;
    af_retain_array(&originale, input->valore);
    double loss_totale = 0;
    int corretti = 0, baseline = 0;

    for(int i = 0; i < split->count; i++){
        af_array prossimo = NULL;
        af_retain_array(&prossimo, split->inputs[i]);
        af_release_array(input->valore);
        input->valore = prossimo;
        node* output = forward_transformer(model);
        af_array probabilita = output->valore;
        af_array loss = cross_entropy(probabilita, split->targets[i]);
        double p[MAJORITY_TOKENS * 2], valore_loss = 0;
        af_get_data_ptr(p, probabilita);
        af_get_scalar(&valore_loss, loss);
        loss_totale += valore_loss;
        int mask = split->masks[i], b_count = 0;
        for(int token = 0; token < MAJORITY_TOKENS; token++) b_count += (mask >> token) & 1;
        int atteso = b_count > MAJORITY_TOKENS / 2;
        if(mostra_sequenze){
            printf("  ");
            for(int token = 0; token < MAJORITY_TOKENS; token++)
                printf("%c%s", ((mask >> token) & 1) ? 'B' : 'A', token + 1 == MAJORITY_TOKENS ? "" : " ");
            printf(" | maggioranza: %c | predizioni: ", atteso ? 'B' : 'A');
        }
        for(int token = 0; token < MAJORITY_TOKENS; token++){
            int previsto = p[token + MAJORITY_TOKENS] > p[token];
            corretti += previsto == atteso;
            baseline += ((mask >> token) & 1) == atteso;
            if(mostra_sequenze) printf("%c%s", previsto ? 'B' : 'A', token + 1 == MAJORITY_TOKENS ? "\n" : " ");
        }
        af_release_array(loss);
    }
    int totale = split->count * MAJORITY_TOKENS;
    printf("%s: loss media %.4f | Transformer %d/%d token | solo token %d/%d\n",
           nome, loss_totale / split->count, corretti, totale, baseline, totale);
    af_release_array(input->valore);
    input->valore = originale;
}

static void print_transformer_examples(transformer* model, const majority_split* split, int count){
    if(count <= 0) return;
    if(count > split->count) count = split->count;
    node* input = get_index(model->attention, 3);
    af_array originale = NULL;
    af_retain_array(&originale, input->valore);

    printf("\nPrimi %d input di training del Transformer:\n", count);
    for(int i = 0; i < count; i++){
        af_array prossimo = NULL;
        af_retain_array(&prossimo, split->inputs[i]);
        af_release_array(input->valore);
        input->valore = prossimo;
        node* output = forward_transformer(model);
        printf("Sequenza %d: ", i + 1);
        for(int token = 0; token < MAJORITY_TOKENS; token++)
            printf("%c%s", ((split->masks[i] >> token) & 1) ? 'B' : 'A',
                   token + 1 == MAJORITY_TOKENS ? "\n" : " ");
        printf("Dimensioni ArrayFire [5 2 1 1]: 5 token, 2 colonne, ultime due dimensioni uguali a 1.\n");
        printf("Input: colonne A e B; [1, 0] = A, [0, 1] = B.\n");
        af_print_array_gen("Input Transformer", split->inputs[i], 4);
        printf("Output: probabilita' della maggioranza A e B per ciascun token.\n");
        af_print_array_gen("Output Transformer (softmax)", output->valore, 4);
    }
    af_release_array(input->valore);
    input->valore = originale;
}

static int run_transformer(int epochs, const int hidden[], int n_hidden){
    majority_data data;
    if(!majority_ab_init(&data)){
        fprintf(stderr, "[!] Impossibile creare i dati delle sequenze\n");
        return EXIT_FAILURE;
    }

    af_set_seed(42);
    transformer* model = init_transformer_graph(data.train.inputs[0], hidden, n_hidden);
    printf("Transformer: maggioranza A/B su %d token | epoche: %d\n", MAJORITY_TOKENS, epochs);
    printf("MLP: 2");
    for(int i = 0; i < n_hidden; i++) printf(" -> %d", hidden[i]);
    printf(" -> 2\n");
    printf("Prima del training:\n");
    evaluate_transformer(model, &data.train, "  Training", 0);
    evaluate_transformer(model, &data.test, "  Test", 0);
    train_loop_transformer(CROSS_ENTROPY, data.train.inputs, data.train.targets,
                           data.train.count, model, epochs);
    printf("Dopo il training:\n");
    evaluate_transformer(model, &data.train, "  Training", 0);
    evaluate_transformer(model, &data.test, "  Test", 1);
    print_transformer_examples(model, &data.train, PRINT_FIRST_INPUTS);
    free_transformer(model);
    majority_ab_free(&data);
    return EXIT_SUCCESS;
}

int main(int argc, char** argv){
    int result = EXIT_SUCCESS;
    int transformer_epochs = TRANSFORMER_EPOCHS;
    const int* hidden = TRANSFORMER_HIDDEN_LAYERS;
    int n_hidden = (int)(sizeof TRANSFORMER_HIDDEN_LAYERS / sizeof TRANSFORMER_HIDDEN_LAYERS[0]);
    int hidden_args[argc > 2 ? argc - 2 : 1];
    if(MODEL_TO_RUN == MODEL_TRANSFORMER){
        if(argc > 1 && !positive_number(argv[1], &transformer_epochs)){
            fprintf(stderr, "Uso: %s [epoche_transformer] [layer_nascosto ...]\n", argv[0]);
            return EXIT_FAILURE;
        }
        if(argc > 2){
            n_hidden = argc - 2;
            for(int i = 0; i < n_hidden; i++){
                if(!positive_number(argv[i + 2], &hidden_args[i])){
                    fprintf(stderr, "[!] Le dimensioni dei layer devono essere positive\n");
                    return EXIT_FAILURE;
                }
            }
            hidden = hidden_args;
        }
    }
    if(MODEL_TO_RUN == MODEL_MLP || MODEL_TO_RUN == MODEL_ENTRAMBI)
        if(run_mlp(argc, argv) != EXIT_SUCCESS) result = EXIT_FAILURE;
    if(MODEL_TO_RUN == MODEL_TRANSFORMER || MODEL_TO_RUN == MODEL_ENTRAMBI)
        if(run_transformer(transformer_epochs, hidden, n_hidden) != EXIT_SUCCESS) result = EXIT_FAILURE;
    return result;
}
