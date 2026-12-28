# Modelli

Questa cartella contiene una MLP per classificazione e un'implementazione iniziale di Transformer. Per costruire i nodi e capire i collegamenti tra operazioni, consulta [container](../container/README.md); per la propagazione dei gradienti, [AutoGrad](../autograd/README.md).

## Indice

- [MLP](#mlp)
  - [Dimensioni e struttura](#dimensioni-e-struttura)
  - [Funzioni della MLP](#funzioni-della-mlp)
  - [Esempio di MLP](#esempio-di-mlp)
- [Transformer](#transformer)
  - [Inizializzazione](#inizializzazione)
  - [Forward](#forward)
  - [Training](#training)
  - [Esempio di Transformer](#esempio-di-transformer)
  - [Limiti del Transformer](#limiti-del-transformer)
- [Memoria e durata dei risultati](#memoria-e-durata-dei-risultati)
- [Test e moduli collegati](#test-e-moduli-collegati)

## MLP

La MLP in [MLP.c](MLP/MLP.c) è una rete di livelli densi. Ogni livello calcola `input × peso + bias`; i livelli nascosti possono usare ReLU e l'uscita può usare ReLU o softmax. L'input ha una riga per esempio e una colonna per feature; con softmax l'output ha una riga per esempio e una colonna per classe.

### Dimensioni e struttura

`init_graph` riceve un puntatore al primo layer successivo all'input e il numero di layer da creare. **Legge la dimensione dell'input tramite `layers[-1]`**, quindi il puntatore deve avere un elemento valido immediatamente prima:

```c
int dimensioni[] = {2, 3, 2};  // input, layer nascosto, output
vector* modello = init_graph(&dimensioni[1], 2, input);
```

Qui vengono creati i pesi `2 × 3` e `3 × 2`, con bias `1 × 3` e `1 × 2`. Passare `dimensioni` anziché `&dimensioni[1]` renderebbe `layers[-1]` un accesso fuori dall'array. `input` può essere `NULL` durante l'inizializzazione, ma deve contenere una matrice valida prima del forward.

Il vettore restituito contiene `[peso, bias, ..., input]`. Le operazioni del forward sono nodi collegati a questi nodi iniziali; non vengono inserite nel vettore del modello.

### Funzioni della MLP

Le dichiarazioni sono in [MLP.h](MLP/MLP.h).

| Funzione | Funzionamento |
| --- | --- |
| `init_graph(layers, nlayers, input)` | Inizializza pesi, bias e nodo input. I pesi usano `init_weights`, i bias partono da zero. Conserva un proprio handle dell'input, se presente. |
| `forward_mlp(graph, activation, output)` | Libera le operazioni e i gradienti precedenti, crea i livelli e restituisce il nodo d'uscita. `activation` seleziona ReLU nei layer nascosti; `output` seleziona `RELU` o `SOFTMAX` per l'uscita. |
| `train_mlp(loss, target, graph, activation, output)` | Esegue forward, cross entropy, backward e aggiornamento di pesi e bias. La loss disponibile è `CROSS_ENTROPY`; per la classificazione usa `SOFTMAX` in uscita. |
| `train_loop(loss, target, graph, activation, epochs, batch_size)` | Esegue `train_mlp` con `SOFTMAX` in uscita per ogni batch e ogni epoca, mantenendo l'ordine degli esempi. L'ultimo batch può essere più piccolo; al termine ripristina l'input completo e pulisce le operazioni dell'ultimo batch. Con `epochs <= 0` non esegue aggiornamenti. |
| `_update_weights(graph)` | Aggiorna pesi e bias usando i gradienti già presenti e SGD con learning rate fisso `0.01`. `train_mlp` lo chiama già. |
| `_clear_mlp(graph)` | Libera operazioni e gradienti raggiungibili dal modello, conservando nodi iniziali e valori. |
| `_free_mlp(graph)` | Pulisce le operazioni e libera anche valori, nodi iniziali e vettore del modello. |

Per `train_loop`, input e target devono avere lo stesso numero di righe; il target contiene le classi e `batch_size` deve essere positivo. Le righe percorrono il dataset nello stesso ordine a ogni epoca.

### Esempio di MLP

L'esempio crea una rete `2 → 3 → 2`, la allena e stampa le probabilità. I buffer di ArrayFire sono disposti per colonne.

```c
#include "models/MLP/MLP.h"

void esempio_mlp(void){
    int dimensioni[] = {2, 3, 2};
    dim_t forma[] = {2, 2};
    double dati_input[] = {0.2, 0.5, 0.8, 0.1};
    double dati_target[] = {1.0, 0.0, 0.0, 1.0};
    af_array input = NULL, target = NULL;
    af_create_array(&input, dati_input, 2, forma, f64);
    af_create_array(&target, dati_target, 2, forma, f64);

    vector* modello = init_graph(&dimensioni[1], 2, input);
    train_loop(CROSS_ENTROPY, target, modello, RELU, 10, 1);
    node* output = forward_mlp(modello, RELU, SOFTMAX);
    stampa_matrice(output->valore);

    _free_mlp(modello);
    af_release_array(input);
    af_release_array(target);
}
```

## Transformer

[Transformer.c](Transformer/Transformer.c) fornisce inizializzazione, forward e un passo di training con **una sola testa di self-attention**, seguita dalla MLP esistente. L'input è una matrice `[token, d_model]`: ogni riga è un token e ogni colonna una feature.

### Inizializzazione

```c
transformer* init_transformer_graph(af_array input,
                                    const int hidden_layers[], int n_hidden);
```

La funzione legge `d_model` dall'input e restituisce una struttura con:

- `attention`: `[W_q, W_k, W_v, input, scala]`, dove i tre pesi sono `d_model × d_model` e `scala` è lo scalare `sqrt(d_model)`;
- `mlp`: una MLP con dimensioni `[d_model, hidden_layers..., d_model]`. I suoi pesi e bias vengono inizializzati da `init_graph`.

Il nodo input della MLP è inizialmente `NULL`: viene riempito dal forward con il valore dell'attenzione. Per nessun layer nascosto, passa `NULL` e `0`. L'input e le dimensioni forniti devono essere validi: questa inizializzazione non controlla gli argomenti o l'esito delle allocazioni.

### Forward

```c
node* forward_transformer(transformer* model);
```

La funzione pulisce le precedenti operazioni dell'attenzione e costruisce:

```text
Q = input × W_q       K = input × W_k       V = input × W_v
attenzione = softmax((Q × Kᵀ) / sqrt(d_model)) × V
output = forward della MLP(attenzione, RELU)
```

La softmax dell'attenzione opera lungo le colonne di ogni riga. L'output dell'attenzione ha forma `[token, d_model]` ed è collegato al nodo input della MLP, così il backward può attraversare entrambi i grafi. `forward_transformer` chiama `forward_mlp` con ReLU sia nei layer nascosti sia all'uscita. Il nodo restituito appartiene al grafo della MLP e viene invalidato dal successivo forward, training o dalla liberazione del modello.

### Training

```c
void train_transformer(loss_fun loss, af_array target, transformer* model);
```

Ogni chiamata esegue un forward sull'intero input del modello. Applica poi una softmax all'uscita ReLU, calcola la `CROSS_ENTROPY`, esegue il backward e aggiorna i pesi dell'attenzione e della MLP con SGD e learning rate `0.01`. Il `target` deve avere la stessa forma dell'output, `[token, d_model]`. Per più passi si può chiamare ripetutamente la funzione; non è previsto un ciclo di mini-batch per il Transformer.

### Esempio di Transformer

```c
#include "models/Transformer/Transformer.h"

void esempio_transformer(void){
    dim_t forma[] = {2, 3};  // Due token, tre feature
    double dati[] = {1, 4, 2, 5, 3, 6};  // Per colonne
    int nascosti[] = {8, 4};
    af_array input = NULL;
    af_create_array(&input, dati, 2, forma, f64);

    transformer* modello = init_transformer_graph(input, nascosti, 2);
    node* output = forward_transformer(modello);
    stampa_matrice(output->valore);

    free_transformer(modello);
    af_release_array(input);
}
```

### Limiti del Transformer

L'implementazione attuale non aggiunge multi-head attention, maschere, connessioni residue o normalizzazione dei layer. Le verifiche numeriche del training coprono il caso descritto nel [README dei test](../tests/README.md), non tutti i possibili grafi e dati.

## Memoria e durata dei risultati

`init_graph` e `init_transformer_graph` trattengono un proprio handle dell'input: il chiamante deve comunque rilasciare quello originale. I target passati al training restano di proprietà del chiamante.

Il nodo restituito dal forward appartiene al grafo: non usarlo dopo una nuova chiamata che pulisce quel grafo o dopo la sua liberazione. Per conservare la matrice oltre quel momento, trattieni o copia il suo handle ArrayFire e rilascialo quando non serve più. `train_mlp`, `forward_mlp` e `train_loop` con almeno un'epoca possono invalidare i risultati precedenti della MLP.

Per il Transformer usa `free_transformer`: pulisce il grafo collegato e libera entrambi i vettori e la struttura. Non liberare separatamente i vettori con `_free_mlp` quando i grafi sono collegati.

## Test e moduli collegati

I casi verificati e il comando `make test` sono descritti nel [README dei test](../tests/README.md). Il [README principale](../README.md) contiene setup, compilazione, convenzioni delle matrici e uso del programma MNIST.
