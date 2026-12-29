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
- [Come leggere l'output del programma](#come-leggere-loutput-del-programma)
  - [Output della MLP su MNIST](#output-della-mlp-su-mnist)
  - [Output del Transformer su A e B](#output-del-transformer-su-a-e-b)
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

Per configurare la MLP su MNIST dal programma principale, vedi il [README principale](../README.md#mlp-mnist).

### Funzioni della MLP

Le dichiarazioni sono in [MLP.h](MLP/MLP.h).

| Funzione | Funzionamento |
| --- | --- |
| `init_graph(layers, nlayers, input)` | Inizializza pesi, bias e nodo input. I pesi usano `init_weights`, i bias partono da zero. Conserva un proprio handle dell'input, se presente. |
| `forward_mlp(graph, activation, output)` | Libera le operazioni e i gradienti precedenti, crea i livelli e restituisce il nodo d'uscita. `activation` seleziona ReLU nei layer nascosti; `output` seleziona `RELU` o `SOFTMAX` per l'uscita. |
| `train_mlp(loss, target, graph, activation, output)` | Esegue forward, cross entropy, backward e aggiornamento di pesi e bias. La loss disponibile è `CROSS_ENTROPY`; per la classificazione usa `SOFTMAX` in uscita. |
| `train_loop(loss, target, graph, activation, epochs, batch_size)` | Esegue `train_mlp` con `SOFTMAX` in uscita per ogni batch e ogni epoca, mantenendo l'ordine degli esempi. L'ultimo batch può essere più piccolo; al termine ripristina l'input completo e pulisce le operazioni dell'ultimo batch. Con `epochs <= 0` non esegue aggiornamenti. |
| `_update_weights(graph)` | Aggiorna pesi e bias usando i gradienti già presenti e SGD con learning rate fisso `0.01`. `train_mlp` lo chiama già. |

La pulizia e la liberazione del grafo sono fornite dal modulo condiviso [graph_cleanup](../container/graph_cleanup.h), descritto nella sezione [Memoria e durata dei risultati](#memoria-e-durata-dei-risultati).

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

    free_graph(modello);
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
- `mlp`: una MLP con dimensioni `[d_model, hidden_layers..., d_model]`. I suoi pesi e bias vengono inizializzati da `init_graph`;
- `layer_norm`: i due parametri `γ` delle RMSNorm, uno per ciascuna normalizzazione, di forma `1 × d_model` e inizializzati a 1.

Il nodo input della MLP è inizialmente `NULL`: viene riempito dal forward con il risultato della prima normalizzazione. Per nessun layer nascosto, passa `NULL` e `0`. L'input e le dimensioni forniti devono essere validi: questa inizializzazione non controlla gli argomenti o l'esito delle allocazioni.

### Forward

```c
node* forward_transformer(transformer* model);
```

La funzione pulisce le precedenti operazioni dell'attenzione e costruisce:

```text
Q = input × W_q       K = input × W_k       V = input × W_v
attenzione = softmax((Q × Kᵀ) / sqrt(d_model)) × V
H = RMSNorm(input + attenzione) ⊙ gamma1
M = forward della MLP(H, RELU, RELU)
output = softmax(RMSNorm(H + M) ⊙ gamma2)
```

La softmax dell'attenzione opera lungo le colonne di ogni riga. Dopo l'attenzione e dopo la MLP sono presenti una connessione residuale e una RMSNorm; il risultato della prima normalizzazione è collegato all'input della MLP. La softmax finale produce l'output `[token, d_model]`. Il nodo restituito appartiene al grafo e viene invalidato dal successivo forward, training o dalla liberazione del modello.

### Training

```c
void train_transformer(loss_fun loss, af_array target, transformer* model);
void train_loop_transformer(loss_fun loss, const af_array inputs[],
                            const af_array targets[], int n_sequences,
                            transformer* model, int epochs);
```

`train_transformer` esegue un forward sull'intero input del modello, calcola la `CROSS_ENTROPY` sull'output softmax, esegue il backward e aggiorna i parametri dell'attenzione, della MLP e delle RMSNorm con SGD e learning rate `0.01`. Il `target` deve avere la stessa forma dell'output, `[token, d_model]`.

`train_loop_transformer` ripete questo passo per ogni coppia `inputs[i]` e `targets[i]` e per il numero di epoche indicato. Le sequenze sono percorse sempre nello stesso ordine; ogni sequenza è un passo di aggiornamento. Al termine ripristina l'input iniziale e libera il grafo temporaneo. Con zero epoche o nessuna sequenza non aggiorna i pesi, ma esegue comunque la pulizia del grafo. Il chiamante resta proprietario degli array passati. L'esempio eseguibile sulla maggioranza nelle sequenze A/B è descritto nel [README principale](../README.md#transformer-maggioranza-ab).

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

L'implementazione attuale non aggiunge multi-head attention o maschere. Usa RMSNorm, non la LayerNorm con sottrazione della media. Le verifiche numeriche del training coprono il caso descritto nel [README dei test](../tests/README.md), non tutti i possibili grafi e dati.

## Come leggere l'output del programma

Il programma in [main.c](../main.c) stampa risultati diversi a seconda del modello scelto all'inizio del file. La scelta e i comandi sono descritti nel [README principale](../README.md#modulo-main-mlp-e-transformer).

### Output della MLP su MNIST

Un'esecuzione con 4 esempi di training, 4 di test, un'epoca e batch da 2 può mostrare:

```text
MNIST: 4 esempi di training, 4 di test
MLP: 784 -> 64 -> 10 | epoche: 1 | batch: 2
Epoca 1/1
  Training - Loss: 1.8318  |  Accuratezza: 50.00% (2/4 esempi corretti)
  Test - Loss: 2.3074  |  Accuratezza: 25.00% (1/4 esempi corretti)
```

- `784 -> 64 -> 10` indica le feature di ingresso, i neuroni nascosti e le dieci classi di cifre in uscita. `batch: 2` indica che ogni aggiornamento usa al massimo due esempi.
- `Epoca 1/1` indica che è terminato un passaggio sul training. Subito dopo, il programma valuta i pesi aggiornati sia sul training sia sul test, senza eseguire ulteriori aggiornamenti.
- `Loss` è la cross entropy media sugli esempi del relativo insieme: valori più bassi indicano predizioni più vicine ai target secondo questa misura.
- `Accuratezza` è la percentuale di cifre per cui la classe con probabilità più alta coincide con l'etichetta. `2/4`, per esempio, significa due predizioni corrette su quattro immagini.

Le righe `Training` e `Test` si riferiscono a insiemi diversi. I valori mostrati sono un esempio: dipendono dagli esempi, dalle epoche e dalla configurazione usata.

### Output del Transformer su A e B

Con la configurazione iniziale, il programma allena il Transformer sul compito di maggioranza e stampa un riepilogo prima e dopo il training. Per esempio, dopo 1000 epoche può mostrare:

```text
Transformer: maggioranza A/B su 5 token | epoche: 1000
MLP: 2 -> 4 -> 2
Dopo il training:
  Training: loss media 0.0005 | Transformer 120/120 token | solo token 86/120
  B B A A A | maggioranza: A | predizioni: A A A A A
  ...
  Test: loss media 0.0010 | Transformer 40/40 token | solo token 24/40
```

- `MLP: 2 -> 4 -> 2` indica due feature per token, quattro neuroni nascosti e due valori d'uscita per token: uno per la classe A e uno per la classe B.
- `Training` e `Test` riportano rispettivamente i risultati sulle 24 sequenze usate per aggiornare i pesi e sulle 8 sequenze tenute fuori dal training. Ogni sequenza contiene 5 token: per questo i totali sono 120 e 40.
- `Transformer 40/40 token` conta quante predizioni individuali coincidono con la maggioranza attesa. Il modello riceve tutta la sequenza e produce una matrice `5 × 2`: per ogni token ci sono le probabilità softmax di A e B. Il programma sceglie la classe più alta per ogni riga. Nella sequenza `B B A A A`, per esempio, prevale A e tutte e cinque le risposte corrette sono A.
- `solo token 24/40` è il risultato di una regola di confronto: a ogni posizione prende il token che si trova **in quella posizione** e risponde con la stessa lettera. Non usa sempre il primo token, non guarda gli altri e non è un secondo modello addestrato. Non fornisce un input diverso al Transformer.
- `loss media` è la cross entropy media sulle sequenze dell'insieme, calcolata sulle probabilità restituite da `forward_transformer`.

Il test usa sequenze distinte da quelle di training, ma sono permutazioni di configurazioni già viste. Il risultato non dimostra che il modello funzioni con lunghezze o distribuzioni diverse. I numeri possono cambiare se si modificano layer o epoche.

Per la configurazione della stampa dei primi esempi, vedi il [README principale](../README.md#modulo-main-mlp-e-transformer). La MLP mostra l'immagine in forma testuale, l'input `1 × 784` e l'output `1 × 10` di probabilità; il Transformer mostra le lettere A/B e le matrici `5 × 2` di input e probabilità softmax. La stampa spiega anche le quattro dimensioni mostrate da ArrayFire, per esempio `[5 2 1 1]`.

Per capire `solo token`, considera una sequenza del test:

```text
Sequenza:            B B A A A
Risposta attesa:     A A A A A
Transformer:         A A A A A   → 5 risposte corrette su 5
Risposta solo token: B B A A A   → 3 risposte corrette su 5
```

La regola copia ciascun token nella posizione corrispondente; i primi due risultati sono quindi sbagliati perché la maggioranza è A. Il conteggio `24/40` somma le risposte corrette sulle otto sequenze di test. Il Transformer riceve invece tutti i cinque vettori dei token e può usare l'attenzione per combinarne le informazioni. A e B sono rappresentati dai vettori fissi `[1, 0]` e `[0, 1]`: in questo esempio non c'è un livello di embedding appreso.

## Memoria e durata dei risultati

Le funzioni condivise in [graph_cleanup.c](../container/graph_cleanup.c) gestiscono la pulizia dei grafi della MLP e del Transformer:

- `clear_graph(graph)` libera le operazioni temporanee raggiungibili dai nodi del vettore, rilascia i gradienti e i collegamenti e resetta lo stato del backward, conservando i nodi nel vettore e i loro valori.
- `free_graph(graph)` esegue la stessa pulizia e libera anche i nodi conservati, i loro valori e il vettore allocato dinamicamente.

Quando più parti di un modello condividono un grafo, tutti i nodi iniziali da conservare devono essere inclusi nel vettore passato a `clear_graph`. Il Transformer li raccoglie prima della pulizia.

`init_graph` e `init_transformer_graph` trattengono un proprio handle dell'input: il chiamante deve comunque rilasciare quello originale. I target passati al training restano di proprietà del chiamante.

Il nodo restituito dal forward appartiene al grafo: non usarlo dopo una nuova chiamata che pulisce quel grafo o dopo la sua liberazione. Per conservare la matrice oltre quel momento, trattieni o copia il suo handle ArrayFire e rilascialo quando non serve più. `train_mlp`, `forward_mlp` e `train_loop` con almeno un'epoca possono invalidare i risultati precedenti della MLP.

Per il Transformer usa `free_transformer`: pulisce il grafo collegato e libera i vettori di attenzione, MLP e normalizzazione e la struttura. Non liberare separatamente i vettori con `free_graph` quando i grafi sono collegati.

## Test e moduli collegati

I casi verificati e il comando `make test` sono descritti nel [README dei test](../tests/README.md). Il [README principale](../README.md) contiene setup, compilazione, convenzioni delle matrici e uso del programma MNIST.
