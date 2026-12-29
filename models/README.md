# Modelli

I due modelli usano la stessa MLP e costruiscono i nodi durante il forward. Cambia il significato delle righe e quindi ciò che il modello può imparare da ciascun input.

| Modello | Una riga di input | Come interagiscono le righe | Un aggiornamento SGD |
| --- | --- | --- | --- |
| MLP su MNIST | 784 pixel di un'immagine | Ogni immagine attraversa gli stessi livelli densi in modo indipendente | Un mini-batch di immagini |
| Transformer su MNIST | 49 pixel e la posizione di una patch | La self-attention combina i valori delle patch della stessa immagine | Un’immagine con un target per patch |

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
- [Come leggere l'output del programma](#come-leggere-loutput-del-programma)
  - [Output della MLP su MNIST](#output-della-mlp-su-mnist)
  - [Output del Transformer su MNIST](#output-del-transformer-su-mnist)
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

Per ogni livello con `D` ingressi, `init_weights` estrae pesi da una normale standard e li moltiplica per `sqrt(2/D)`. I bias partono da zero. [Inizializzazione dei pesi](../container/graph.c)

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


## Transformer

[Transformer.c](Transformer/Transformer.c) fornisce inizializzazione, forward e un passo di training con **una sola testa di self-attention**, seguita dalla MLP esistente. L'input è una matrice `[token, d_model]`: ogni riga è un token e ogni colonna una feature.

### Inizializzazione

```c
transformer* init_transformer_graph(af_array input,
                                    const int hidden_layers[], int n_hidden, int n_outputs);
```

La funzione legge `d_model` dall'input e restituisce una struttura con:

- `attention`: `[W_q, W_k, W_v, input, scala]`, dove i tre pesi sono `d_model × d_model` e `scala` è lo scalare `sqrt(d_model)`;
- `mlp`: una MLP con dimensioni `[d_model, hidden_layers..., d_model]`. I suoi pesi e bias vengono inizializzati da `init_graph`;
- `output_projection`: pesi e bias della proiezione da `d_model` a `n_outputs`, sempre presenti;
- `layer_norm`: i due parametri `γ` delle RMSNorm, uno per ciascuna normalizzazione, di forma `1 × d_model` e inizializzati a 1.

Il nodo input della MLP è inizialmente `NULL`: viene riempito dal forward con il risultato della prima normalizzazione. Per nessun layer nascosto, passa `NULL` e `0`. L'input e le dimensioni forniti devono essere validi.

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
Z = RMSNorm(H + M) ⊙ gamma2
output = softmax(Z × W_o + b_o)
```

Nell'esperimento MNIST, le 16 patch sono rappresentate da 50 feature ciascuna.

| Valore | Forma | Come leggere la riga della patch `i` |
| --- | --- | --- |
| `Q`, `K`, `V` | `16 × 50` ciascuna | Tre proiezioni apprese della stessa patch |
| `softmax(Q × Kᵀ / √50)` | `16 × 16` | Il valore in colonna `j` indica quanto pesa la patch `j` per la patch `i` |
| `attenzione` | `16 × 50` | Somma delle righe di `V`, pesate con i coefficienti della riga `i` |
| `Z × W_o + b_o` | `16 × 10` | Dieci punteggi per patch prima della softmax. Il peso `W_o` ha forma `50 × 10` e il bias `b_o` ha forma `1 × 10`. |
| `output` | `16 × 10` | Probabilità delle dieci cifre per la patch `i` |

La prima somma residuale aggiunge all'attenzione le feature di partenza. La RMSNorm divide ogni riga per `sqrt(media(x²) + 1e-5)`, poi un prodotto elemento per elemento applica una scala allenabile per colonna. Il risultato `H` alimenta sia la MLP sia la seconda somma residuale. La seconda RMSNorm ha una propria scala. [Normalizzazione per riga](../normalization/norm.c)

Nel codice il nodo input della MLP trattiene un handle al valore di `H`. Dopo `forward_mlp`, `add_child` collega `H` a quel nodo input. Questo ordine permette alla MLP di pulire le proprie operazioni precedenti e al backward di risalire dalla MLP fino all'attenzione.

### Training

```c
void train_transformer(loss_fun loss, af_array target, transformer* model);
void train_loop_transformer(loss_fun loss, const af_array inputs[],
                            const af_array targets[], int n_sequences,
                            transformer* model, int epochs);
```

`train_transformer` esegue un forward sull'intero input del modello, calcola la `CROSS_ENTROPY` sull'output softmax, esegue il backward e aggiorna i parametri dell'attenzione, della MLP, delle RMSNorm e della proiezione finale con SGD e learning rate `0.01`. Il `target` deve avere la stessa forma dell'output, `[token, n_outputs]`.

`train_loop_transformer` ripete questo passo per ogni coppia `inputs[i]` e `targets[i]` e per il numero di epoche indicato. Le sequenze sono percorse sempre nello stesso ordine; ogni sequenza è un passo di aggiornamento. Al termine ripristina l'input iniziale e libera il grafo temporaneo. Con zero epoche o nessuna sequenza non aggiorna i pesi, ma esegue comunque la pulizia del grafo. Il chiamante resta proprietario degli array passati. L'esempio MNIST usa invece un ciclo nel `main` che chiama `train_transformer` per ogni immagine. I confronti sono descritti nel [README principale](../README.md#transformer-su-patch-mnist).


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

### Output del Transformer su MNIST

Seleziona `MODEL_TRANSFORMER` in [main.c](../main.c). Un'esecuzione di verifica con un'epoca, 50 immagini di training e 20 di test si avvia con:

```bash
make build
./frame_work 1 50 20
```

Con la configurazione corrente e seed 42, un'esecuzione ha prodotto:

```text
Attenzione appresa | test 4/20 immagini (20.00%)
Modello appreso con attenzione spenta | test 4/20 immagini (20.00%)
Attenzione uniforme | test 4/20 immagini (20.00%)
Patch indipendenti | test 4/20 immagini (20.00%)
```

Ogni riga riporta un conteggio di **immagini**, non di patch. Per esempio, `4/20 immagini (20.00%)` indica quattro cifre riconosciute correttamente su venti immagini di test. Il numero di immagini effettive può essere inferiore al limite richiesto se il file ne contiene meno. Il programma stampa le righe nell'ordine mostrato, quando termina la valutazione di ciascuna condizione.

Per classificare una singola immagine, il Transformer produce 16 righe di dieci probabilità, una per patch. Il programma somma le 16 probabilità di ciascuna cifra e sceglie la somma più alta.

Le quattro righe confrontano tre modelli addestrati separatamente sullo stesso training set, nello stesso ordine e inizializzati con seed 42:

- **Attenzione appresa** usa il Transformer completo, con proiezioni Q, K e V allenabili. È il risultato di riferimento.
- **Modello appreso con attenzione spenta** valuta lo stesso modello della prima riga dopo aver azzerato V. Il confronto con la prima riga mostra quanto le sue predizioni dipendono dal contributo dell'attenzione.
- **Attenzione uniforme** usa un modello addestrato separatamente con i pesi di Q e K azzerati. Ogni patch assegna a tutte le 16 patch lo stesso peso `1/16`; V resta allenabile. Il confronto con l'attenzione appresa misura l'effetto dei pesi di attenzione dipendenti dall'input in questa configurazione.
- **Patch indipendenti** usa un terzo modello, con V azzerata prima di ogni passo di training e durante il test. Ogni patch viene elaborata separatamente e le probabilità vengono combinate nella predizione finale.

I valori dell'esempio sono uguali: questa piccola prova verifica l'esecuzione e non evidenzia differenze di accuratezza. I risultati possono variare con dati, epoche e configurazione. Il [README principale](../README.md#transformer-su-patch-mnist) descrive i parametri predefiniti e l'obiettivo dell'esperimento.

## Memoria e durata dei risultati

Le funzioni condivise in [graph_cleanup.c](../container/graph_cleanup.c) gestiscono la pulizia dei grafi della MLP e del Transformer:

- `clear_graph(graph)` libera le operazioni temporanee raggiungibili dai nodi del vettore, rilascia i gradienti e i collegamenti e resetta lo stato del backward, conservando i nodi nel vettore e i loro valori.
- `free_graph(graph)` esegue la stessa pulizia e libera anche i nodi conservati, i loro valori e il vettore allocato dinamicamente.

Quando più parti di un modello condividono un grafo, tutti i nodi iniziali da conservare devono essere inclusi nel vettore passato a `clear_graph`. Il Transformer li raccoglie prima della pulizia.

`init_graph` e `init_transformer_graph` trattengono un proprio handle dell'input: il chiamante deve comunque rilasciare quello originale. I target passati al training restano di proprietà del chiamante.

Il nodo restituito dal forward appartiene al grafo: non usarlo dopo una nuova chiamata che pulisce quel grafo o dopo la sua liberazione. Per conservare la matrice oltre quel momento, trattieni o copia il suo handle ArrayFire e rilascialo quando non serve più. `train_mlp`, `forward_mlp` e `train_loop` con almeno un'epoca possono invalidare i risultati precedenti della MLP.

Per il Transformer usa `free_transformer`: pulisce il grafo collegato e libera i vettori di attenzione, MLP, normalizzazione e proiezione finale e la struttura. Non liberare separatamente i vettori con `free_graph` quando i grafi sono collegati.

## Test e moduli collegati

I casi verificati e il comando `make test` sono descritti nel [README dei test](../tests/README.md). Il [README principale](../README.md) contiene setup, compilazione, convenzioni delle matrici e uso del programma MNIST.
