# DeepLearning_FrameWork

## Indice

- [README dei moduli](#readme-dei-moduli)
- [Setup ed esecuzione](#setup-ed-esecuzione)
  - [Windows](#windows)
  - [Linux](#linux)
  - [Configurare AF_DIR](#configurare-af_dir)
  - [Dataset MNIST](#dataset-mnist)
  - [Cosa succede all'avvio](#cosa-succede-allavvio)
- [Panoramica e struttura](#panoramica-e-struttura)
- [Matrici e convenzioni](#matrici-e-convenzioni)
- [Modulo general](#modulo-general)
- [Modulo container: grafo e vettori](#modulo-container-grafo-e-vettori)
- [Modulo AutoGrad: backpropagation](#modulo-autograd-backpropagation)
- [Modulo activation_functions](#modulo-activation_functions)
- [Modulo loss](#modulo-loss)
- [Modulo optimizers](#modulo-optimizers)
- [Modulo models/MLP](#modulo-modelsmlp)
- [Modulo main: test e MNIST](#modulo-main-test-e-mnist)
- [Modulo setup: Makefile e scripts](#modulo-setup-makefile-e-scripts)
- [Memoria e limiti attuali](#memoria-e-limiti-attuali)

> [!NOTE]
> I **test**, il **caricamento dei dati**, il **`main`**, il **Makefile** e gli **script** sono stati realizzati con l'aiuto dell'intelligenza artificiale. Il **resto del codice è stato scritto a mano**, con un utilizzo minimo dell'AI. Il progetto ha uno **scopo didattico**: approfondire la backpropagation tramite AutoGrad e la costruzione da zero di reti neurali.

## README dei moduli

| README | Contenuto |
| --- | --- |
| [container](container/README.md) | Vettori, nodi, collegamenti e gestione della memoria |
| [AutoGrad](autograd/README.md) | Ipotesi sulle matrici, backward e significato dei gradienti |
| [Test](tests/README.md) | Grafi verificati, controlli numerici e comando per eseguire i test |

## Setup ed esecuzione

Esegui i comandi dalla cartella principale del progetto. Il programma usa C17 e il backend **CPU** di ArrayFire, collegato con `-lafcpu`.

Servono GCC a 64 bit, GNU Make e ArrayFire. Per scaricare ArrayFire con gli script serve anche `curl`. Gli script scaricano gli installer ufficiali **3.10.0 per x64** in `deps/downloads`; l'installazione va eseguita separatamente.

### Windows

1. Installa GCC a 64 bit, ad esempio tramite MSYS2 UCRT64, e GNU Make. Rendi disponibili `gcc` e `make` nel `PATH`.
2. Scarica ArrayFire:

   ```powershell
   make setup-windows
   ```

3. Avvia l'installer scaricato:

   ```powershell
   & ".\deps\downloads\ArrayFire-v3.10.0-Windows-x64.exe"
   ```

4. Installa ArrayFire e riapri il terminale. Il percorso standard è `C:/Program Files/ArrayFire/v3`. Se le DLL non vengono trovate, configura il terminale corrente:

   ```powershell
   $env:AF_PATH = "C:\Program Files\ArrayFire\v3"
   $env:Path = "$env:AF_PATH\lib;$env:Path"
   ```

5. Compila e avvia:

   ```powershell
   make build
   .\frame_work
   ```

La cartella `lib` contiene le DLL di ArrayFire e delle sue dipendenze. [Documentazione Windows di ArrayFire](https://arrayfire.org/docs/using_on_windows.htm).

### Linux

Su Debian/Ubuntu puoi installare gli strumenti di compilazione e download con:

```bash
sudo apt update
sudo apt install build-essential curl
```

Scarica e installa ArrayFire:

```bash
make setup-linux
sudo bash deps/downloads/ArrayFire-v3.10.0-Linux-x64.sh --include-subdir --prefix=/opt
```

Il Makefile rileva automaticamente sia `/opt/arrayfire` sia la cartella `/opt/ArrayFire-3.10.0-Linux` creata dall'installer. Compila e avvia:

```bash
make build
./frame_work
```

Su Linux il Makefile incorpora nell'eseguibile un `RPATH` assoluto verso `AF_LIB_DIR`, usato anche per le dipendenze indirette nella stessa cartella. Non serve impostare `LD_LIBRARY_PATH` per quella cartella. Se hai già compilato il programma con il vecchio Makefile, esegui `make rebuild` per aggiornare l'eseguibile.

Per eventuali dipendenze di sistema aggiuntive, consulta le [istruzioni di installazione ArrayFire](https://arrayfire.org/docs/installing.htm).

### Configurare AF_DIR

`AF_DIR` indica dove è installato ArrayFire. La cartella deve contenere `include` e una cartella per le librerie, `lib` oppure `lib64`.

Il Makefile cerca il percorso in questo ordine:

1. Il valore di `AF_DIR` passato al comando `make`.
2. Il valore di `AF_DIR` definito nell'ambiente.
3. Il valore di `AF_PATH` definito nell'ambiente.
4. Il percorso standard: `C:/Program Files/ArrayFire/v3` su Windows; su Linux, `/opt/arrayfire` oppure `/opt/ArrayFire-3.10.0-Linux`, se presente.

Se ArrayFire è installato altrove, specifica il percorso quando compili:

```bash
make build AF_DIR="/home/mario/arrayfire"
```

Su Windows, un esempio di percorso è `D:/Librerie/ArrayFire`. `AF_LIB_DIR` indica invece la cartella delle librerie: il Makefile sceglie `lib64` se trova lì `libafcpu.so`, altrimenti usa `lib`. Puoi anche impostarla esplicitamente:

```bash
make build AF_DIR="/home/mario/arrayfire" AF_LIB_DIR="/home/mario/arrayfire/lib64"
```

Su Windows, la cartella delle DLL deve essere presente anche nel `PATH`. Su Linux, il Makefile inserisce nell'eseguibile il percorso di `AF_LIB_DIR` per trovare le librerie a runtime. Se sposti ArrayFire, ricompila indicando il nuovo percorso con `make rebuild`.

### Dataset MNIST

Il percorso MNIST di `main.c` legge immagini ed etichette da `data/mnist`. Servono questi quattro file **non compressi**:

| File | Contenuto |
| --- | --- |
| `train-images-idx3-ubyte` | Immagini di training |
| `train-labels-idx1-ubyte` | Etichette di training |
| `t10k-images-idx3-ubyte` | Immagini di test |
| `t10k-labels-idx1-ubyte` | Etichette di test |

Se disponi dei file `.gz`, estraili mantenendo questi nomi: il programma non li scarica e non li decomprime. Sono disponibili nel mirror usato da [Torchvision per MNIST](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py):

- [Immagini di training](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz) e [relative etichette](https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz).
- [Immagini di test](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz) e [relative etichette](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz).

Ogni immagine `28 × 28` viene trasformata in una riga di **784 feature**. I valori dei pixel vengono divisi per `255`; il target identifica una delle 10 classi.

### Cosa succede all'avvio

`make test` esegue i test separatamente e non avvia il training. `make build` compila soltanto. Avviando `frame_work` parte invece il training MNIST, seguito da una valutazione sui set di training e test dopo ogni epoca.

Se Windows non riesce a sovrascrivere `frame_work`, chiudi l'eventuale programma già in esecuzione prima di ricompilare.

## Panoramica e struttura

Il progetto è un framework didattico scritto in C. ArrayFire gestisce le matrici; gli altri moduli costruiscono il grafo, calcolano i gradienti e aggiornano i parametri della MLP.

| Percorso | Responsabilità |
| --- | --- |
| [general.h](general.h) | Tipi e funzioni comuni |
| [container](container/README.md) | Nodi del grafo e vettori di puntatori |
| [autograd](autograd/README.md) | Backpropagation e calcolo dei gradienti |
| [activation_functions](activation_functions/activation_function.c) | ReLU, softmax e relative derivate |
| [loss](loss/loss.c) | Cross entropy e derivata |
| [optimizers](optimizers/optimizer.c) | Aggiornamento dei parametri con SGD |
| [models/MLP](models/MLP/MLP.c) | Creazione, forward e training della rete |
| [main.c](main.c), [data/mnist_loader.c](data/mnist_loader.c) | Configurazione, caricamento e training MNIST |
| [tests](tests/README.md) | Test delle operazioni, dei grafi e dei mini-batch |
| [Makefile](Makefile), [scripts](scripts) | Compilazione e download di ArrayFire |

Il legame tra i moduli è questo:

```mermaid
flowchart TD
    MAIN["main: dati e training"] --> MLP["MLP: costruisce la rete"]
    MLP --> GRAPH["container: nodi e grafo"]
    MLP --> BACK["AutoGrad: gradienti"]
    MLP --> SGD["Optimizer: aggiorna i parametri"]
    GRAPH --> ACT["ReLU e softmax"]
    GRAPH --> LOSS["Cross entropy"]
    BACK --> ACT
    BACK --> LOSS
    GRAPH --> AF["ArrayFire: operazioni sulle matrici"]
    BACK --> AF
    SGD --> AF
```

## Matrici e convenzioni

Nella matrice di **input**, ogni riga è un esempio e ogni colonna è una feature. Nella matrice di **uscita**, ogni riga è ancora un esempio, mentre le colonne rappresentano le classi.

Indichiamo con `N` il numero di esempi, con `D` il numero di feature, con `H` i neuroni di un livello e con `C` le classi.

| Matrice | Dimensioni | Significato |
| --- | --- | --- |
| `X` | `N × D` | Input: `N` esempi, ciascuno con `D` feature |
| `W` | `D × H` | Pesi del livello |
| `B` | `1 × H` | Bias, condiviso tra gli esempi |
| `X * W + B` | `N × H` | Risultato del livello |
| `P` | `N × C` | Probabilità delle classi per ogni esempio |
| `Y` | `N × C` | Target one-hot per ogni esempio |

La moltiplicazione della MLP è sempre scritta **`input * peso`**: l'input è a sinistra e il peso è a destra.

### Come preparare un input per ArrayFire

ArrayFire legge i buffer per colonne. Per rappresentare questi due esempi, ciascuno con tre feature:

| Esempio | Feature 1 | Feature 2 | Feature 3 |
| --- | --- | --- | --- |
| 1 | 1 | 2 | 3 |
| 2 | 4 | 5 | 6 |

il buffer C contiene prima la prima colonna, poi la seconda e infine la terza:

```c
double dati[] = {1, 4, 2, 5, 3, 6};
dim_t forma[] = {2, 3};  // 2 esempi, 3 feature
af_array input = NULL;
af_create_array(&input, dati, 2, forma, f64);

// Quando non serve più:
af_release_array(input);
```

In generale, l'elemento di riga `r` e colonna `c` si trova nel buffer all'indice `r + c * numero_righe`. Vedi la [documentazione ArrayFire sull'indicizzazione](https://arrayfire.org/docs/indexing.htm).

## Modulo general

[general.h](general.h) raccoglie gli include comuni e alcune definizioni usate dagli altri moduli:

| Elemento | Uso |
| --- | --- |
| `activation_fun` | Seleziona l'attivazione nascosta; attualmente `RELU` |
| `loss_fun` | Seleziona la loss; attualmente `CROSS_ENTROPY` |
| `stampa_matrice(matrice)` | Stampa una matrice ArrayFire senza rilasciarla |

## Modulo container: grafo e vettori

Il modulo [container](container/README.md) contiene il grafo e il tipo `vector`.

Un nodo rappresenta un valore, un parametro o il risultato di un'operazione. I suoi **padri** (`fathers`) sono gli ingressi usati per calcolarlo; i suoi **figli** (`childs`) sono i nodi che usano il suo risultato.

```mermaid
flowchart LR
    X["X: input"] --> M["M = X × W"]
    W["W: peso"] --> M
    M --> A["A = M + B"]
    B["B: bias"] --> A
```

Nel grafo della MLP, il primo padre di un prodotto o di una somma è l'ingresso; il secondo è il peso o il bias. ReLU, softmax e cross entropy hanno un solo padre. Un `vector` conserva puntatori ai nodi e tiene traccia della capacità e del numero di elementi inseriti.

Per funzioni, collegamenti e memoria, consulta il [README di container](container/README.md).

## Modulo AutoGrad: backpropagation

[AutoGrad](autograd/README.md) percorre il grafo dalla loss verso i suoi padri. Durante il percorso calcola quanto ogni parametro ha contribuito alla loss.

Nel percorso della MLP:

- `gradiente_input_1` conserva il gradiente per il primo ingresso di un'operazione;
- nel nodo prodotto, `gradiente_input_2` conserva quello per il peso;
- nei nodi peso e bias, `gradiente_input_1` conserva il gradiente usato da SGD.

Per esempio, per `M = H * W`, se `G` è il gradiente ricevuto rispetto a `M`, i due gradienti sono `G * Wᵀ` per `H` e `Hᵀ * G` per `W`.

Il [README di AutoGrad](autograd/README.md) mostra un esempio completo di forward e backward e spiega il significato dei campi nodo per nodo.

## Modulo activation_functions

[activation_function.c](activation_functions/activation_function.c) contiene le attivazioni e le loro derivate:

| Funzione | Cosa calcola |
| --- | --- |
| `relu(x)` | `max(0, x)`, elemento per elemento |
| `relu_derivative(x)` | `1` dove `x > 0`, altrimenti `0` |
| `softmax(input, dim)` | Normalizza i valori lungo la dimensione scelta |
| `softmax_derivative(P)` | La Jacobiana della softmax, una matrice per ogni esempio |

La MLP usa `dim = 1`: la softmax normalizza le classi di ogni riga, in modo che le probabilità di ciascun esempio sommino a 1. Prima dell'esponenziale viene sottratto il massimo per migliorare la stabilità numerica.

Per probabilità `P` di forma `[N, C]`, la Jacobiana ha forma `[N, C, C]` e ogni elemento è `J[i,j] = P[i] * (δ[i,j] - P[j])`.

**Handle ArrayFire:** `softmax` rilascia l'handle che riceve. Se chiami la funzione direttamente e vuoi conservare l'input, passale una copia o un handle ottenuto con `af_retain_array`. `add_softmax` crea già una copia; `softmax_derivative` lascia valido il proprio input.

## Modulo loss

[loss.c](loss/loss.c) implementa la cross entropy media sul batch. Con `P` predizioni, `Y` target e `N` esempi:

```math
L = -\frac{1}{N}\sum_{n=1}^{N}\sum_{c=1}^{C}Y_{n,c}\log(P_{n,c})
```

| Funzione | Risultato |
| --- | --- |
| `cross_entropy(P, Y)` | Loss scalare media sul batch |
| `cross_entropy_derivative(P, Y)` | Gradiente rispetto a `P`: `-Y / (N * P)` |

Il fattore `1 / N` è già nella derivata. La loss limita le probabilità prima del logaritmo; la derivata usa invece le probabilità originali, che devono essere positive. Le funzioni lasciano validi gli input e restituiscono nuovi array da rilasciare.

## Modulo optimizers

[optimizer.c](optimizers/optimizer.c) implementa SGD. L'aggiornamento di un parametro è:

```math
W_{nuovo} = W - learning\_rate \cdot gradiente
```

Dopo il backward, una chiamata diretta ha questa forma:

```c
sgd(&parametro->valore, parametro->gradiente_input_1, 0.01);
```

`sgd` sostituisce e rilascia il vecchio handle del parametro; il gradiente resta valido. `train` usa già SGD con learning rate fisso `0.01` su pesi e bias: una seconda chiamata a `sgd` farebbe un ulteriore aggiornamento.

## Modulo models/MLP

[MLP.c](models/MLP/MLP.c) costruisce una rete di livelli densi. Ogni livello calcola `input * peso + bias`; i livelli nascosti usano ReLU e l'uscita usa softmax.

```mermaid
flowchart LR
    X["Input X"] --> D1["X × W1 + B1"]
    D1 --> H["ReLU"]
    H --> D2["H × W2 + B2"]
    D2 --> P["Softmax: probabilità"]
    P --> L["Cross entropy con il target"]
```

Il vettore del modello contiene `[peso, bias, ..., input]`. Le operazioni del forward sono nodi collegati a questi valori.

| Funzione | Cosa fa |
| --- | --- |
| `init_graph` | Crea pesi, bias e nodo input |
| `forward` | Pulisce le vecchie operazioni e restituisce il nodo softmax |
| `train` | Esegue forward, loss, backward e aggiornamento SGD |
| `train_loop` | Ripete `train` su ogni mini-batch, per il numero di epoche indicato |
| `_clear_mlp` | Libera operazioni e gradienti, conservando parametri e input |
| `_free_mlp` | Libera il modello e i suoi nodi |

### Esempio: una rete 2 → 3 → 2

L'esempio usa due feature in input, tre neuroni nel livello nascosto e due classi in uscita. `init_graph` legge la dimensione dell'input tramite `layers[-1]`: per questo bisogna passare `&dimensioni[1]`, non `dimensioni`.

```c
#include "models/MLP/MLP.h"

void esempio_mlp(void){
    int dimensioni[] = {2, 3, 2};
    dim_t forma[] = {2, 2};  // Due esempi, due feature o classi
    double dati_input[] = {0.2, 0.5, 0.8, 0.1};
    double dati_target[] = {1.0, 0.0, 0.0, 1.0};
    af_array input = NULL, target = NULL;

    af_create_array(&input, dati_input, 2, forma, f64);
    af_create_array(&target, dati_target, 2, forma, f64);

    vector* modello = init_graph(&dimensioni[1], 2, input);
    node* output = forward(modello, RELU);
    stampa_matrice(output->valore);  // Probabilità prima del training

    train_loop(CROSS_ENTROPY, target, modello, RELU, 10, 1);
    // Il training ha aggiornato pesi e bias; un nuovo forward usa i nuovi valori.
    output = forward(modello, RELU);
    stampa_matrice(output->valore);

    _free_mlp(modello);
    af_release_array(input);
    af_release_array(target);
}
```

`train_loop` divide per righe l'input presente nel modello e il target: l'ultimo argomento è il numero massimo di esempi per batch. L'ultimo batch può essere più piccolo. Gli esempi sono percorsi nello stesso ordine a ogni epoca. Alla fine viene ripristinato l'input completo e vengono liberate le operazioni e i gradienti dell'ultimo batch.

`init_graph` conserva un proprio handle dell'input; il chiamante resta responsabile dei propri handle `input` e `target`. Un nodo `output` appartiene al grafo e non va usato dopo il successivo `forward`, `train`, `train_loop` con almeno un'epoca o `_free_mlp`, che libera le vecchie operazioni.

## Modulo main: test e MNIST

[main.c](main.c) carica MNIST, crea una rete `784 → 64 → 10` e la allena con ReLU, softmax e cross entropy. Per default usa 5 epoche, batch da 1, fino a 60.000 esempi di training e 10.000 di test.

Dopo ogni epoca valuta separatamente entrambi i set e stampa la **loss media** e l'**accuratezza**, con il numero di esempi classificati correttamente. Le metriche di training sono calcolate con i pesi aggiornati alla fine dell'epoca; la valutazione aggiuntiva non modifica i pesi e richiede un passaggio sull'intero training set.

Puoi indicare valori diversi nell'ordine `epoche`, `batch_size`, `esempi_train`, `esempi_test`. Per esempio, per una prova veloce:

```bash
./frame_work 2 64 512 128
```

Il numero di esempi è un limite: se supera quelli disponibili, vengono usati tutti quelli presenti. Il training percorre gli esempi nello stesso ordine a ogni epoca. Il dataset completo di input e target viene caricato in memoria.

I test non sono nel main: `make test` li esegue senza avviare MNIST. I grafi e i controlli sono descritti nel [README dei test](tests/README.md).

## Modulo setup: Makefile e scripts

Il [Makefile](Makefile) contiene i comandi per setup, compilazione e pulizia. Gli script di setup scaricano gli installer di ArrayFire; non installano automaticamente GCC, Make o ArrayFire.

| Comando | Cosa fa |
| --- | --- |
| `make setup-windows` | Scarica l'installer per Windows |
| `make setup-linux` | Scarica l'installer per Linux |
| `make build` | Compila e collega il programma MNIST |
| `make test` | Compila ed esegue i test separati |
| `make rebuild` | Pulisce e ricompila |
| `make clean` | Elimina i file oggetto `.o` |
| `make cleanAll` | Elimina i file oggetto, `frame_work` e `framework_tests` |

Su Linux il collegamento usa il backend CPU di ArrayFire e `-lm`. I download sono salvati in `deps/downloads`; un file già presente viene riutilizzato. [.gitattributes](.gitattributes) gestisce le terminazioni di riga degli script.

## Memoria e limiti attuali

- Un `vector` contiene puntatori: liberare il vettore non libera automaticamente i nodi. `resize_vector` e `join_vectors` restituiscono nuovi contenitori e liberano quelli originali.
- `forward` e `train` eliminano le operazioni precedenti. Per conservare una matrice oltre quella pulizia, bisogna mantenere un handle indipendente con `af_retain_array` o `af_copy_array` e rilasciarlo quando non serve più.
- Il backward segue la struttura della MLP, con input a sinistra e peso o bias a destra. Il comportamento per grafi arbitrari con rami condivisi non è ancora garantito.
- Il training MNIST carica input e target completi in memoria; i mini-batch sono ricavati da queste matrici.

Per i dettagli consulta i README di [container](container/README.md) e [AutoGrad](autograd/README.md).
