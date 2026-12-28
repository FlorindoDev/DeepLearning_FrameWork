# DeepLearning_FrameWork

## Indice

- [Introduzione](#introduzione)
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
- [Modulo models](#modulo-models)
- [Modulo main: MLP e Transformer](#modulo-main-mlp-e-transformer)
- [Come leggere l'output](#come-leggere-loutput)
- [Modulo setup: Makefile e scripts](#modulo-setup-makefile-e-scripts)
- [Memoria e limiti attuali](#memoria-e-limiti-attuali)

> [!NOTE]
> I **test**, il **caricamento dei dati**, il **`main`**, il **Makefile** e gli **script** sono stati realizzati con l'aiuto dell'intelligenza artificiale. Il **resto del codice è stato scritto a mano**, con un utilizzo minimo dell'AI. Il progetto ha uno **scopo didattico**: approfondire la backpropagation tramite AutoGrad e la costruzione da zero di reti neurali.

## Introduzione

DeepLearning_FrameWork è un framework didattico in C nato per esplorare il funzionamento delle reti neurali, dalla costruzione del grafo computazionale al calcolo automatico dei gradienti e all'aggiornamento dei parametri. ArrayFire viene utilizzato per le operazioni sulle matrici.

Il progetto comprende una **MLP** per classificare le cifre scritte a mano del dataset MNIST e una prima implementazione di **Transformer** con self-attention, applicata a un esempio che individua il simbolo prevalente nelle sequenze di A e B. Questi esempi permettono di osservare il training e valutare i risultati dei modelli.

Esempio di training della **MLP su MNIST**:

![Risultati del training e del test della MLP su MNIST](images/mlp-mnist-training.png)

Esempio di training del **Transformer sulla maggioranza A/B**:

![Risultati del Transformer sulle sequenze di A e B prima e dopo il training](images/transformer-maggioranza-ab.png)

## README dei moduli

| README | Contenuto |
| --- | --- |
| [container](container/README.md) | Vettori, nodi, collegamenti e gestione della memoria |
| [AutoGrad](autograd/README.md) | Ipotesi sulle matrici, backward e significato dei gradienti |
| [Modelli](models/README.md) | Inizializzazione, forward e utilizzo di MLP e Transformer |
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

`make test` esegue i test separatamente e non avvia il training. `make build` compila soltanto. Avviando `frame_work` viene eseguito il modello scelto all'inizio di `main.c`. La MLP richiede i file MNIST; il Transformer usa il dataset di maggioranza A/B incluso nel progetto.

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
| [models](models/README.md) | MLP per classificazione e Transformer a una testa |
| [main.c](main.c), [data](data) | Scelta del modello, dati MNIST e sequenze A/B |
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
| `activation_fun` | Seleziona l'attivazione: `RELU` per i layer nascosti, `RELU` o `SOFTMAX` per l'uscita della MLP |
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

AutoGrad percorre il grafo dalla loss verso i suoi padri e calcola i gradienti dei valori e dei parametri.

Nei nodi di operazione, i campi dei gradienti si riferiscono agli ingressi dell'operazione:

- `gradiente_input_1` conserva il gradiente per il primo ingresso;
- nei nodi prodotto e divisione, `gradiente_input_2` conserva quello per il secondo ingresso;
- nella somma della MLP il gradiente del bias viene calcolato quando si visita il nodo bias.

Nei nodi peso e bias, `gradiente_input_1` contiene il gradiente usato da SGD.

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

`sgd` sostituisce e rilascia il vecchio handle del parametro; il gradiente resta valido. `train_mlp` usa già SGD con learning rate fisso `0.01` su pesi e bias: una seconda chiamata a `sgd` farebbe un ulteriore aggiornamento.

## Modulo models

Il modulo [models](models/README.md) contiene una MLP per classificazione e un'implementazione iniziale di Transformer, entrambe con forward e training. Il README dedicato descrive le funzioni, le dimensioni, la gestione della memoria, gli esempi d'uso e i limiti attuali.

## Modulo main: MLP e Transformer

All'inizio di [main.c](main.c) cambia `MODEL_TO_RUN` e ricompila per scegliere:

| Valore | Esecuzione |
| --- | --- |
| `MODEL_TRANSFORMER` | Transformer sulla maggioranza nelle sequenze A/B |
| `MODEL_MLP` | MLP sul dataset MNIST |
| `MODEL_ENTRAMBI` | Prima MLP su MNIST, poi Transformer sulla maggioranza A/B |

Per stampare a fine training i primi input di training e le rispettive matrici di output, modifica anche questa impostazione in `main.c` e ricompila:

```c
#define PRINT_FIRST_INPUTS 3
```

Imposta il valore a `0` per non stampare matrici aggiuntive. Se richiedi più esempi di quelli disponibili, vengono mostrati tutti quelli presenti. Con `MODEL_ENTRAMBI` l'impostazione si applica a ciascun modello.

### Transformer: maggioranza A/B

Il dataset in [majority_ab.c](data/majority_ab.c) genera tutte le 32 sequenze di cinque token A/B. Ogni token è rappresentato da due feature: `A = [1, 0]`, `B = [0, 1]`. Per ogni posizione il target indica la maggioranza dell'intera sequenza: `[1, 0]` se prevale A, `[0, 1]` se prevale B. Per esempio, un token B deve produrre A in `A A A A B`, ma B in `A A B B B`: guardare solo il token corrente non basta.

Il training usa 24 sequenze e il test usa le altre 8, senza ripetere una sequenza tra i due insiemi. Entrambi sono bilanciati tra maggioranza A e maggioranza B. Il test comprende i casi vicini alla soglia, con due o tre B: sono combinazioni non viste, ma permutazioni di configurazioni presenti nel training. Non misurano quindi la generalizzazione a conteggi o lunghezze nuove.

Il programma inizializza una MLP interna con i layer indicati in `TRANSFORMER_HIDDEN_LAYERS` all'inizio di `main.c`: inizialmente `{4}`, cioè un layer nascosto da 4 neuroni. Per esempio, `{8, 4}` crea due layer nascosti; l'input e l'output restano di dimensione 2. Il seed è fissato per riprodurre l'esperimento.

Il training usa `TRANSFORMER_EPOCHS` epoche, inizialmente 1000. Il programma stampa struttura della MLP, loss media e token corretti per training e test, prima e dopo il training. Mostra inoltre le predizioni delle sequenze di test e una baseline che risponde con il solo token corrente. Con il seed e la configurazione iniziali, il test raggiunge 40/40 token corretti, contro 24/40 della baseline; risultati diversi sono possibili cambiando configurazione.

Quando in `main.c` è selezionato **solo il Transformer**, ricompila con `make build` e puoi indicare da riga di comando le epoche e, facoltativamente, le dimensioni dei layer nascosti:

```bash
./frame_work 500
./frame_work 1000 8 4
```

Il secondo esempio esegue 1000 epoche con una MLP `2 → 8 → 4 → 2`. Tutte le dimensioni devono essere positive. Con `MODEL_ENTRAMBI`, gli argomenti della riga di comando sono riservati alla MLP su MNIST; cambia `TRANSFORMER_EPOCHS` e `TRANSFORMER_HIDDEN_LAYERS` in `main.c` per configurare il Transformer.

### MLP: MNIST

Quando è selezionata la MLP, [main.c](main.c) carica MNIST e la allena con ReLU, softmax e cross entropy. I layer nascosti si impostano all'inizio di `main.c` in `MLP_HIDDEN_LAYERS`: il valore iniziale `{64}` crea una rete `784 → 64 → 10`, mentre `{128, 64}` crea `784 → 128 → 64 → 10`. Le dimensioni di ingresso e uscita rimangono 784 e 10. Per default il training usa 5 epoche, batch da 1, fino a 60.000 esempi di training e 10.000 di test.

Dopo ogni epoca valuta separatamente entrambi i set e stampa la **loss media** e l'**accuratezza**, con il numero di esempi classificati correttamente. Le metriche di training sono calcolate con i pesi aggiornati alla fine dell'epoca; la valutazione aggiuntiva non modifica i pesi e richiede un passaggio sull'intero training set.

Per usare i comandi seguenti, seleziona prima la MLP all'inizio di `main.c`:

```c
#define MODEL_TO_RUN MODEL_MLP
```

Assicurati che i [file MNIST](#dataset-mnist) siano presenti, poi esegui dalla cartella principale del progetto:

```bash
make build
```

Gli argomenti sono numeri positivi in quest'ordine: `epoche`, `batch_size`, `esempi_train`, `esempi_test` e, facoltativamente, una o più dimensioni dei layer nascosti quindi

`epoche`, `batch_size`, `esempi_train`, `esempi_test`, `hidden_layer_1`, `hidden_layer_1` ...  
Per una prova veloce su Linux:

```bash
./frame_work 5 2 60000 10000
./frame_work 5 2 60000 10000 8 4
```

Su Windows, da PowerShell, usa gli stessi argomenti con l'eseguibile Windows:

```powershell
.\frame_work.exe 1 2 4 4
.\frame_work.exe 1 2 4 4 8 4
```

Entrambi gli esempi eseguono un'epoca con batch da 2, usando al massimo 4 esempi di training e 4 di test. Il primo usa `MLP_HIDDEN_LAYERS` da `main.c` (inizialmente `{64}`); il secondo lo sostituisce con `{8, 4}`, creando una MLP `784 → 8 → 4 → 10`. Sono prove di funzionamento, non valutazioni significative dell'accuratezza.

Questi argomenti si applicano alla MLP anche con `MODEL_ENTRAMBI`. Con `MODEL_TRANSFORMER`, invece, gli argomenti numerici hanno il significato descritto nella sezione del Transformer: **non usare lì i comandi MNIST**. Il numero di esempi è un limite: se supera quelli disponibili, vengono usati tutti quelli presenti. Il training percorre gli esempi nello stesso ordine a ogni epoca. Il dataset completo di input e target viene caricato in memoria.

I test non sono nel main: `make test` li esegue senza avviare MNIST. I grafi e i controlli sono descritti nel [README dei test](tests/README.md).

## Come leggere l'output

Con la **MLP su MNIST**, dopo ogni epoca il programma stampa una riga per il training e una per il test. Per esempio:

```text
MLP: 784 -> 64 -> 10 | epoche: 1 | batch: 2
Epoca 1/1
  Training - Loss: 1.8318  |  Accuratezza: 50.00% (2/4 esempi corretti)
  Test - Loss: 2.3074  |  Accuratezza: 25.00% (1/4 esempi corretti)
```

`784 -> 64 -> 10` indica la dimensione dell'input, del livello nascosto e dell'output; `batch` è il numero massimo di esempi per aggiornamento. La **loss** è la cross entropy media, mentre l'**accuratezza** indica quante cifre sono state classificate correttamente. Le due righe valutano insiemi diversi usando i pesi aggiornati alla fine dell'epoca.

Con il **Transformer**, il programma riporta i risultati prima e dopo il training. Un esempio dopo l'addestramento è:

```text
Training: loss media 0.0005 | Transformer 120/120 token | solo token 86/120
B B A A A | maggioranza: A | predizioni: A A A A A
Test: loss media 0.0010 | Transformer 40/40 token | solo token 24/40
```

Il Transformer riceve **l'intera sequenza** e produce una matrice `5 × 2`: una riga per ciascun token, con le probabilità softmax per A e per B. Il programma sceglie la classe con la probabilità più alta in ogni riga. Ogni risposta deve indicare la maggioranza dell'intera sequenza. `Transformer 40/40 token` significa che tutte le 40 risposte sulle 8 sequenze di test coincidono con la maggioranza attesa.

`solo token 24/40` è una **regola di confronto**, non un altro modello: per ogni posizione copia la lettera del token che si trova lì, senza guardare gli altri token. Non sceglie sempre il primo token e non fornisce un input diverso al Transformer. Per esempio:

```text
Sequenza:            B B A A A
Risposta attesa:     A A A A A
Transformer:         A A A A A   → 5 risposte corrette su 5
Risposta solo token: B B A A A   → 3 risposte corrette su 5
```

Il numero `24/40` è la somma delle risposte corrette di questa regola sulle otto sequenze di test. La loss è calcolata sulle risposte del Transformer dopo la softmax.

> [!NOTE]
> **`solo token` non partecipa al training**: serve soltanto a mostrare quante risposte si indovinerebbero senza considerare il contesto.

Se `PRINT_FIRST_INPUTS` è maggiore di zero, per ogni esempio richiesto vengono stampati input e output del modello. Per la MLP, l'input `1 × 784` è accompagnato da una rappresentazione testuale dell'immagine e l'output `1 × 10` contiene le probabilità delle cifre. Per il Transformer, viene mostrata la sequenza di lettere insieme alle matrici `5 × 2` di input e output; l'output contiene le probabilità softmax di A e B per ciascun token. ArrayFire mostra quattro dimensioni: per esempio `[5 2 1 1]` significa cinque righe, due colonne e altre due dimensioni uguali a uno.

Le sequenze di test sono distinte da quelle di training, ma sono permutazioni di configurazioni già viste. I numeri possono cambiare con la configurazione; questi risultati non dimostrano la generalizzazione a lunghezze nuove. Per una spiegazione più dettagliata, consulta il [README dei modelli](models/README.md#come-leggere-loutput-del-programma).

## Modulo setup: Makefile e scripts

Il [Makefile](Makefile) contiene i comandi per setup, compilazione e pulizia. Gli script di setup scaricano gli installer di ArrayFire; non installano automaticamente GCC, Make o ArrayFire.

| Comando | Cosa fa |
| --- | --- |
| `make setup-windows` | Scarica l'installer per Windows |
| `make setup-linux` | Scarica l'installer per Linux |
| `make build` | Compila e collega il programma con MLP e Transformer |
| `make test` | Compila ed esegue i test separati |
| `make rebuild` | Pulisce e ricompila |
| `make clean` | Elimina i file oggetto `.o` |
| `make cleanAll` | Elimina i file oggetto, `frame_work` e `framework_tests` |

Su Linux il collegamento usa il backend CPU di ArrayFire e `-lm`. I download sono salvati in `deps/downloads`; un file già presente viene riutilizzato. [.gitattributes](.gitattributes) gestisce le terminazioni di riga degli script.

## Memoria e limiti attuali

- Un `vector` contiene puntatori: liberare il vettore non libera automaticamente i nodi. `resize_vector` e `join_vectors` restituiscono nuovi contenitori e liberano quelli originali.
- `forward_mlp` e `train_mlp` eliminano le operazioni precedenti. Per conservare una matrice oltre quella pulizia, bisogna mantenere un handle indipendente con `af_retain_array` o `af_copy_array` e rilasciarlo quando non serve più.
- Il backward segue la struttura della MLP, con input a sinistra e peso o bias a destra. Il comportamento per grafi arbitrari con rami condivisi non è ancora garantito.
- Il training MNIST carica input e target completi in memoria; i mini-batch sono ricavati da queste matrici.

Per i dettagli consulta i README di [container](container/README.md), [AutoGrad](autograd/README.md) e [models](models/README.md).
