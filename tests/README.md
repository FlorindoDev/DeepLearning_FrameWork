# Test del framework

La suite usa piccole matrici con valori fissati per controllare tre passaggi del training. Il **forward** deve produrre i valori attesi, il **backward** deve restituire la derivata della loss rispetto a ciascun parametro e **SGD** deve applicare quel gradiente al parametro giusto. Per eseguire i test bastano il progetto e ArrayFire. I dati degli esempi vengono costruiti in memoria.

## Indice

- [Come eseguire i test](#come-eseguire-i-test)
- [Grafo 1: MLP classica](#grafo-1-mlp-classica)
- [Grafo 2: rami condivisi](#grafo-2-rami-condivisi)
- [Grafi 3 e 4: divisione e trasposta](#grafi-3-e-4-divisione-e-trasposta)
- [Grafo 5: prodotto al denominatore](#grafo-5-prodotto-al-denominatore)
- [Grafo 6: Transformer](#grafo-6-transformer)
- [Grafo 7: RMSNorm con parametro allenabile](#grafo-7-rmsnorm-con-parametro-allenabile)
- [Grafo 8: Transformer con post-norm](#grafo-8-transformer-con-post-norm)
- [Cosa viene controllato](#cosa-viene-controllato)
- [File dei test](#file-dei-test)

## Come eseguire i test

Dalla cartella principale del progetto:

```bash
make test
```

Il comando compila ed esegue `framework_tests`. La console raggruppa i test per categoria e mostra i singoli controlli riusciti, con le dimensioni delle matrici e, per i grafi MLP, gli errori massimi dei gradienti. Al primo errore il programma mostra il controllo fallito e termina con un codice diverso da zero. Serve ArrayFire, come per il resto del progetto.

### Come leggere un controllo del gradiente

Prendi un solo elemento `w` di una matrice dei pesi. Il test esegue il calcolo di riferimento con `w + ε` e con `w - ε`, lasciando fissi gli altri elementi. Il rapporto `(L(w + ε) - L(w - ε)) / (2ε)` approssima la derivata rispetto a quel peso. Il test confronta il numero ottenuto con l'elemento corrispondente del gradiente di AutoGrad. Nei test di divisione e trasposta la quantità scalare da derivare è una somma pesata delle uscite.

Per seguire un caso completo, parti dal grafo 1. Il grafo 2 riusa la stessa attivazione in due rami e verifica che il backward ne sommi i contributi. I grafi 6 e 8 applicano lo stesso controllo a un modello con attenzione e connessioni residuali.

## Grafo 1: MLP classica

Il primo grafo rappresenta una rete `2 → 2 → 2`: due feature in input, due neuroni nascosti e due classi. Le frecce vanno dall'operando all'operazione; la loss usa anche il target.

```mermaid
flowchart LR
    X["X: input"] --> M1["M1 = X × W1"]
    W1["W1: peso"] --> M1
    M1 --> A1["A1 = M1 + B1"]
    B1["B1: bias"] --> A1
    A1 --> H["H = ReLU(A1)"]
    H --> M2["M2 = H × W2"]
    W2["W2: peso"] --> M2
    M2 --> A2["A2 = M2 + B2"]
    B2["B2: bias"] --> A2
    A2 --> P["P = softmax(A2)"]
    P --> L["L: cross entropy"]
    Y["Target"] -. "argomento della loss" .-> L
```

## Grafo 2: rami condivisi

Il secondo grafo usa la stessa attivazione `H` in due prodotti diversi. I risultati dei due rami vengono sommati prima della softmax. Il test controlla che i contributi di entrambi i rami arrivino a `H`, al primo livello e all'input.

```mermaid
flowchart LR
    X["X: input"] --> M1["M1 = X × W1"]
    W1["W1"] --> M1
    M1 --> A1["A1 = M1 + B1"]
    B1["B1"] --> A1
    A1 --> H["H = ReLU(A1)"]
    H --> M2["M2 = H × W2"]
    W2["W2"] --> M2
    M2 --> A2["A2 = M2 + B2"]
    B2["B2"] --> A2
    H --> M3["M3 = H × W3"]
    W3["W3"] --> M3
    M3 --> A3["A3 = M3 + B3"]
    B3["B3"] --> A3
    A2 --> S["S = A2 + A3"]
    A3 --> S
    S --> P["P = softmax(S)"]
    P --> L["L: cross entropy"]
    Y["Target"] -. "argomento della loss" .-> L
```

## Grafi 3 e 4: divisione e trasposta

I due grafi calcolano rispettivamente `trasposta(X) / W` e `(A × B) / trasposta(X × W)` su matrici non quadrate. Verificano la trasposta come primo e come secondo padre della divisione, i valori del forward e i gradienti di tutti gli ingressi. I gradienti sono confrontati con differenze finite di una somma pesata dell'output, usando un gradiente in ingresso fissato. I test usano operandi della stessa forma dopo la trasposta, senza broadcasting.

**Grafo 3: trasposta al numeratore**

```mermaid
flowchart LR
    X["X: input 2×3"] --> T["T = trasposta(X): 3×2"]
    T -->|"primo padre"| D["D = T / W: 3×2"]
    W["W: peso 3×2"] -->|"secondo padre"| D
```

**Grafo 4: prodotti e trasposta al denominatore**

```mermaid
flowchart LR
    A["A: input 3×2"] --> N["N = A × B: 3×2"]
    B["B: peso 2×2"] --> N
    X["X: input 2×3"] --> M["M = X × W: 2×3"]
    W["W: peso 3×3"] --> M
    M --> T["T = trasposta(M): 3×2"]
    N -->|"primo padre"| D["D = N / T: 3×2"]
    T -->|"secondo padre"| D
```

## Grafo 5: prodotto al denominatore

Questo grafo calcola `A / (X × W)`. Il prodotto è il secondo padre della divisione: il test verifica il forward e confronta i gradienti di `A`, `X` e `W` con differenze finite di una somma pesata dell'output. I risultati numerici sono calcolati indipendentemente con normali operazioni in C.

```mermaid
flowchart LR
    X["X: input"] --> M["M = X × W"]
    W["W: peso"] --> M
    A["A: input"] -->|"primo padre"| D["D = A / M"]
    M -->|"secondo padre"| D
```

## Grafo 6: Transformer

Il test usa due token, due feature e pesi fissati. La MLP di questo esempio ha un solo strato affine. Le due somme residuali riportano nel grafo rispettivamente l’input originale e l’ingresso della MLP.

```mermaid
flowchart LR
    X["X: input"] --> Q["Q = X × Wq"]
    WQ["Wq"] --> Q
    X --> K["K = X × Wk"]
    WK["Wk"] --> K
    X --> V["V = X × Wv"]
    WV["Wv"] --> V
    K --> KT["Kᵀ"]
    Q --> S["Q × Kᵀ"]
    KT --> S
    S --> D["÷ sqrt(d_model)"]
    SC["sqrt(d_model)"] --> D
    D --> P["softmax"]
    P --> A["attenzione = P × V"]
    V --> A
    A --> R1["somma residuale"]
    X --> R1
    R1 --> N1["RMSNorm"] --> I["× gamma attenzione"]
    G1["gamma attenzione"] --> I
    I --> M["input MLP × peso"]
    WM["peso MLP"] --> M
    M --> B["+ bias"]
    BM["bias MLP"] --> B
    B --> F["ReLU"] --> R2["somma residuale"]
    I --> R2
    R2 --> N2["RMSNorm"] --> H2["× gamma MLP"]
    G2["gamma MLP"] --> H2
    H2 --> PROJ["proiezione finale: × Wout + bias"] --> PS["softmax: output"]
    PS --> L["cross entropy"]
    T["target"] -. "argomento della loss" .-> L
```

Il test confronta struttura e valori intermedi con calcoli indipendenti in C. Un secondo test confronta i gradienti con differenze finite e verifica gli aggiornamenti SGD; controlla anche una MLP con un layer nascosto.

## Grafo 7: RMSNorm con parametro allenabile

Il grafo usa due token, tre feature e due classi. Normalizza ogni token e moltiplica il risultato per il parametro allenabile `γ` di forma `1 × 3`. Un vettore di uni replica `γ` sui due token tramite un prodotto matriciale, creando una matrice `2 × 3` per il prodotto elemento per elemento.

```mermaid
flowchart LR
    X["X: input 2×3"] --> H["H = X × W: 2×3"]
    W["W: peso 3×3"] --> H
    H --> N["N = RMSNorm(H): 2×3"]
    U["Uni: 2×1"] --> G["G = Uni × γ: 2×3"]
    GAMMA["γ: parametro 1×3"] --> G
    N --> S["S = N ⊙ G: 2×3"]
    G --> S
    S --> Z["Z = S × V: 2×2"]
    V["V: peso 3×2"] --> Z
    Z --> P["softmax"]
    P --> L["cross entropy"]
    T["target"] -. "argomento della loss" .-> L
```

Il test confronta la loss con un calcolo indipendente in C e verifica tramite differenze finite i gradienti di `γ`, `V`, dell'ingresso della RMSNorm, di `W` e di `X`. Il nodo RMSNorm viene creato con `add_activation`: il test non verifica il percorso `add_op(..., OP_RMSNORM)`.

## Grafo 8: Transformer con post-norm

Il test usa due token, due feature e una MLP con un layer nascosto di tre neuroni. Dopo la seconda RMSNorm, la proiezione `Z × W_o + b_o` produce tre punteggi per token. La softmax e il target hanno quindi forma `2 × 3`. Le due RMSNorm hanno parametri `γ` distinti, entrambi di forma `1 × 2`.

```mermaid
flowchart LR
    X["X: input 2×2"] --> Q["Q = X × Wq"]
    X --> K["K = X × Wk"]
    X --> V["V = X × Wv"]
    WQ["Wq"] --> Q
    WK["Wk"] --> K
    WV["Wv"] --> V
    K --> KT["K trasposta"]
    Q --> SCORE["Q × Kᵀ / √2"]
    KT --> SCORE
    SCORE --> ATTSM["softmax attenzione"]
    ATTSM --> ATT["attenzione = P × V"]
    V --> ATT
    X --> R1["residuo: X + attenzione"]
    ATT --> R1
    R1 --> N1["RMSNorm × γ1"]
    G1["γ1: 1×2"] --> N1
    N1 --> IM["input MLP"]
    IM --> H["ReLU: 2 → 3"]
    H --> O["ReLU: 3 → 2"]
    N1 --> R2["residuo: N1 + MLP"]
    O --> R2
    R2 --> N2["RMSNorm × γ2"]
    G2["γ2: 1×2"] --> N2
    N2 --> PROJ["proiezione: N2 × W_o"]
    WO["W_o: 2×3"] --> PROJ
    PROJ --> BOUT["+ b_o"]
    BO["b_o: 1×3"] --> BOUT
    BOUT --> P["softmax"]
    P --> L["cross entropy"]
    Y["target"] -. "argomento della loss" .-> L
```

Il test confronta con differenze finite i gradienti dell'input, dei pesi `Wq`, `Wk`, `Wv`, dei pesi e bias della MLP, della proiezione finale `W_o` e `b_o` e di entrambi i `γ`. Il test verifica anche che SGD aggiorni sia `W_o` sia `b_o`. Le differenze finite sono calcolate sulla loss del forward completo, perturbando un elemento alla volta.

## Cosa viene controllato

| Controllo | Come viene verificato |
| --- | --- |
| Struttura | Numero e ordine dei padri, operazioni a un ingresso e attivazione condivisa |
| Forward dei grafi | Prodotti, somme, ReLU, softmax e loss confrontati con calcoli indipendenti in C |
| Gradienti dei grafi | Ogni elemento dei gradienti di input, pesi e bias confrontato con una differenza finita centrata |
| Divisione e trasposta | Forward, gradienti locali e gradienti degli ingressi confrontati con differenze finite, per entrambi gli ordini dei padri |
| Operazioni annidate | Divisione per un prodotto e gradienti di tutti e tre gli ingressi confrontati con differenze finite |
| Transformer | Struttura e valori del forward, gradienti confrontati con differenze finite, aggiornamento SGD, ciclo sulle sequenze A/B e maggioranza su train/test separati |
| Transformer post-norm | Gradienti dell'input, dell'attenzione, della MLP, di entrambi i `γ` e di `W_o` e `b_o` confrontati con differenze finite sul grafo completo |
| RMSNorm | Loss e gradienti del grafo con due token e parametro allenabile confrontati con calcoli indipendenti e differenze finite |
| Funzioni singole | ReLU e derivata, softmax e gradiente diretto confrontato con differenze finite, RMSNorm e gradiente diretto confrontato con differenze finite, cross entropy e derivata, aggiornamento SGD |
| Mini-batch | Confronto con chiamate manuali a `train_mlp`, batch finale parziale, batch più grande del dataset e zero epoche |

Per il confronto numerico dei gradienti si usa `epsilon = 1e-6`; la tolleranza assoluta è `2e-6` per i grafi MLP e `1e-6` per divisione e trasposta. Nei grafi MLP il batch contiene due esempi; le matrici di input hanno una riga per esempio e una colonna per feature. I valori sono scelti lontano da zero negli ingressi della ReLU, così la differenza finita non attraversa il punto in cui la derivata non è definita.

Nel Transformer senza layer nascosti la suite verifica anche che due passi SGD riducano la loss sui dati fissati.

Il test del ciclo confronta due epoche con chiamate manuali a `train_transformer`, verifica il ripristino dell'input e controlla che l'esempio con seed fissato classifichi le quattro sequenze A/B dopo 1000 epoche.

Un ulteriore test controlla le 32 sequenze di cinque token, la separazione tra le 24 di training e le 8 di test e il bilanciamento delle classi. Con seed fissato allena il modello e verifica le predizioni sulle sequenze di test, confrontandole con la baseline che guarda soltanto il token corrente.

Per misurare l’accuratezza sulle cifre, il programma principale esegue un esperimento separato con le patch MNIST. I comandi e i tre confronti sono nel [README principale](../README.md#transformer-su-patch-mnist).

## File dei test

| File | Contenuto |
| --- | --- |
| `test_runner.c` | Avvia i gruppi di test |
| `test_common.c/.h` | Controlli e funzioni condivise sulle matrici |
| `graph_fixture.c/.h` | Costruisce i grafi e confronta forward e gradienti |
| `test_graph_classic.c` | Struttura e calcoli della MLP classica |
| `test_graph_shared.c` | Grafi con rami condivisi, divisione, trasposta e prodotto annidato |
| `test_operations.c` | Attivazioni, loss, loro derivate e SGD |
| `test_batches.c` | Training a mini-batch |
| `test_transformer.c` | Grafo, forward, backward e aggiornamento dei pesi del Transformer |
| `test_rms_graph.c` | Grafo con RMSNorm e parametro allenabile, forward e gradienti numerici |
| `test_transformer_backward.c` | Backward del Transformer con due residuali e RMSNorm, confrontato con differenze finite |
