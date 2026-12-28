# AutoGrad: backpropagation

Questo modulo calcola i gradienti della loss risalendo il grafo. La struttura dei nodi e dei collegamenti è descritta nel [README di container](../container/README.md); per usare MLP e Transformer, consulta il [README dei modelli](../models/README.md).

## Indice

- [Come leggere il grafo](#come-leggere-il-grafo)
- [Ipotesi sulle matrici](#ipotesi-sulle-matrici)
- [Esempio: grafo di forward della MLP](#esempio-grafo-di-forward-della-mlp)
- [Esempio: quali gradienti contiene ogni nodo](#esempio-quali-gradienti-contiene-ogni-nodo)
- [Esempio: grafo di backward della MLP](#esempio-grafo-di-backward-della-mlp)
- [Dalla loss alla ReLU](#dalla-loss-alla-relu)
- [Come si usa](#come-si-usa)
- [Limiti attuali](#limiti-attuali)

## Come leggere il grafo

Nel forward, i dati scorrono dagli ingressi verso la loss. Nel backward si percorrono i collegamenti nella direzione opposta.

Per ogni nodo, `fathers` contiene gli operandi da cui è stato calcolato; `childs` contiene i nodi che usano il suo valore. Nel codice di `backwards_helper`, `cur_node` è il nodo visitato e `pre_node` è quello visitato subito prima, più vicino alla loss.

## Ipotesi sulle matrici

- Nell'input del modello, ogni riga è un esempio e ogni colonna è una feature. Nell'uscita le colonne rappresentano le classi.
- Per una moltiplicazione della MLP, l'ordine è `M = H * W`: l'ingresso è il primo padre e il peso è il secondo.
- Per la somma `A = M + B`, il primo padre è il risultato precedente e il secondo è il bias, condiviso tra le righe.
- ReLU, softmax e cross entropy hanno un solo padre. La softmax normalizza le classi di ogni riga; la cross entropy calcola la media sul batch.

## Esempio: grafo di forward della MLP

Consideriamo una MLP con un livello nascosto e uno di uscita. `X` è la matrice di input, `W` indica i pesi e `B` i bias. Le frecce mostrano quali valori entrano in ogni operazione:

```mermaid
flowchart LR
    X["X: esempi e feature"] --> M1["M1 = X × W1"]
    W1["W1: pesi"] --> M1
    M1 --> A1["A1 = M1 + B1"]
    B1["B1: bias"] --> A1
    A1 --> H["H = ReLU(A1)"]
    H --> M2["M2 = H × W2"]
    W2["W2: pesi"] --> M2
    M2 --> A2["A2 = M2 + B2"]
    B2["B2: bias"] --> A2
    A2 --> P["P = softmax(A2)"]
    P --> L["L: cross entropy"]
    T["Target"] -. "argomento della loss" .-> L
```

`M1`, `A1`, `H`, `M2`, `A2`, `P` e `L` sono i nodi che contengono i risultati delle rispettive operazioni. Il target è un argomento passato alla loss, non un nodo padre creato da `add_loss`.

## Esempio: quali gradienti contiene ogni nodo

Nell'esempio della MLP qui sopra, `gradiente_input_1` e `gradiente_input_2` indicano i gradienti calcolati per gli **ingressi dell'operazione**, non necessariamente il gradiente rispetto al `valore` del nodo stesso:

| Nodo visitato | `gradiente_input_1` | `gradiente_input_2` |
| --- | --- | --- |
| Cross entropy | Gradiente rispetto alle predizioni `P`, uscita della softmax | Non usato |
| Softmax | Gradiente rispetto ai suoi ingressi, cioè i logits | Non usato |
| ReLU | Gradiente rispetto all'ingresso della ReLU | Non usato |
| Prodotto `H * W` | Gradiente rispetto a `H` | Gradiente rispetto a `W` |
| Somma `M + B` | Gradiente propagato verso `M` | Non usato: il gradiente di `B` viene calcolato quando si visita il bias |
| Peso, bias o input | Gradiente del rispettivo parametro o input | Non usato nel percorso della MLP |

Per esempio, nel prodotto `H * W`, il nodo prodotto riceve dalla visita successiva il gradiente `G` rispetto al suo risultato e calcola:

- `gradiente_input_1 = G * Wᵀ` per `H`;
- `gradiente_input_2 = Hᵀ * G` per `W`.

Quando si visita il peso, `_weight_node_gradient` conserva il secondo gradiente del prodotto nel `gradiente_input_1` del nodo peso. Il bias riceve invece la somma di `G` sulle righe del batch. `_update_weights` usa il primo campo dei nodi peso e bias per SGD.

## Esempio: grafo di backward della MLP

Partendo dalla loss `L`, il backward visita i nodi nella direzione delle frecce e calcola i gradienti per i loro ingressi:

```mermaid
flowchart LR
    L["Loss L"] -->|"dL/dP"| P["Softmax P"]
    P -->|"dL/dA2"| A2["Somma A2"]
    A2 -->|"dL/dM2"| M2["Prodotto M2"]
    A2 -->|"somma sul batch"| B2["Bias B2"]
    M2 -->|"dL/dH"| H["ReLU H"]
    M2 -->|"dL/dW2"| W2["Peso W2"]
    H -->|"dL/dA1"| A1["Somma A1"]
    A1 -->|"dL/dM1"| M1["Prodotto M1"]
    A1 -->|"somma sul batch"| B1["Bias B1"]
    M1 -->|"dL/dX"| X["Input X"]
    M1 -->|"dL/dW1"| W1["Peso W1"]
```

## Dalla loss alla ReLU

- `cross_entropy_gradient` usa le predizioni del primo padre e il target. La derivata restituisce `-target / (N * predizioni)`, dove `N` è il numero di esempi.
- `softmax_gradient` combina quel risultato con la Jacobiana della softmax, calcolata per ogni esempio.
- `activation_fun_gradient` moltiplica elemento per elemento il gradiente ricevuto per la derivata di ReLU: `1` dove l'ingresso è positivo, `0` negli altri casi.

La derivata della cross entropy divide già per `N`. Il calcolo della loss limita le probabilità prima del logaritmo; la derivata divide invece per le probabilità originali, che devono essere positive.

## Come si usa

`backwards(foglie, target)` riceve un `vector` di nodi finali e visita ricorsivamente i loro padri. Nella MLP si parte direttamente dal nodo della cross entropy:

```c
node* nodi[] = {nodo_loss};
vector foglie = {.nodes = nodi, .size = 1, .length = 1};
backwards(&foglie, target);
```

Il vettore in questo esempio è locale e non possiede `nodo_loss`. `backwards` calcola i gradienti; `train_mlp` chiama poi SGD per aggiornare pesi e bias. Al successivo `forward_mlp`, la MLP libera le operazioni e i gradienti precedenti, conservando i parametri.

## Limiti attuali

- Il backward del prodotto usa il primo e il secondo padre nell'ordine della moltiplicazione. La propagazione ai nodi input, peso e bias fa ancora ipotesi sulla loro posizione: non è garantita per qualsiasi grafo arbitrario.
- La somma e il calcolo del bias seguono la struttura `ingresso + bias` della MLP; non coprono ogni caso di broadcasting.
- L'accumulo tenta di sommare contributi quando un nodo ha più figli, ma la visita ricorsiva non garantisce ancora l'ordine corretto per tutti i grafi con rami condivisi. Il supporto a DAG arbitrari e a più loss va verificato prima dell'uso.
- I gradienti nei nodi vanno azzerati o liberati prima di ricominciare un nuovo passo; la MLP lo fa con `_clear_mlp`.
