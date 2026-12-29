# AutoGrad: backpropagation

Questo modulo calcola i gradienti della loss risalendo il grafo. La struttura dei nodi e dei collegamenti è descritta nel [README di container](../container/README.md); per usare MLP e Transformer, consulta il [README dei modelli](../models/README.md).

## Indice

- [Come leggere il grafo](#come-leggere-il-grafo)
- [Esempio: grafo di forward della MLP](#esempio-grafo-di-forward-della-mlp)
- [Esempio: grafo di backward della MLP](#esempio-grafo-di-backward-della-mlp)
- [Come si usa](#come-si-usa)
- [Limiti attuali](#limiti-attuali)

## Come leggere il grafo

Nel forward, i dati scorrono dagli ingressi verso la loss. Nel backward si percorrono i collegamenti nella direzione opposta.

Nel codice di `backwards_helper`, `cur_node` è il nodo visitato e `pre_node` è quello visitato subito prima, più vicino alla loss. Per i collegamenti e il significato dei campi gradiente, consulta il [README di container](../container/README.md#significato-dei-gradienti).

## Esempio: grafo di forward della MLP

L'esempio segue il [grafo della MLP classica](../tests/README.md#grafo-1-mlp-classica), con un livello nascosto e uno di uscita. `X` è l'input, `W1` e `W2` sono i pesi, `B1` e `B2` i bias, `H` l'uscita della ReLU, `P` le predizioni e `L` la loss. Per le dimensioni delle matrici, vedi le [convenzioni del progetto](../README.md#matrici-e-convenzioni).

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

## Come si usa

`backwards(foglie, target)` riceve un `vector` di nodi finali e visita ricorsivamente i loro padri. Un esempio di costruzione del grafo, chiamata e lettura dei gradienti è nel [README di container](../container/README.md#esempio-di-utilizzo-dei-nodi).

## Limiti attuali

- Il backward del prodotto usa il primo e il secondo padre nell'ordine della moltiplicazione. La propagazione ai nodi input, peso e bias fa ancora ipotesi sulla loro posizione: non è garantita per qualsiasi grafo arbitrario.
- La somma e il calcolo del bias seguono la struttura `ingresso + bias` della MLP; non coprono ogni caso di broadcasting.
- L'accumulo tenta di sommare contributi quando un nodo ha più figli, ma la visita ricorsiva non garantisce ancora l'ordine corretto per tutti i grafi con rami condivisi. Il supporto a DAG arbitrari e a più loss va verificato prima dell'uso.
- I gradienti nei nodi vanno azzerati o liberati prima di ricominciare un nuovo passo; la MLP lo fa con `clear_graph`.
