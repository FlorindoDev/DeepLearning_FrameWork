# Test del framework

Questi test controllano le operazioni, due grafi e il training a mini-batch. Non richiedono il dataset MNIST: usano matrici piccole con valori noti.

## Indice

- [Come eseguire i test](#come-eseguire-i-test)
- [Grafo 1: MLP classica](#grafo-1-mlp-classica)
- [Grafo 2: rami condivisi](#grafo-2-rami-condivisi)
- [Cosa viene controllato](#cosa-viene-controllato)
- [File dei test](#file-dei-test)

## Come eseguire i test

Dalla cartella principale del progetto:

```bash
make test
```

Il comando compila ed esegue `framework_tests`. Ogni test mostra il proprio numero, cosa controlla e `OK` se passa. I controlli sui gradienti mostrano anche il numero di derivate confrontate e l'errore massimo rispetto alla differenza finita. Al primo errore il programma mostra il controllo fallito e termina con un codice diverso da zero. Serve ArrayFire, come per il resto del progetto.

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

> [!NOTE]
> Questo è un esempio di grafo con un ramo condiviso, non una garanzia per qualsiasi grafo arbitrario.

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

## Cosa viene controllato

| Controllo | Come viene verificato |
| --- | --- |
| Struttura | Numero e ordine dei padri, operazioni a un ingresso e attivazione condivisa |
| Forward dei grafi | Prodotti, somme, ReLU, softmax e loss confrontati con calcoli indipendenti in C |
| Gradienti dei grafi | Ogni elemento dei gradienti di input, pesi e bias confrontato con una differenza finita centrata |
| Funzioni singole | ReLU e derivata, softmax e Jacobiana, cross entropy e derivata, aggiornamento SGD |
| Mini-batch | Confronto con chiamate manuali a `train`, batch finale parziale, batch più grande del dataset e zero epoche |

Per il confronto numerico dei gradienti si usa `epsilon = 1e-6` e una tolleranza assoluta di `2e-6`. Nei due grafi il batch contiene due esempi; le matrici di input hanno una riga per esempio e una colonna per feature. I valori sono scelti lontano da zero negli ingressi della ReLU, così la differenza finita non attraversa il punto in cui la derivata non è definita.

I test verificano i casi descritti, non tutte le forme, tutti i grafi possibili o la gestione di ogni errore di ArrayFire.

## File dei test

| File | Contenuto |
| --- | --- |
| `test_runner.c` | Avvia i gruppi di test |
| `test_common.c/.h` | Controlli e funzioni condivise sulle matrici |
| `graph_fixture.c/.h` | Costruisce i grafi e confronta forward e gradienti |
| `test_graph_classic.c` | Struttura e calcoli della MLP classica |
| `test_graph_shared.c` | Struttura e calcoli del grafo con rami condivisi |
| `test_operations.c` | Attivazioni, loss, loro derivate e SGD |
| `test_batches.c` | Training a mini-batch |
