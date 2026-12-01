# Problema 3 – Rede CNN para Classificação de Uso e Cobertura do Solo em Imagens de Satélite

**Disciplina:** PAM0466 – Sistemas Inteligentes (UFERSA – Campus Pau dos Ferros)  
**Dataset:** EuroSAT RGB (Sentinel-2)  
**Framework:** PyTorch / Torchvision

---

## 1. Preparação dos Dados e Análise de Balanceamento

### 1.1 Distribuição das Classes
O conjunto de dados EuroSAT (versão RGB) contém **27.000 imagens** de $64 \times 64$ pixels (resolução espacial de 10 m/pixel), distribuídas em **10 classes**:

| Classe | Quantidade | Percentual (%) |
| :--- | :---: | :---: |
| `AnnualCrop` | 3.000 | 11,11% |
| `Forest` | 3.000 | 11,11% |
| `HerbaceousVegetation` | 3.000 | 11,11% |
| `Highway` | 2.500 | 9,26% |
| `Industrial` | 2.500 | 9,26% |
| `Pasture` | 2.000 | 7,41% |
| `PermanentCrop` | 2.500 | 9,26% |
| `Residential` | 3.000 | 11,11% |
| `River` | 2.500 | 9,26% |
| `SeaLake` | 3.000 | 11,11% |

**Discussão sobre o balanceamento:** O dataset é **bem balanceado**. As classes possuem entre 2.000 e 3.000 amostras (razão máxima de $1,5:1$ entre as classes majoritárias e a minoritária `Pasture`), não havendo desbalanceamento severo que comprometa o treinamento padrão com entropia cruzada.

O notebook também gera uma grade visual com cinco imagens de cada classe para inspeção qualitativa.

### 1.2 Particionamento e Normalização
* **Divisão Estratificada (semente fixa `42`):** 70% Treino (18.900 imagens), 15% Validação (4.050 imagens) e 15% Teste (4.050 imagens).
* **Padronização Z-score por Canal:** Após reescalar os pixels para $[0, 1]$, a média e o desvio-padrão de cada canal (R, G, B) foram computados **exclusivamente** sobre as imagens de treino e aplicados aos três conjuntos. Nesta execução, as médias foram `[0,3439; 0,3800; 0,4076]` e os desvios-padrão `[0,2024; 0,1367; 0,1154]`, na ordem RGB.

---

## 2. Arquitetura da CNN e Monitoramento de Validação (Modelo Baseline)

### 2.1 Topologia Implementada
* **Entrada:** Tensor RGB $(3 \times 64 \times 64)$.
* **Bloco Convolucional 1:** `Conv2d(3, 32, kernel=3, padding=1)` + `ReLU` + `MaxPool2d(2, stride=2)` $\rightarrow (32 \times 32 \times 32)$.
* **Bloco Convolucional 2:** `Conv2d(32, 64, kernel=3, padding=1)` + `ReLU` + `MaxPool2d(2, stride=2)` $\rightarrow (64 \times 16 \times 16)$.
* **Bloco Convolucional 3:** `Conv2d(64, 128, kernel=3, padding=1)` + `ReLU` + `MaxPool2d(2, stride=2)` $\rightarrow (128 \times 8 \times 8)$.
* **Classificador Denso:** `Flatten` ($8.192$ atributos) $\rightarrow$ `Linear(8192, 128)` + `ReLU` $\rightarrow$ `Linear(128, 10)` (*logits* brutos, sem softmax explícita, pois a `CrossEntropyLoss` a incorpora).

### 2.2 Análise de Sobreajuste (Overfitting) e Seleção dos Pesos
Na execução registrada, a rede foi treinada por 30 épocas com otimizador `Adam` ($\eta = 10^{-3}$) e *batch size* 64. A acurácia de treino ultrapassou 98% a partir da época 15, enquanto a *loss* de validação atingiu seu mínimo (`0,3248`) na época 6 e piorou nas épocas seguintes. Essa separação entre o desempenho de treino e o de validação é compatível com **sobreajuste (*overfitting*)**. Para a avaliação, foram restaurados os pesos da época de menor *loss* de validação (época 6).

O código do notebook recebeu uma lógica de parada antecipada com paciência de 10 épocas após a execução registrada. Com base no mínimo salvo na época 6, espera-se que ela encerre o treino baseline na época 16; esse comportamento não foi executado nem validado. Portanto, os resultados deste relatório correspondem às saídas já salvas, não a uma nova execução com parada antecipada.

As curvas de *loss* e acurácia do baseline são geradas pelo notebook para inspeção visual.

---

## 3. Avaliação no Conjunto de Teste e Análise de Confusão

Utilizando os pesos da melhor época de validação do modelo *baseline*, obtiveram-se os seguintes resultados no conjunto de teste:

* **Acurácia Global:** **90,12%**
* **Precisão Macro:** **0,9011**
* **Recall Macro:** **0,9001**
* **F1-Score Macro:** **0,8988**

O conjunto de teste contém 4.050 imagens. A matriz de confusão e exemplos de classificações incorretas são produzidos pelo notebook.

### Pares de Classes Mais Confundidos
1. **`HerbaceousVegetation` $\leftrightarrow$ `PermanentCrop`:** Foi o par com mais confusões, com 62 erros somados (44 imagens de `HerbaceousVegetation` preditas como `PermanentCrop` e 18 no sentido inverso). Cobertura vegetal e padrões de cultivo podem apresentar texturas e cores semelhantes em imagens RGB.
2. **`Highway` $\leftrightarrow$ `River`:** 41 erros (31 de `Highway` para `River` e 10 no sentido inverso). Estruturas alongadas e sinuosas podem contribuir para a confusão visual.
3. **`Highway` $\leftrightarrow$ `PermanentCrop`:** 38 erros (34 de `Highway` para `PermanentCrop` e 4 no sentido inverso). A proximidade entre vias, bordas e padrões geométricos de áreas cultivadas pode dificultar a distinção em algumas imagens.

---

## 4. Impacto do Data Augmentation e Comparação

Aplicando espelhamentos horizontais (`RandomHorizontalFlip`), verticais (`RandomVerticalFlip`) e rotações aleatórias (`RandomRotation`) **exclusivamente ao conjunto de treino**, a execução registrada treinou a rede por 30 épocas, com os mesmos hiperparâmetros.

As curvas de treinamento e a matriz de confusão do modelo com *augmentation* também são geradas pelo notebook.

### 4.1 Tabela Comparativa

| Critério de Comparação | CNN Sem Data Augmentation | CNN Com Data Augmentation |
| :--- | :---: | :---: |
| **Época Selecionada (Menor Val Loss)** | 6 | 30 |
| **Épocas executadas na execução registrada** | 30 | 30 |
| **Menor Loss de Validação** | 0,3248 | 0,1924 |
| **Acurácia Global no Teste** | 90,12% | 94,15% |
| **F1-Score Macro no Teste** | 0,8988 | 0,9396 |
| **Erros nos três pares mais confundidos** | 141 | 71 |

O total de erros nos pares corresponde à soma dos erros direcionais dos três pares mais confundidos de cada modelo; os pares não são necessariamente os mesmos nas duas execuções.

As curvas mostram que, sem *augmentation*, o desempenho de treino continua alto enquanto a validação piora após seu melhor ponto. Com *augmentation*, as curvas de treino e validação ficam mais próximas e a loss de validação termina menor; isso é consistente com a melhora observada nas métricas de teste.

### Métricas por classe

| Classe | Precisão sem aug. | Recall sem aug. | F1 sem aug. | Precisão com aug. | Recall com aug. | F1 com aug. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AnnualCrop` | 0,9218 | 0,8644 | 0,8922 | 0,9193 | 0,9111 | 0,9152 |
| `Forest` | 0,9482 | 0,9756 | 0,9617 | 0,9612 | 0,9911 | 0,9759 |
| `HerbaceousVegetation` | 0,9055 | 0,8089 | 0,8545 | 0,9079 | 0,9422 | 0,9248 |
| `Highway` | 0,8972 | 0,7680 | 0,8276 | 0,8970 | 0,9520 | 0,9237 |
| `Industrial` | 0,9538 | 0,9360 | 0,9448 | 0,9673 | 0,9467 | 0,9569 |
| `Pasture` | 0,8871 | 0,9167 | 0,9016 | 0,8831 | 0,9567 | 0,9184 |
| `PermanentCrop` | 0,7405 | 0,8827 | 0,8054 | 0,9276 | 0,8880 | 0,9074 |
| `Residential` | 0,9648 | 0,9756 | 0,9702 | 0,9865 | 0,9778 | 0,9821 |
| `River` | 0,8234 | 0,9200 | 0,8690 | 0,9617 | 0,8693 | 0,9132 |
| `SeaLake` | 0,9684 | 0,9533 | 0,9608 | 0,9909 | 0,9667 | 0,9786 |
| **Média macro** | **0,9011** | **0,9001** | **0,8988** | **0,9402** | **0,9402** | **0,9396** |

No modelo com *augmentation*, os três pares mais confundidos foram:

1. `HerbaceousVegetation` $\leftrightarrow$ `PermanentCrop`: 28 erros (6 e 22 em cada direção).
2. `AnnualCrop` $\leftrightarrow$ `PermanentCrop`: 25 erros (14 e 11).
3. `AnnualCrop` $\leftrightarrow$ `Pasture`: 18 erros (15 e 3).

Nesta execução, o *augmentation* foi acompanhado por aumento de 4,03 pontos percentuais na acurácia e de `0,0408` no F1 macro no conjunto de teste, além da redução de 141 para 71 erros nos três pares mais confundidos. Esses resultados descrevem esta divisão e execução; não garantem o mesmo ganho em outras sementes ou configurações.

### 4.2 Justificativa Teórica das Transformações
* **Por que são adequadas para imagens de satélite:** Em muitas tarefas de cobertura do solo, a orientação da cena não determina a classe. Espelhamentos e rotações podem, portanto, gerar variações úteis sem alterar o rótulo, desde que não removam contexto importante. No código, `RandomRotation(degrees=180)` sorteia ângulos entre $-180^\circ$ e $180^\circ$, e não apenas rotações de $90^\circ$.
* **Por que não aplicar na validação e no teste:** Os conjuntos de validação e teste têm a função de avaliar a capacidade real de generalização do modelo sobre dados originais não alterados, além de exigirem uma base determinística e fixa para que diferentes modelos e hiperparâmetros possam ser comparados de forma justa e reprodutível.