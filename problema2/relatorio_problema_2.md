# Problema 2 – Rede MLP para Detecção de Ataques em Redes de Computadores

**Disciplina:** PAM0466 – Sistemas Inteligentes (UFERSA – Campus Pau dos Ferros)  
**Dataset:** NSL-KDD (`KDDTrain+.txt` e `KDDTest+.txt`)  
**Framework:** PyTorch  

---

## 1. Preparação e Pré-processamento dos Dados

* **Carregamento e Limpeza:** Os arquivos `KDDTrain+.txt` (125.973 amostras) e `KDDTest+.txt` (22.544 amostras) foram carregados com os 43 nomes de colunas especificados. A coluna `difficulty_level` foi descartada.
* **Binarização do Alvo:** O atributo `attack_type` foi convertido em um problema de classificação binária: registros `normal` receberam o rótulo `0`, enquanto todos os tipos de ataques (DoS, Probe, R2L e U2R) foram agrupados sob o rótulo `1`. O conjunto de treino contém 22 tipos específicos de ataque.
* **Codificação Categórica (One-Hot Encoding):** Os três atributos categóricos (`protocol_type`, `service` e `flag`) foram expandidos via *one-hot encoding*, alinhando as colunas do conjunto de teste às categorias observadas no treino (preenchendo categorias ausentes com `0`).
* **Padronização Z-score:** Os 38 atributos numéricos foram padronizados com um `StandardScaler` ajustado somente sobre os 100.779 registros usados para treinar a rede. O mesmo scaler foi aplicado à validação e ao teste, sem usar estatísticas desses conjuntos. As categorias do one-hot encoding também são definidas a partir do treino e alinhadas à validação e ao teste.

---

## 2. Arquitetura da MLP, Treinamento e Parada Antecipada

### 2.1 Configuração do Treinamento
* **Particionamento:** Os últimos 20% do conjunto de treino (25.194 amostras) foram reservados para validação sem embaralhamento prévio, mantendo 80% (100.779 amostras) para treinamento.
* **Hiperparâmetros Fixos:** Otimizador `Adam` ($\eta = 10^{-3}$), mini-batches de tamanho `256` via `DataLoader`, função de ativação `ReLU` nas camadas ocultas com `Dropout(0.2)` e função de perda `BCEWithLogitsLoss` (aplicada diretamente sobre os *logits* do neurônio único da camada de saída, sem sigmoide explícita).

### 2.2 Estudo de Topologias e Early Stopping
Foram avaliadas três arquiteturas ao longo de até 50 épocas com monitoramento de parada antecipada (*early stopping*, paciência = 10 épocas):

| Topologia | Camadas Ocultas | Melhor Época | Menor Loss de Validação |
| :--- | :--- | :---: | :---: |
| **T1** | `[64]` | 45 | `0,0119` |
| **T2** | `[128, 64]` | 25 | `0,0106` |
| **T3** | `[256, 128, 64]` | 16 | `0,0103` |

**Topologia selecionada:** A arquitetura **T3 — `[256, 128, 64]`** obteve o menor erro de validação (`0,0103`) e foi escolhida automaticamente para a avaliação final. Em relação à T1, ela reduziu a loss de validação em aproximadamente `15,1%`.

**Necessidade de Parada Antecipada:** O *early stopping* monitorou a perda de validação e permitiu que cada topologia retivesse os pesos da época com melhor desempenho, em vez dos pesos obtidos ao final da época 50. A T2 interrompeu o treinamento na época 35, retendo a melhor época 25; a T3 interrompeu na época 26, retendo a melhor época 16. A T1 utilizou as 50 épocas disponíveis sem atingir o critério de parada antecipada e obteve seu melhor resultado na época 45.

A curva de perda armazenada pelo notebook também permite comparar visualmente o comportamento das perdas de treino e validação da topologia vencedora. A perda de validação da T3 atingiu seu mínimo na época 16, enquanto o treinamento foi encerrado pela paciência na época 26.

---

## 3. Avaliação Final no Conjunto de Teste (`KDDTest+`)

Aplicando a função sigmoide sobre as saídas da melhor arquitetura selecionada e utilizando o limiar padrão de `0,5`, os resultados obtidos nas 22.544 amostras do conjunto de teste foram:

**Nota sobre a execução:** os valores abaixo são os resultados já salvos no notebook. Eles foram obtidos antes da correção que passou a separar treino e validação antes de ajustar o pré-processamento. Como o notebook não foi reexecutado após essa alteração, estes números ainda não validam a nova configuração sem vazamento; devem ser tratados como resultados da execução anterior.

| Métrica | Valor |
| :--- | :---: |
| **Acurácia Global** | **78,09%** |
| **Precisão (Classe 1 – Ataque)** | **0,9229** |
| **Recall (Classe 1 – Ataque)** | **0,6711** |
| **F1-Score (Classe 1 – Ataque)** | **0,7771** |

### Matriz de Confusão

| Real \ Predito | Normal (0) | Ataque (1) |
| :--- | :---: | :---: |
| **Normal (0)** | 8.992 | 719 |
| **Ataque (1)** | 4.221 | 8.612 |

No conjunto de teste, o modelo:

* classificou corretamente 8.992 conexões normais;
* classificou corretamente 8.612 ataques;
* produziu 719 falsos positivos;
* produziu 4.221 falsos negativos.

Os resultados mostram alta precisão na classe de ataque (92,29%), mas recall limitado (67,11%). Portanto, o modelo identifica corretamente a maior parte dos alertas, porém deixa passar cerca de um terço dos ataques que deveriam ser detectados.

O desempenho é explicado em parte pela maior dificuldade do conjunto `KDDTest+`: ele contém 37 tipos específicos de ataque, dos quais 17 não aparecem no conjunto de treino. Essa distribuição externa torna o recall mais relevante do que uma simples análise da acurácia global.

---

## 4. Análise Crítica de Erros e Limiar de Decisão em Produção

### 4.1 Erro Mais Crítico: Falso Negativo
Em um Sistema de Detecção de Intrusão (IDS) operando em produção, o **Falso Negativo** (classificar uma conexão de ataque como `normal`) é substancialmente mais crítico do que o **Falso Positivo** (classificar tráfego legítimo como `ataque`).

* **Impacto do Falso Negativo:** Representa uma falha silenciosa de segurança. O ataque não é bloqueado nem alertado, permitindo exfiltração de dados, indisponibilidade de serviços críticos (DoS) ou comprometimento completo do servidor.
* **Impacto do Falso Positivo:** Gera um alerta indevido que pode ser triado pela equipe de segurança (SOC) ou mitigado por regras secundárias, causando apenas atrito operacional temporário sem comprometer a integridade da rede.

### 4.2 Impacto na Definição do Limiar de Decisão
Como o objetivo operacional é minimizar falsos negativos — maximizando o **Recall** da classe `1` (Ataque) —, deve-se **reduzir o limiar de decisão** abaixo de `0,5` (por exemplo, para valores entre `0,25` e `0,35`, calibrados via curva Precisão-Recall no conjunto de validação). Ao baixar o limiar, conexões suspeitas com probabilidade intermediária passam a ser classificadas como ataque, elevando a sensibilidade de detecção do sistema em troca de um aumento controlado nos falsos positivos.

O limiar recomendado não deve ser escolhido diretamente no conjunto de teste, pois isso introduziria otimização sobre os dados usados na avaliação. Os valores de `0,25` a `0,35` são apenas uma faixa inicial a ser avaliada na validação, por meio da curva Precisão-Recall e de um custo explícito para falsos negativos e falsos positivos.