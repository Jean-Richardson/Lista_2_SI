# Problema 1 – Rede Adaline para Classificação de Retornos de Radares Ionosféricos

**Disciplina:** PAM0466 – Sistemas Inteligentes (UFERSA – Campus Pau dos Ferros)  
**Dataset:** Ionosphere (UCI Machine Learning Repository)

---

## 1. Preparação dos Dados e Justificativa Algébrica da Normalização

### 1.1 Pré-processamento
* **Amostras e Atributos:** O conjunto original possui 351 amostras e 34 atributos contínuos.
* **Recodificação do Alvo:** As classes originais foram mapeadas para valores bipolares: `good` $\rightarrow +1$ (225 amostras) e `bad` $\rightarrow -1$ (126 amostras).
* **Limpeza:** Não foram identificados valores ausentes (`NaN`). Contudo, o segundo atributo (`attr_2`) apresentou variância nula (valor constante igual a `0` em todas as amostras) e foi removido antes da normalização para evitar divisão por zero.
* **Padronização Z-score:** Aplicada após a divisão treino/teste (ajustada exclusivamente sobre o conjunto de treino para evitar vazamento de dados), transformando cada atributo para média $\mu = 0$ e desvio-padrão $\sigma = 1$.

### 1.2 Justificativa Algébrica para a Estabilidade da Regra Delta
A Rede Adaline busca minimizar a função de custo do Erro Quadrático Médio (MSE):

$$J(\mathbf{w}) = \frac{1}{2N} \sum_{i=1}^{N} \left(y^{(i)} - \mathbf{w}^T \mathbf{x}^{(i)}\right)^2$$

A atualização dos pesos pela Regra Delta (Gradiente Descendente) é dada por:

$$\Delta \mathbf{w} = -\eta \nabla J(\mathbf{w}) = \frac{\eta}{N} \sum_{i=1}^{N} \left(y^{(i)} - \mathbf{w}^T \mathbf{x}^{(i)}\right) \mathbf{x}^{(i)}$$

A estabilidade do gradiente descendente em lote para essa função quadrática depende dos autovalores da matriz de autocorrelação dos dados de entrada, $\mathbf{R} = \frac{1}{N}\mathbf{X}^T\mathbf{X}$. Sob as hipóteses desse método, um critério de estabilidade é:

$$0 < \eta < \frac{2}{\lambda_{\max}}$$

onde $\lambda_{\max}$ representa o maior autovalor de $\mathbf{R}$.

Quando os atributos possuem escalas heterogêneas, as curvas de nível de $J(\mathbf{w})$ podem ficar alongadas, tornando o gradiente descendente lento ou oscilatório. A padronização **Z-score** centraliza cada atributo e equaliza suas variâncias marginais, o que pode melhorar o condicionamento e facilitar o treinamento. Ela, porém, não elimina correlações entre atributos, não garante $\lambda_{\max} \approx \lambda_{\min}$ nem, por si só, garante convergência. Além disso, o notebook usa atualizações estocásticas; portanto, o limite acima serve como referência teórica para o gradiente em lote, enquanto o comportamento das taxas avaliadas deve ser confirmado empiricamente pelas curvas de perda.

---

## 2. Estudo da Taxa de Aprendizagem ($\eta$)

Os dados foram particionados de forma estratificada em **80% para treino (280 amostras)** e **20% para teste (71 amostras)**. Mantendo fixo o limite de $N = 200$ épocas, foram avaliadas cinco taxas de aprendizagem:

* **$\eta = 10^{-4}$:** Convergência excessivamente lenta; em 200 épocas o modelo ainda não alcança o patamar mínimo de erro.
* **$\eta = 10^{-3}$:** Apresenta decaimento suave, monotônico e estável, atingindo o menor valor da função de perda sem oscilações.
* **$\eta = 10^{-2}$:** Apresenta convergência mais rápida no início, com maior variação da perda do que $\eta = 10^{-3}$.
* **$\eta = 5 \times 10^{-2}$ e $\eta = 10^{-1}$:** Divergiram empiricamente nesta execução, com explosão dos valores da perda. Não foi calculado $\lambda_{\max}$; por isso, essa observação não é apresentada como uma verificação direta do limite teórico.

**Escolha:** O valor **$\eta = 10^{-3}$** foi selecionado por proporcionar o melhor compromisso entre estabilidade numérica, suavidade na curva de convergência e minimização do erro.

### Observação da convergência
A execução confirmou a divergência: as perdas finais para $\eta = 5\times10^{-2}$ e $\eta = 10^{-1}$ alcançaram, respectivamente, aproximadamente $3,13\times10^{23}$ e $1,84\times10^{24}$. O notebook plota agora as cinco curvas em escala logarítmica para que as taxas divergentes também possam ser comparadas sem ocultar as demais.

---

## 3. Avaliação no Conjunto de Teste

Com o modelo treinado utilizando $\eta = 10^{-3}$, as métricas obtidas sobre as 71 amostras do conjunto de teste foram:

| Métrica | Valor |
| :--- | :---: |
| **Acurácia Global** | **91,55%** |
| **Precisão (Classe +1 / good)** | **0,8846** |
| **Recall (Classe +1 / good)** | **1,0000** |
| **F1-Score (Classe +1 / good)** | **0,9388** |

### Matriz de Confusão

| Real \ Predito | Good (+1) | Bad (-1) |
| :--- | :---: | :---: |
| **Good (+1)** | 46 | 0 |
| **Bad (-1)** | 6 | 19 |

O modelo classificou corretamente todas as 46 amostras reais da classe `good`. Entre as 25 amostras reais da classe `bad`, 19 foram classificadas corretamente e 6 foram consideradas `good`, produzindo 6 falsos positivos. Consequentemente, o recall da classe `bad` foi de 76% ($19/25$), enquanto a precisão da classe `good` foi de 88,46% ($46/52$).

---

## 4. Análise Crítica dos Erros em Operação Real

Em um sistema real de monitoramento ionosférico voltado a telecomunicações em alta frequência (HF) e navegação por satélite (GPS/GNSS), o erro mais crítico é o **Falso Positivo** — classificar um retorno realmente **`bad` (-1)** como se fosse **`good` (+1)**.

### Justificativa
* **Consequência do Falso Positivo:** Um retorno `bad` indica ausência de estrutura eletrônica coerente na ionosfera, significando que os sinais atravessam a camada sem reflexão útil ou sofrem forte cintilação/interferência. Ao classificar erroneamente essa condição como `good`, o sistema sinaliza falsamente que o canal está estável. Isso pode levar a falhas inesperadas de comunicação em operações críticas (aviação, navegação marítima) e degradação severa na precisão de posicionamento sem que protocolos de contingência sejam acionados.
* **Consequência do Falso Negativo:** Classificar um retorno `good` como `bad` gera apenas um alarme falso de indisponibilidade, induzindo o sistema a adotar medidas conservadoras (como redundância ou troca de frequência), sem comprometer a integridade operacional.

Portanto, em ambiente de produção, deve-se priorizar a redução de falsos positivos (maximizando a **Precisão** da classe `good` / **Recall** da classe `bad`).

## 5. Avaliação Crítica do Modelo Obtido

Os resultados no conjunto de teste apresentam bom desempenho global (acurácia de 91,55%) e classificam todas as amostras `good` corretamente (recall de 100%). Porém, o modelo apresenta 6 falsos positivos: amostras reais `bad` foram classificadas como `good`. Isso corresponde a 24% das 25 amostras dessa classe e ao recall de 76% da classe `bad`.

Portanto, embora o modelo seja consistente na identificação da classe `good`, ele ainda não atende plenamente ao requisito operacional mais crítico definido na seção anterior: minimizar os falsos positivos. Para uso real, seria necessário ajustar o limiar de decisão ou incorporar uma estratégia que favoreça a precisão da classe `good` e o recall da classe `bad`, possivelmente aceitando um número maior de alarmes falsos em troca de maior segurança operacional.