# Projeto: Avaliação de Desempenho de Algoritmos de Clusterização (K-Means)

Este projeto foi desenvolvido para a disciplina de Avaliação de Desempenho, aplicando um Planejamento Fatorial $2^2$ para analisar o desempenho computacional de algoritmos de clusterização.

## [cite_start]1. Objetivos do Experimento [cite: 450]

* Avaliar e comparar o **tempo de execução** e o **pico de consumo de memória** de duas variantes do algoritmo K-Means.
* Analisar o impacto do **tamanho do conjunto de dados** no desempenho de cada algoritmo.
* Medir a **interação** entre o tipo de algoritmo e o tamanho do dataset, para verificar se o ganho de um algoritmo depende do volume de dados.

## 2. Metodologia

[cite_start]Foi utilizado um **Planejamento Fatorial Completo $2^k$** [cite: 338][cite_start], especificamente um $2^2$ (dois fatores, cada um com dois níveis)[cite: 305].

### [cite_start]3. Fatores e Níveis [cite: 452]

| Fator | Descrição | Nível -1 (Baixo) | Nível +1 (Alto) |
| :--- | :--- | :--- | :--- |
| **A (Algoritmo)** | A implementação do K-Means | `KMeans` (Padrão) | `MiniBatchKMeans` |
| **B (Dataset)** | Tamanho do conjunto de dados | 10.000 amostras | 100.000 amostras |

### [cite_start]4. Métricas de Desempenho (Respostas) [cite: 457]

* **Tempo de Execução (s):** Tempo total para o algoritmo convergir (`.fit()`).
* **Pico de Memória (MB):** Memória RAM máxima alocada pelo processo durante a execução.

## 5. Como Executar o Experimento

1.  Clone o repositório:
    ```bash
    git clone [https://github.com/SEU-USUARIO/kmeans-benchmark-fatorial.git](https://github.com/SEU-USUARIO/kmeans-benchmark-fatorial.git)
    cd kmeans-benchmark-fatorial
    ```

2.  Crie um ambiente virtual e instale as dependências:
    ```bash
    python -m venv venv
    source venv/bin/activate  # ou .\\venv\\Scripts\\activate no Windows
    pip install -r requirements.txt
    ```

3.  Execute o script de experimentação:
    ```bash
    python run_experiment.py
    ```

4.  Os resultados serão salvos em `results/experiment_results.csv`.