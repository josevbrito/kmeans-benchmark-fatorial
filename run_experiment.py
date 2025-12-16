import time
import pandas as pd
import numpy as np
import tracemalloc
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs
import os

# --- 1. Definição do Planejamento Fatorial 2^3 ---

# Fator A: Algoritmo
factor_A_levels = { -1: "KMeans", 1: "MiniBatch" }

# Fator B: Tamanho do Dataset (Linhas)
factor_B_levels = { -1: 10_000, 1: 100_000 }

# Fator C: Número de Features (Colunas/Dimensões)
factor_C_levels = { -1: 10, 1: 50 }

# Configurações
N_REPLICAS = 5
N_CLUSTERS = 8
RANDOM_STATE = 42

print("Iniciando Planejamento Fatorial 2^3 (8 Cenários)...")
print(f"Fatores: A=Algoritmo, B=Dataset, C=Features")

results_list = []
execution_id = 1

# --- 2. Loop Experimental (8 Combinações) ---

for lev_C in [-1, 1]:
    for lev_B in [-1, 1]:
        for lev_A in [-1, 1]:
            
            algo_name = factor_A_levels[lev_A]
            n_samples = factor_B_levels[lev_B]
            n_features = factor_C_levels[lev_C]
            
            print(f"Exec {execution_id}: A={algo_name}, B={n_samples}, C={n_features}")

            # Réplicas
            metrics_time = []
            metrics_mem = []
            
            for r in range(N_REPLICAS):
                # Gerando dados
                X, _ = make_blobs(n_samples=n_samples, n_features=n_features, 
                                  centers=N_CLUSTERS, random_state=RANDOM_STATE + r)
                
                # Setup Modelo
                if algo_name == "KMeans":
                    model = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
                else:
                    model = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10, batch_size=256)
                
                # Medição
                tracemalloc.start()
                start = time.time()
                model.fit(X)
                end = time.time()
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                
                metrics_time.append(end - start)
                metrics_mem.append(peak / 1024 / 1024)
            
            # Salva a média das réplicas para a tabela final de resultados
            results_list.append({
                "Exec": execution_id,
                "Algoritmo": algo_name,
                "Usuarios": n_samples,
                "Banco": algo_name,
                "Features": n_features,
                "A": lev_A,
                "B": lev_B,
                "C": lev_C,
                "Tempo_s": np.mean(metrics_time),
                "Memoria_MB": np.mean(metrics_mem)
            })
            execution_id += 1

# Salvar
if not os.path.exists("results"):
    os.makedirs("results")

df = pd.DataFrame(results_list)
df.to_csv("results/dados_2k3_brutos.csv", index=False)
print("\nExperimento finalizado! Dados salvos em results/dados_2k3_brutos.csv")