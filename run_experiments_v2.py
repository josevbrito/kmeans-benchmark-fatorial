import time
import pandas as pd
import numpy as np
import tracemalloc
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs
import os

# --- 1. Definição do Planejamento Fatorial 2^3 ---

# Fatores e Níveis
factor_A_levels = { -1: "KMeans", 1: "MiniBatch" }
factor_B_levels = { -1: 10_000, 1: 100_000 }
factor_C_levels = { -1: 10, 1: 50 }

# Configurações
N_REPLICAS = 5
N_CLUSTERS = 8
RANDOM_STATE = 42

print(f"Iniciando Experimento Fatorial 2^3 com {N_REPLICAS} réplicas...")
print("Métricas: Média, Desvio Padrão e P95 (Percentil 95)\n")

results_list = []
execution_id = 1

# --- 2. Loop Experimental ---

for lev_C in [-1, 1]:      # Dimensão (Features)
    for lev_B in [-1, 1]:  # Volume (Linhas)
        for lev_A in [-1, 1]: # Algoritmo
            
            algo_name = factor_A_levels[lev_A]
            n_samples = factor_B_levels[lev_B]
            n_features = factor_C_levels[lev_C]
            
            print(f"Exec {execution_id}: {algo_name} | {n_samples} linhas | {n_features} feats")

            # Armazena as réplicas
            raw_times = []
            raw_mems = []
            
            for r in range(N_REPLICAS):
                # 1. Geração de dados (Seed variável por réplica para garantir aleatoriedade)
                X, _ = make_blobs(n_samples=n_samples, n_features=n_features, 
                                  centers=N_CLUSTERS, random_state=RANDOM_STATE + r)
                
                # 2. Setup Modelo
                if algo_name == "KMeans":
                    model = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
                else:
                    model = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10, batch_size=256)
                
                # 3. Medição
                tracemalloc.start()
                start = time.time()
                model.fit(X)
                end = time.time()
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                
                raw_times.append(end - start)
                raw_mems.append(peak / 1024 / 1024)
            
            # --- CÁLCULO DAS ESTATÍSTICAS ROBUSTAS ---
            # Tempo
            time_mean = np.mean(raw_times)
            time_std = np.std(raw_times, ddof=1) # Desvio padrão amostral
            time_p95 = np.percentile(raw_times, 95) # O "quase pior caso"
            
            # Memória
            mem_mean = np.mean(raw_mems)
            
            # Salva linha consolidada
            results_list.append({
                "Exec": execution_id,
                "Algoritmo": algo_name,
                "Volume": n_samples,
                "Dimensao": n_features,
                "A": lev_A,
                "B": lev_B,
                "C": lev_C,
                # Métricas Estatísticas
                "Tempo_Media": time_mean,
                "Tempo_Std": time_std,
                "Tempo_P95": time_p95,
                "Memoria_Media": mem_mean,
                "N_Replicas": N_REPLICAS
            })
            execution_id += 1

# Salvando...
if not os.path.exists("results"):
    os.makedirs("results")

df = pd.DataFrame(results_list)
df.to_csv("results/dados_2k3_estatisticos.csv", index=False)
print("\nExperimento finalizado! Dados salvos em results/dados_2k3_estatisticos.csv")