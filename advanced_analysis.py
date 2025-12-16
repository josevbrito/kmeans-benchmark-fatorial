import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuração de Estilo dos Gráficos
sns.set_theme(style="whitegrid")

# 1. Carregando os Dados
try:
    df = pd.read_csv("results/dados_2k3_estatisticos.csv")
except FileNotFoundError:
    print("Erro: Execute 'run_experiment_v3.py' primeiro.")
    exit()

# 2. Calculo do Intervalo de Confiança (IC 95%) usando t-Student
# Fórmula: IC = t_critico * (desvio_padrao / raiz(n))
def calculate_ci(row):
    n = row['N_Replicas']
    if n < 2: return 0
    confidence = 0.95
    # t_critico para n-1 graus de liberdade
    t_crit = stats.t.ppf((1 + confidence) / 2., n-1)
    se = row['Tempo_Std'] / np.sqrt(n) # Erro padrão
    margin_of_error = t_crit * se
    return margin_of_error

df['IC_95'] = df.apply(calculate_ci, axis=1)

# 3. Calculo das Colunas de Interação (Sinais)
df['AB'] = df['A'] * df['B']
df['AC'] = df['A'] * df['C']
df['BC'] = df['B'] * df['C']
df['ABC'] = df['A'] * df['B'] * df['C']

# Organização das colunas
cols_view = ['Exec', 'Volume', 'Algoritmo', 'Dimensao', 
             'A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC', 
             'Tempo_Media', 'IC_95', 'Tempo_P95']
df_final = df[cols_view].copy()

# --- ANÁLISE FATORIAL (Efeitos e SS) ---
def calculate_factorial_stats(values, factors_df):
    terms = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']
    grand_mean = np.mean(values)
    sst = np.sum((values - grand_mean)**2)
    
    stats_dict = {'Efeito': {}, 'SS%': {}}
    
    for term in terms:
        signs = factors_df[term].values
        mean_plus = np.mean(values[signs == 1])
        mean_minus = np.mean(values[signs == -1])
        effect = mean_plus - mean_minus
        
        contrast = np.sum(values * signs)
        ss_term = (contrast**2) / 8
        stats_dict['Efeito'][term] = effect
        stats_dict['SS%'][term] = (ss_term / sst) * 100
        
    return stats_dict, sst

factors_only = df_final[['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']]
f_stats, sst = calculate_factorial_stats(df_final['Tempo_Media'].values, factors_only)

# Montagem do Rodapé da Tabela
rows_footer = []
row_eff = {k: f"{v:.4f}" for k,v in f_stats['Efeito'].items()}
row_eff['Tempo_Media'] = "EFEITOS"
rows_footer.append(row_eff)

row_ss = {k: f"{v:.2f}%" for k,v in f_stats['SS%'].items()}
row_ss['Tempo_Media'] = "INFLUÊNCIA"
rows_footer.append(row_ss)

footer_df = pd.DataFrame(rows_footer)
print("\n=== Tabela de Resultados com IC e P95 ===")
print(df_final)
print("\n=== Análise dos Efeitos ===")
print(footer_df)

# Salvar CSV Final
df_final.to_csv("results/tabela_final_analitica.csv", index=False)


# --- GERAÇÃO DE GRÁFICOS ---

# Gráfico 1: Interação Algoritmo (A) x Volume (B)
plt.figure(figsize=(10, 6))
sns.pointplot(data=df, x="Volume", y="Tempo_Media", hue="Algoritmo", 
              capsize=.1, errorbar=None, markers=["o", "s"])

for i, row in df.iterrows():
    color = "C0" if row['Algoritmo'] == "KMeans" else "C1"
    pass

plt.title("Interação: Algoritmo vs Volume de Dados", fontsize=14)
plt.ylabel("Tempo Médio de Execução (s)")
plt.xlabel("Volume de Dados (Linhas)")
plt.savefig("results/grafico_interacao_AxB.png")
print("\nGráfico salvo: results/grafico_interacao_AxB.png")

# Gráfico 2: Comparação de P95 (Robustez)
plt.figure(figsize=(10, 6))
df['Cenario_Label'] = "Vol:" + df['Volume'].astype(str) + "\nDim:" + df['Dimensao'].astype(str)

sns.barplot(data=df, x="Cenario_Label", y="Tempo_P95", hue="Algoritmo")
plt.title("Tempo de Pior Caso (P95) por Cenário", fontsize=14)
plt.ylabel("Tempo P95 (s)")
plt.xlabel("Cenário (Volume x Dimensão)")
plt.xticks(rotation=0)
plt.legend(title="Algoritmo")
plt.tight_layout()
plt.savefig("results/grafico_barras_P95.png")
print("Gráfico salvo: results/grafico_barras_P95.png")