import pandas as pd
import numpy as np

# 1. Carregando os Dados
df = pd.read_csv("results/dados_2k3_brutos.csv")

# 2. Cálculo das Colunas de Interação (Sinais)
# Regra de sinais: + com + = +, - com + = -, etc. Basicamente multiplicação.
df['AB'] = df['A'] * df['B']
df['AC'] = df['A'] * df['C']
df['BC'] = df['B'] * df['C']
df['ABC'] = df['A'] * df['B'] * df['C']

# Vamos organizar as colunas na ordem bonita
cols_order = ['Exec', 'Usuarios', 'Algoritmo', 'Features', 
              'A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC', 
              'Tempo_s', 'Memoria_MB']
df = df[cols_order]

# 3. Função para calcular as estatísticas do rodapé (Efeitos, SS, %)
def calculate_footer_stats(values, factors_df):
    
    stats = {}
    
    # Lista de termos para calcular
    terms = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']
    
    # Soma Total dos Quadrados (SST)
    # SST = soma((y - media_global)^2)
    grand_mean = np.mean(values)
    sst = np.sum((values - grand_mean)**2)
    
    stats['Efeito'] = {}
    stats['Media -1'] = {}
    stats['Media +1'] = {}
    stats['SS'] = {}
    stats['SS%'] = {}
    
    for term in terms:
        signs = factors_df[term].values
        
        # Cálculo das médias dos níveis +1 e -1
        mean_plus = np.mean(values[signs == 1])
        mean_minus = np.mean(values[signs == -1])
        
        # Efeito = Média(+) - Média(-)
        effect = mean_plus - mean_minus
        
        # Contraste (para cálculo do SS) = Soma(+) - Soma(-)
        # Em 2^3 com 1 réplica por linha (já que tiramos a média antes), 
        # SS = (Contraste^2) / 8  OU  SS = 2 * (Efeito)^2
        # Vamos usar a fórmula via Efeito que é mais segura aqui:
        # SS = n * (Efeito/2)^2 * (2^k)? Não, vamos usar a clássica do contraste.
        # Contraste = (mean_plus * 4) - (mean_minus * 4)
        contrast = np.sum(values * signs)
        ss_term = (contrast**2) / 8
        
        stats['Efeito'][term] = effect
        stats['Media -1'][term] = mean_minus
        stats['Media +1'][term] = mean_plus
        stats['SS'][term] = ss_term
        stats['SS%'][term] = (ss_term / sst) * 100

    return stats, sst, grand_mean

# 4. Cálculo das Estatísticas para a métrica principal (Tempo_s)
metric_col = 'Tempo_s'
factors_only = df[['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']]
stats, sst, grand_mean = calculate_footer_stats(df[metric_col].values, factors_only)

# 5. Montar o DataFrame Final formatado (String) para salvar como CSV visual
# Criamos linhas vazias para espaçamento
final_rows = []

# Adiciona os dados brutos
for index, row in df.iterrows():
    r = row.to_dict()
    # Formata floats
    r['Tempo_s'] = f"{r['Tempo_s']:.4f}"
    r['Memoria_MB'] = f"{r['Memoria_MB']:.2f}"
    final_rows.append(r)

# Função auxiliar para criar linha de rodapé
def create_footer_row(label, data_dict, suffix=""):
    row = {k: "" for k in df.columns}
    row['Exec'] = ""
    row['Usuarios'] = ""
    row['Algoritmo'] = ""
    row['Features'] = label
    
    # Preenche as colunas A..ABC
    for term in ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']:
        val = data_dict.get(term, 0)
        row[term] = f"{val:.4f}{suffix}"
    return row

# Linha de Efeitos
row_eff = create_footer_row("Efeito do Fator", stats['Efeito'])
row_eff['Tempo_s'] = f"Média Global: {grand_mean:.4f}"
final_rows.append(row_eff)

# Médias Níveis
final_rows.append(create_footer_row("Médias Nível -1", stats['Media -1']))
final_rows.append(create_footer_row("Médias Nível +1", stats['Media +1']))

# SS
final_rows.append(create_footer_row("Soma Quad. (SS)", stats['SS']))
final_rows[-1]['Tempo_s'] = f"SST: {sst:.4f}"

# Porcentagem
final_rows.append(create_footer_row("Influência (%)", stats['SS%'], "%"))

# Converter para DF final
final_df = pd.DataFrame(final_rows)

# Reordenar colunas para ficar idêntico ao pedido
cols_final = ['Exec', 'Usuarios', 'Algoritmo', 'Features', 
              'A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC', 
              'Tempo_s', 'Memoria_MB']
final_df = final_df[cols_final]

# Salvar
output_file = "results/tabela_final_formatada.csv"
final_df.to_csv(output_file, index=False)

print("="*50)
print(f"Tabela gerada com sucesso: {output_file}")
print("="*50)
print(final_df)