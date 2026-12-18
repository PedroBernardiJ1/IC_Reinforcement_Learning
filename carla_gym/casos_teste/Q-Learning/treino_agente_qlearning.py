import os
import csv
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from carla_grid_env import CarlaGridEnv, resumir_avaliacao, imprimir_resumo_avaliacao  # Mesma pasta

# Resolve automaticamente a raiz do repositório (carla_gym), independente de onde o script for executado
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DIR_LOGS = RAIZ_PROJETO / "logs" / "qlearning"
DIR_CHECKPOINTS = RAIZ_PROJETO / "checkpoints" / "qlearning"

# Parâmetros compartilhados do experimento (manter idênticos na avaliação, no experimento de discretização
# e no config_ppo.py do PPO)
INDICE_SPAWN = 0
DISTANCIA_OBJETIVO = 120.0
RECOMPENSA_OBJETIVO = 500.0

# Parâmetro de resolução do grid (a avaliação lê o valor salvo no .npz, então não precisa ser copiado lá)
TAMANHO_CELULA = 15.0

# Semente do sorteio da exploração (epsilon-greedy). Mesma semente = mesmo treino, sorteio por sorteio
SEMENTE = 0

# --- ORIGEM DOS EPISÓDIOS DE TREINO ---
# Valor padrão. Também dá para escolher no terminal, sem editar o arquivo (o terminal tem prioridade):
#   python treino_agente_qlearning.py --origem aleatoria
#   python treino_agente_qlearning.py --origem fixa
# O modo vai no nome dos arquivos da execução: q_table_carla_2_aleatoria.npz, qlearning_2_aleatoria.csv...

# 1 - ORIGEM ALEATÓRIA: cada episódio começa numa célula sorteada do mapa (para aprender o mapa inteiro, não uma rota)
ORIGEM_ALEATORIA = True

# 2 - ORIGEM FIXA: todo episódio começa no mesmo ponto do PPO (como as execuções anteriores; reproduz a execução 1)
# ORIGEM_ALEATORIA = False

# --- PLOTAGEM DE GRÁFICOS ---

# 1 - NOVO TREINO, NORMAL
APENAS_PLOTAR_EXECUCAO = None

# 2 - Passa o número de uma execução anterior: só refaz os gráficos a partir do CSV, sem abrir o CARLA
# APENAS_PLOTAR_EXECUCAO = 1

# ----------------------------

# Como cada modo aparece no nome dos arquivos ("" = arquivos de antes do modo ir para o nome)
SUFIXOS_MODO = ("_fixa", "_aleatoria", "")

def ler_argumentos():

    parser = argparse.ArgumentParser(description="Treino do Q-Learning no grid do CARLA (Town01)")
    parser.add_argument(
        "--origem", choices=["fixa", "aleatoria"], default=None,
        help="Onde cada episódio de treino começa. Sem esta opção, vale o ORIGEM_ALEATORIA do arquivo."
    )
    return parser.parse_args()

def obter_proximo_id():

    # Encontra o primeiro número livre entre logs e checkpoints para nunca sobrescrever treinos antigos.
    # A numeração é uma só para os dois modos: um número usado por uma execução fixa não é reusado por uma aleatória
    contador = 1
    while True:
        arquivos = [
            caminho
            for sufixo in SUFIXOS_MODO
            for caminho in (
                DIR_LOGS / f"grafico_qlearning_{contador}{sufixo}.png",
                DIR_LOGS / f"grafico_sucesso_qlearning_{contador}{sufixo}.png",
                DIR_LOGS / f"qlearning_{contador}{sufixo}.csv",
                DIR_CHECKPOINTS / f"q_table_carla_{contador}{sufixo}.npy",   # Formato antigo: só a tabela
                DIR_CHECKPOINTS / f"q_table_carla_{contador}{sufixo}.npz",   # Formato novo: tabela + geometria do grid
            )
        ]

        if not any(arquivo.exists() for arquivo in arquivos):
            return contador
        contador += 1

def encontrar_csv_da_execucao(n):

    # O CSV da execução n, qualquer que seja o modo no nome
    for sufixo in SUFIXOS_MODO:
        caminho = DIR_LOGS / f"qlearning_{n}{sufixo}.csv"
        if caminho.exists():
            return caminho
    return None

def salvar_historico_csv(caminho_csv, recompensas, passos, sucessos, epsilons, origens, passos_otimos):

    # Uma linha por episódio: permite refazer os gráficos ou comparar execuções depois, sem treinar de novo.
    # origem e passos_otimos: de onde o episódio partiu e o menor número de passos possível dali (muda a cada
    # episódio na origem aleatória, então é a referência para saber se o agente foi bem)
    with open(caminho_csv, "w", newline="") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(
            ["episodio", "recompensa", "passos", "sucesso", "epsilon", "origem_x", "origem_y", "passos_otimos"]
        )

        for ep, (r, p, s, e, (ox, oy), po) in enumerate(
            zip(recompensas, passos, sucessos, epsilons, origens, passos_otimos), start=1
        ):
            escritor.writerow([ep, r, p, s, e, ox, oy, po])

    print(f"Histórico do treino salvo em '{caminho_csv}'")

def carregar_historico_csv(caminho_csv):

    recompensas, passos, sucessos, origens, passos_otimos = [], [], [], [], []

    with open(caminho_csv, newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            recompensas.append(float(linha["recompensa"]))
            passos.append(int(linha["passos"]))
            sucessos.append(int(linha["sucesso"]))

            # Colunas que só existem a partir da origem aleatória (a execução 1 não tem)
            if "passos_otimos" in linha:
                origens.append((int(linha["origem_x"]), int(linha["origem_y"])))
                passos_otimos.append(int(linha["passos_otimos"]))

    origem_aleatoria = len(set(origens)) > 1
    return recompensas, passos, sucessos, (passos_otimos or None), origem_aleatoria

def calcular_media_movel(valores, janela):

    # Calcula média móvel desde o primeiro episódio (equivalente ao rolling(min_periods=1) do PPO)
    arr = np.asarray(valores, dtype=float)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    indices = np.arange(1, len(arr) + 1)
    inicios = np.maximum(0, indices - janela)
    return (cumsum[indices] - cumsum[inicios]) / (indices - inicios)

def plotar_resultados(
    recompensas, passos, sucessos, caminho_imagem, caminho_sucesso, run_id, passos_otimos=None, origem_aleatoria=False
):

    os.makedirs(os.path.dirname(caminho_imagem), exist_ok=True)

    # Média móvel de 50 episódios para suavizar a curva de aprendizado
    janela = min(50, len(recompensas))
    rew_suave = calcular_media_movel(recompensas, janela)
    passos_suave = calcular_media_movel(passos, janela)
    modo = "origem aleatória" if origem_aleatoria else "origem fixa"

    # Converte o histórico de sucesso (0/1) para percentual (%)
    sucessos_pct = np.asarray(sucessos, dtype=float) * 100.0
    sucesso_suave = calcular_media_movel(sucessos_pct, janela)
    sucesso_acumulado = np.cumsum(sucessos_pct) / np.arange(1, len(sucessos_pct) + 1)

    # Painel completo (Recompensa, Passos e Taxa de Sucesso)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 11), sharex=True)

    # Gráfico 1: Recompensa acumulada por episódio
    ax1.plot(recompensas, alpha=0.25, label="Recompensa por episódio")
    ax1.plot(rew_suave, linewidth=2, label=f"Média móvel ({janela} ep.)")
    ax1.set_ylabel("Recompensa acumulada")
    ax1.set_title(f"Evolução do Q-Learning em Grid no CARLA (Town01) - Execução {run_id} ({modo})")
    ax1.legend()
    ax1.grid(True)

    # Gráfico 2: Passos por episódio (até o destino, ou até o limite de max_steps quando não chega)
    ax2.plot(passos, alpha=0.25, color="orange", label="Passos por episódio")
    ax2.plot(passos_suave, linewidth=2, color="red", label=f"Média móvel ({janela} ep.)")

    # Na origem aleatória cada episódio tem um ótimo diferente: a linha tracejada é o "piso" que o agente pode atingir
    if passos_otimos is not None:
        ax2.plot(
            calcular_media_movel(passos_otimos, janela), linewidth=1.5, linestyle="--", color="black",
            label=f"Passos ótimos da origem sorteada - média móvel ({janela} ep.)"
        )
    ax2.set_ylabel("Passos até o destino")
    ax2.legend()
    ax2.grid(True)

    # Gráfico 3: Taxa de sucesso por episódio
    ax3.plot(
        sucesso_suave, linewidth=2, color="green",
        label=f"Taxa de sucesso - média móvel ({janela} ep.)"
    )
    ax3.plot(
        sucesso_acumulado, linewidth=1.5, linestyle="--", color="darkgreen", alpha=0.6,
        label="Taxa de sucesso acumulada"
    )
    ax3.set_xlabel("Episódio")
    ax3.set_ylabel("Taxa de sucesso (%)")
    ax3.set_ylim(-5, 105)
    ax3.legend()
    ax3.grid(True)

    fig.tight_layout()
    fig.savefig(caminho_imagem, dpi=150)
    print(f"Gráfico completo salvo em '{caminho_imagem}'")

    # Gráfico dedicado: Taxa de Sucesso x Episódios
    fig_s, ax_s = plt.subplots(figsize=(10, 5))
    ax_s.plot(
        sucesso_suave, linewidth=2, color="green",
        label=f"Taxa de sucesso - média móvel ({janela} ep.)"
    )
    ax_s.plot(
        sucesso_acumulado, linewidth=1.5, linestyle="--", color="darkgreen", alpha=0.6,
        label="Taxa de sucesso acumulada"
    )
    ax_s.set_title(f"Taxa de Sucesso × Episódios - Q-Learning no CARLA (Town01) - Execução {run_id} ({modo})")
    ax_s.set_xlabel("Episódio")
    ax_s.set_ylabel("Taxa de sucesso (%)")
    ax_s.set_ylim(-5, 105)
    ax_s.legend()
    ax_s.grid(True)

    fig_s.tight_layout()
    fig_s.savefig(caminho_sucesso, dpi=150)
    plt.close(fig_s)
    print(f"Gráfico de taxa de sucesso salvo em '{caminho_sucesso}'")

    # --- COMENTAR CASO NÃO QUEIRA ABRIR A JANELA DO GRÁFICO (RODAR EM LOTE) ---

    plt.show()

    # --------------------------------------------------------------------------

def main():

    os.makedirs(DIR_LOGS, exist_ok=True)
    os.makedirs(DIR_CHECKPOINTS, exist_ok=True)

    # Só refaz os gráficos de uma execução anterior a partir do CSV, sem abrir o CARLA
    if APENAS_PLOTAR_EXECUCAO is not None:

        n = APENAS_PLOTAR_EXECUCAO
        caminho_csv = encontrar_csv_da_execucao(n)

        if caminho_csv is None:
            print(f"CSV da execução {n} não encontrado em '{DIR_LOGS}' (os treinos de antes da reorganização estão em logs/qlearning/treinos_antigos).")
            return

        # "qlearning_2_aleatoria.csv" -> "2_aleatoria": os gráficos refeitos ficam com o mesmo nome dos originais
        nome = caminho_csv.stem[len("qlearning_"):]
        recompensas, passos, sucessos, passos_otimos, origem_aleatoria = carregar_historico_csv(caminho_csv)
        plotar_resultados(
            recompensas, passos, sucessos,
            str(DIR_LOGS / f"grafico_qlearning_{nome}.png"),
            str(DIR_LOGS / f"grafico_sucesso_qlearning_{nome}.png"),
            n, passos_otimos, origem_aleatoria
        )
        return

    # Modo desta execução: o do terminal (--origem), se foi passado; senão, o do arquivo
    argumentos = ler_argumentos()
    origem_aleatoria = (argumentos.origem == "aleatoria") if argumentos.origem else ORIGEM_ALEATORIA
    sufixo = "_aleatoria" if origem_aleatoria else "_fixa"

    # Define o número único desta execução para sincronizar gráficos, CSV e Tabela Q
    run_id = obter_proximo_id()
    caminho_qtable = str(DIR_CHECKPOINTS / f"q_table_carla_{run_id}{sufixo}.npz")
    caminho_csv = str(DIR_LOGS / f"qlearning_{run_id}{sufixo}.csv")
    caminho_grafico = str(DIR_LOGS / f"grafico_qlearning_{run_id}{sufixo}.png")
    caminho_sucesso = str(DIR_LOGS / f"grafico_sucesso_qlearning_{run_id}{sufixo}.png")

    modo = "origem aleatória" if origem_aleatoria else "origem fixa"
    print(f"Iniciando ambiente Grid no CARLA (Q-Learning - Execução {run_id} | semente {SEMENTE} | {modo})...")
    env = CarlaGridEnv(
        tamanho_celula=TAMANHO_CELULA,
        modo_visual=False,
        indice_spawn=INDICE_SPAWN,
        distancia_objetivo=DISTANCIA_OBJETIVO,
        recompensa_objetivo=RECOMPENSA_OBJETIVO
    )

    # Hiperparâmetros clássicos do Q-Learning (mesma equação de Bellman do Táxi)
    episodios = 3000
    alpha = 0.1           # Taxa de aprendizado
    gamma = 0.99          # Fator de desconto (alto para propagar recompensa em rotas longas)
    epsilon = 1.0         # Exploração inicial (100% aleatório)
    epsilon_min = 0.05    # Exploração mínima
    epsilon_decay = 0.9985  # Por episódio: o epsilon chega ao mínimo por volta do episódio 2000

    # Inicializa a Tabela Q zerada: [num_estados x 4 ações]
    q_table = np.zeros((env.observation_space.n, env.action_space.n))

    # Gerador próprio, com semente, para todo sorteio do agente (em vez do np.random global, que não tinha semente)
    rng = np.random.default_rng(SEMENTE)

    historico_recompensas = []
    historico_passos = []
    historico_sucessos = []
    historico_epsilon = []
    historico_origens = []
    historico_passos_otimos = []

    # Menor número de passos de cada célula até o destino (referência para os episódios de origem sorteada)
    distancias_otimas = env.distancias_ate(env.destino_coord)

    try:

        print(f"\nIniciando treinamento Q-Learning por {episodios} episódios...")

        for ep in range(episodios):

            # A semente do ambiente vai só no primeiro reset (padrão do Gymnasium); os seguintes continuam a sequência
            # A semente também controla o sorteio da origem (feito pelo ambiente)
            estado, _ = env.reset(seed=SEMENTE if ep == 0 else None, options={"origem_aleatoria": origem_aleatoria})
            origem_ep = env.coord_atual
            epsilon_ep = epsilon
            recompensa_total = 0.0
            passos = 0
            terminou = False
            sucesso_ep = False

            while not terminou:

                # Política Epsilon-Greedy
                if rng.random() < epsilon:
                    acao = int(rng.integers(env.action_space.n))
                else:
                    acao = int(np.argmax(q_table[estado]))

                proximo_estado, recompensa, terminated, truncated, info = env.step(acao)

                # Equação de Bellman do Q-Learning. O futuro só é zerado quando o episódio termina de verdade (chegou):
                # no corte por limite de passos (truncated) o estado seguinte ainda tem valor
                melhor_futuro = 0.0 if terminated else np.max(q_table[proximo_estado])
                q_table[estado, acao] += alpha * (recompensa + gamma * melhor_futuro - q_table[estado, acao])

                estado = proximo_estado
                recompensa_total += recompensa
                passos += 1
                sucesso_ep = info.get("is_success", False)
                terminou = terminated or truncated

            # Decaimento da exploração
            epsilon = max(epsilon_min, epsilon * epsilon_decay)

            historico_recompensas.append(recompensa_total)
            historico_passos.append(passos)
            historico_sucessos.append(1 if sucesso_ep else 0)
            historico_epsilon.append(epsilon_ep)
            historico_origens.append(origem_ep)
            historico_passos_otimos.append(distancias_otimas[origem_ep])

            if (ep + 1) % 500 == 0:
                media_rew = np.mean(historico_recompensas[-100:])
                media_passos = np.mean(historico_passos[-100:])
                taxa_sucesso = np.mean(historico_sucessos[-100:]) * 100.0
                print(
                    f"Episódio {ep + 1:4d}/{episodios} | "
                    f"Recompensa média (100 ep): {media_rew:6.1f} | "
                    f"Passos médios: {media_passos:5.1f} | "
                    f"Sucesso: {taxa_sucesso:5.1f}% | "
                    f"Epsilon: {epsilon:.3f}"
                )

        # Salva a Tabela Q junto com a geometria do grid (e a semente e os hiperparâmetros, para registro).
        # Com a geometria, a avaliação consegue conferir que a tabela é deste grid, célula por célula
        np.savez(
            caminho_qtable,
            q_table=q_table,
            semente=np.int64(SEMENTE),
            origem_aleatoria=np.bool_(origem_aleatoria),
            episodios=np.int64(episodios),
            alpha=np.float64(alpha),
            gamma=np.float64(gamma),
            epsilon_min=np.float64(epsilon_min),
            epsilon_decay=np.float64(epsilon_decay),
            **env.exportar_geometria()
        )
        print(f"\nTabela Q salva com sucesso em '{caminho_qtable}'")

        # Testa a política gulosa saindo de TODAS as células (só a lógica do grid, instantâneo)
        print("\nAvaliação da política aprendida:")
        imprimir_resumo_avaliacao(resumir_avaliacao(env.avaliar_politica_gulosa(q_table)))

        # --- COMENTAR CASO NÃO QUEIRA VISUALIZAÇÃO 3D NO CARLA ---

        print("\nIniciando demonstração visual na janela do CARLA (da origem fixa até o destino fixo)...")
        env.definir_modo_visual(True)

        estado, _ = env.reset()
        terminou = False
        passos_demo = 0
        recompensa_demo = 0.0
        sucesso_demo = False

        while not terminou:
            acao = int(np.argmax(q_table[estado]))
            estado, recompensa, terminated, truncated, info = env.step(acao)
            recompensa_demo += recompensa
            passos_demo += 1
            sucesso_demo = info.get("is_success", False)
            terminou = terminated or truncated

        status = "OBJETIVO ATINGIDO!" if sucesso_demo else "Não atingiu o objetivo"
        print(
            f"Demonstração concluída ({status}) em {passos_demo} passos "
            f"(ótimo: {env.passos_otimos}) | Recompensa: {recompensa_demo:.1f}"
        )

        # ---------------------------------------------------------

    except KeyboardInterrupt:

        print("\nExecução interrompida manualmente pelo usuário.")

    finally:

        print("\nLimpando atores e encerrando conexão com o CARLA...")
        env.close()

        if len(historico_recompensas) > 0:
            salvar_historico_csv(
                caminho_csv, historico_recompensas, historico_passos, historico_sucessos, historico_epsilon,
                historico_origens, historico_passos_otimos
            )
            plotar_resultados(
                historico_recompensas,
                historico_passos,
                historico_sucessos,
                caminho_grafico,
                caminho_sucesso,
                run_id,
                historico_passos_otimos if origem_aleatoria else None,
                origem_aleatoria
            )

if __name__ == '__main__':
    main()
    