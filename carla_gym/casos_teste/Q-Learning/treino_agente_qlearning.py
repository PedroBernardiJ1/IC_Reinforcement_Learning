import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from carla_grid_env import CarlaGridEnv  # Importa a classe criada na mesma pasta

# Resolve automaticamente a raiz do repositório (carla_gym), independente de onde o script for executado
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DIR_LOGS = RAIZ_PROJETO / "logs" / "qlearning"
DIR_CHECKPOINTS = RAIZ_PROJETO / "checkpoints" / "qlearning"

# Parâmetros compartilhados do experimento (manter idênticos na avaliação e no PPO)
INDICE_SPAWN = 0
DISTANCIA_OBJETIVO = 120.0
RECOMPENSA_OBJETIVO = 500.0

# Parâmetro de resolução do grid (manter idêntico na avaliação do Q-Learning)
TAMANHO_CELULA = 15.0

def obter_proximo_id():

    # Encontra o primeiro número livre entre logs e checkpoints para nunca sobrescrever treinos antigos
    contador = 1
    while True:
        existe_png = (DIR_LOGS / f"grafico_qlearning_{contador}.png").exists()
        existe_sucesso = (DIR_LOGS / f"grafico_sucesso_qlearning_{contador}.png").exists()
        existe_npy = (DIR_CHECKPOINTS / f"q_table_carla_{contador}.npy").exists()

        if not (existe_png or existe_sucesso or existe_npy):
            return contador
        contador += 1

def calcular_media_movel(valores, janela):

    # Calcula média móvel desde o primeiro episódio (equivalente ao rolling(min_periods=1) do PPO)
    arr = np.asarray(valores, dtype=float)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    indices = np.arange(1, len(arr) + 1)
    inicios = np.maximum(0, indices - janela)
    return (cumsum[indices] - cumsum[inicios]) / (indices - inicios)

def plotar_resultados(recompensas, passos, sucessos, caminho_imagem, caminho_sucesso, run_id):

    os.makedirs(os.path.dirname(caminho_imagem), exist_ok=True)

    # Média móvel de 50 episódios para suavizar a curva de aprendizado
    janela = min(50, len(recompensas))
    rew_suave = calcular_media_movel(recompensas, janela)
    passos_suave = calcular_media_movel(passos, janela)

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
    ax1.set_title(f"Evolução do Q-Learning em Grid no CARLA (Town01) - Execução {run_id}")
    ax1.legend()
    ax1.grid(True)

    # Gráfico 2: Passos até o destino por episódio
    ax2.plot(passos, alpha=0.25, color="orange", label="Passos por episódio")
    ax2.plot(passos_suave, linewidth=2, color="red", label=f"Média móvel ({janela} ep.)")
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
    ax_s.set_title(f"Taxa de Sucesso × Episódios - Q-Learning no CARLA (Town01) - Execução {run_id}")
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

    # Define o número único desta execução para sincronizar gráficos e Tabela Q
    run_id = obter_proximo_id()
    caminho_qtable = str(DIR_CHECKPOINTS / f"q_table_carla_{run_id}.npy")
    caminho_grafico = str(DIR_LOGS / f"grafico_qlearning_{run_id}.png")
    caminho_sucesso = str(DIR_LOGS / f"grafico_sucesso_qlearning_{run_id}.png")

    print(f"Iniciando ambiente Grid no CARLA (Q-Learning - Execução {run_id})...")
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
    epsilon_decay = 0.9985

    # Inicializa a Tabela Q zerada: [num_estados x 4 ações]
    q_table = np.zeros((env.observation_space.n, env.action_space.n))

    historico_recompensas = []
    historico_passos = []
    historico_sucessos = []

    try:

        print(f"\nIniciando treinamento Q-Learning por {episodios} episódios...")

        for ep in range(episodios):

            estado, _ = env.reset()
            recompensa_total = 0.0
            passos = 0
            terminou = False
            sucesso_ep = False

            while not terminou:

                # Política Epsilon-Greedy
                if np.random.rand() < epsilon:
                    acao = env.action_space.sample()
                else:
                    acao = int(np.argmax(q_table[estado]))

                proximo_estado, recompensa, terminated, truncated, info = env.step(acao)

                # Equação de Bellman do Q-Learning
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

        # Salva a Tabela Q treinada na pasta checkpoints/qlearning da raiz
        np.save(caminho_qtable, q_table)
        print(f"\nTabela Q salva com sucesso em '{caminho_qtable}'")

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
            plotar_resultados(
                historico_recompensas,
                historico_passos,
                historico_sucessos,
                caminho_grafico,
                caminho_sucesso,
                run_id
            )

if __name__ == '__main__':
    main()
    