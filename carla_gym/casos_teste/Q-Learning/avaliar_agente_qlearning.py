import time
from pathlib import Path
import numpy as np
from carla_grid_env import CarlaGridEnv  # Importa a classe criada na mesma pasta

# Resolve automaticamente a raiz do repositório (carla_gym)
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DIR_CHECKPOINTS = RAIZ_PROJETO / "checkpoints" / "qlearning"

# Parâmetros compartilhados do experimento (manter idênticos ao treino e ao PPO)
INDICE_SPAWN = 0
DISTANCIA_OBJETIVO = 120.0
RECOMPENSA_OBJETIVO = 500.0

# Parâmetro de resolução do grid (manter idêntico ao treino do Q-Learning)
TAMANHO_CELULA = 15.0

def encontrar_qtable_mais_recente():

    arquivos = sorted(
        DIR_CHECKPOINTS.glob("q_table_carla*.npy"),
        key=lambda p: p.stat().st_mtime
    )

    if not arquivos:
        raise FileNotFoundError(f"Nenhuma Tabela Q encontrada em '{DIR_CHECKPOINTS}'.")

    return arquivos[-1]

def main():

    # --- ESCOLHA UMA DAS DUAS OPÇÕES A SEGUIR ---

    # 1 - Carrega automaticamente a Tabela Q mais recente salva em checkpoints/qlearning/
    caminho_qtable = encontrar_qtable_mais_recente()

    # 2 - Carrega uma execução específica manualmente (troque o número conforme desejado)
    # caminho_qtable = DIR_CHECKPOINTS / "q_table_carla_1.npy"

    # --------------------------------------------

    q_table = np.load(caminho_qtable)
    print(f"Tabela Q carregada de: '{caminho_qtable}'")

    print("Iniciando ambiente Grid no CARLA em modo visual...")
    env = CarlaGridEnv(
        tamanho_celula=TAMANHO_CELULA,
        modo_visual=True,
        indice_spawn=INDICE_SPAWN,
        distancia_objetivo=DISTANCIA_OBJETIVO,
        recompensa_objetivo=RECOMPENSA_OBJETIVO
    )

    # Quantidade de episódios na rota fixa
    num_episodios = 5
    sucessos = 0

    try:

        # Garante que a Tabela Q carregada pertence ao mesmo tamanho de grid (evita erro com treinos antigos)
        if q_table.shape[0] != env.observation_space.n:
            raise ValueError(
                f"Tabela Q incompatível: o arquivo tem {q_table.shape[0]} estados, "
                f"mas o grid atual ({TAMANHO_CELULA:.1f}m) possui {env.observation_space.n}. "
                "Rode primeiro o treino_agente_qlearning.py com a nova configuração."
            )

        # Desenha as células do grid, a ORIGEM e o DESTINO no mapa
        env.definir_modo_visual(True)

        for ep in range(1, num_episodios + 1):

            print(f"\n--- Episódio de avaliação {ep}/{num_episodios} (Origem fixa -> Destino fixo) ---")
            estado, _ = env.reset()
            terminou = False
            passos = 0
            recompensa_total = 0.0
            sucesso_ep = False

            while not terminou:
                acao = int(np.argmax(q_table[estado]))
                estado, recompensa, terminated, truncated, info = env.step(acao)
                recompensa_total += recompensa
                passos += 1
                sucesso_ep = info.get("is_success", False)
                terminou = terminated or truncated

            if sucesso_ep:
                sucessos += 1
                motivo = "OBJETIVO ATINGIDO!"
            else:
                motivo = "Limite de passos atingido (não chegou ao objetivo)"

            print(
                f"Fim do episódio {ep} | {motivo}\n"
                f"Passos: {passos} (ótimo: {env.passos_otimos}) | "
                f"Recompensa total: {recompensa_total:.1f}"
            )
            time.sleep(2.0) # Pausa rápida no destino antes do próximo episódio

        taxa_sucesso = (sucessos / num_episodios) * 100.0
        print(f"\nResumo da avaliação: {sucessos}/{num_episodios} sucessos ({taxa_sucesso:.1f}%)")

    except KeyboardInterrupt:

        print("\nVisualização interrompida manualmente pelo usuário.")

    finally:

        print("\nLimpando atores e encerrando conexão com o CARLA...")
        env.close()

if __name__ == '__main__':
    main()
    