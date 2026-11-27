import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from carla_env import CarlaEnv  # Importa a classe criada na mesma pasta

# Resolve automaticamente a raiz do repositório (carla_gym), independente de onde o script for executado
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DIR_LOGS = RAIZ_PROJETO / "logs" / "ppo"
DIR_CHECKPOINTS = RAIZ_PROJETO / "checkpoints" / "ppo"

# Parâmetros compartilhados do experimento (manter idênticos na avaliação e no Q-Learning)
INDICE_SPAWN = 0
DISTANCIA_OBJETIVO = 120.0
RECOMPENSA_OBJETIVO = 500.0

# Parâmetros dos checkpoints intermediários (manter idênticos na avaliação do PPO)
INTERVALO_CHECKPOINT = 15.0
RECOMPENSA_CHECKPOINT = 15.0

def obter_proximo_id():

    # Encontra o primeiro número livre entre logs e checkpoints para nunca sobrescrever treinos antigos
    contador = 1
    while True:
        existe_csv = (DIR_LOGS / f"ppo_{contador}.monitor.csv").exists()
        existe_png = (DIR_LOGS / f"grafico_ppo_{contador}.png").exists()
        existe_sucesso = (DIR_LOGS / f"grafico_sucesso_ppo_{contador}.png").exists()
        existe_distancia = (DIR_LOGS / f"grafico_distancia_ppo_{contador}.png").exists()
        existe_ckpt = any(DIR_CHECKPOINTS.glob(f"modelo_ppo_{contador}_*.zip"))

        if not (existe_csv or existe_png or existe_sucesso or existe_distancia or existe_ckpt):
            return contador
        contador += 1

def plotar_resultados(caminho_csv, caminho_imagem, caminho_sucesso, caminho_distancia, run_id):

    if not os.path.exists(caminho_csv):
        print("Arquivo de log não encontrado para gerar o gráfico.")
        return

    # A primeira linha do Monitor é metadado JSON, por isso o skiprows=1
    df = pd.read_csv(caminho_csv, skiprows=1)

    if df.empty:
        print("Nenhum episódio completo foi registrado ainda para plotar.")
        return

    # Média móvel para suavizar o ruído natural do RL
    janela = min(20, len(df))
    df["recompensa_suave"] = df["r"].rolling(window=janela, min_periods=1).mean()
    df["passos_suave"] = df["l"].rolling(window=janela, min_periods=1).mean()

    # Extrai distância percorrida (em metros) registrada pelo Monitor
    if "distancia_percorrida" in df.columns:
        distancias = pd.to_numeric(df["distancia_percorrida"], errors="coerce").fillna(0.0)
    else:
        distancias = pd.Series([0.0] * len(df))

    df["distancia_suave"] = distancias.rolling(window=janela, min_periods=1).mean()

    # Extrai taxa de sucesso (em %) registrada pelo Monitor
    if "is_success" in df.columns:
        sucessos = (
            df["is_success"].astype(str).str.lower().isin(["true", "1", "1.0"]).astype(float) * 100.0
        )
    else:
        sucessos = pd.Series([0.0] * len(df))

    df["sucesso_suave"] = sucessos.rolling(window=janela, min_periods=1).mean()
    df["sucesso_acumulado"] = sucessos.expanding().mean()

    # Painel completo (Recompensa, Passos, Distância Percorrida e Taxa de Sucesso)
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 14), sharex=True)

    # Gráfico 1: Recompensa acumulada por episódio
    ax1.plot(df["r"], alpha=0.3, label="Recompensa por episódio")
    ax1.plot(df["recompensa_suave"], linewidth=2, label=f"Média móvel ({janela} ep.)")
    ax1.set_ylabel("Recompensa acumulada")
    ax1.set_title(f"Evolução do Agente PPO no CARLA (Town01) - Execução {run_id}")
    ax1.legend()
    ax1.grid(True)

    # Gráfico 2: Passos sobrevividos por episódio
    ax2.plot(df["l"], alpha=0.3, color="orange", label="Passos por episódio")
    ax2.plot(df["passos_suave"], linewidth=2, color="red", label=f"Média móvel ({janela} ep.)")
    ax2.set_ylabel("Passos (duração)")
    ax2.legend()
    ax2.grid(True)

    # Gráfico 3: Distância percorrida por episódio
    ax3.plot(distancias, alpha=0.3, color="purple", label="Distância por episódio")
    ax3.plot(df["distancia_suave"], linewidth=2, color="indigo", label=f"Média móvel ({janela} ep.)")
    ax3.axhline(
        DISTANCIA_OBJETIVO, linestyle="--", color="gray", alpha=0.8,
        label=f"Distância do objetivo ({DISTANCIA_OBJETIVO:.0f}m)"
    )
    ax3.set_ylabel("Distância percorrida (m)")
    ax3.legend()
    ax3.grid(True)

    # Gráfico 4: Taxa de sucesso por episódio
    ax4.plot(
        df["sucesso_suave"], linewidth=2, color="green",
        label=f"Taxa de sucesso - média móvel ({janela} ep.)"
    )
    ax4.plot(
        df["sucesso_acumulado"], linewidth=1.5, linestyle="--", color="darkgreen", alpha=0.6,
        label="Taxa de sucesso acumulada"
    )
    ax4.set_xlabel("Episódio")
    ax4.set_ylabel("Taxa de sucesso (%)")
    ax4.set_ylim(-5, 105)
    ax4.legend()
    ax4.grid(True)

    fig.tight_layout()
    fig.savefig(caminho_imagem, dpi=150)
    print(f"Gráfico completo salvo em '{caminho_imagem}'")

    # Gráfico dedicado: Distância Percorrida x Episódios
    fig_d, ax_d = plt.subplots(figsize=(10, 5))
    ax_d.plot(distancias, alpha=0.3, color="purple", label="Distância por episódio")
    ax_d.plot(df["distancia_suave"], linewidth=2, color="indigo", label=f"Média móvel ({janela} ep.)")
    ax_d.axhline(
        DISTANCIA_OBJETIVO, linestyle="--", color="gray", alpha=0.8,
        label=f"Distância do objetivo ({DISTANCIA_OBJETIVO:.0f}m)"
    )
    ax_d.set_title(f"Distância Percorrida × Episódios - PPO no CARLA (Town01) - Execução {run_id}")
    ax_d.set_xlabel("Episódio")
    ax_d.set_ylabel("Distância percorrida (m)")
    ax_d.legend()
    ax_d.grid(True)

    fig_d.tight_layout()
    fig_d.savefig(caminho_distancia, dpi=150)
    plt.close(fig_d)
    print(f"Gráfico de distância percorrida salvo em '{caminho_distancia}'")

    # Gráfico dedicado: Taxa de Sucesso x Episódios
    fig_s, ax_s = plt.subplots(figsize=(10, 5))
    ax_s.plot(
        df["sucesso_suave"], linewidth=2, color="green",
        label=f"Taxa de sucesso - média móvel ({janela} ep.)"
    )
    ax_s.plot(
        df["sucesso_acumulado"], linewidth=1.5, linestyle="--", color="darkgreen", alpha=0.6,
        label="Taxa de sucesso acumulada"
    )
    ax_s.set_title(f"Taxa de Sucesso × Episódios - PPO no CARLA (Town01) - Execução {run_id}")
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

    # Define o número único desta execução para sincronizar CSV, gráficos e checkpoints
    run_id = obter_proximo_id()
    caminho_csv = str(DIR_LOGS / f"ppo_{run_id}.monitor.csv")
    caminho_grafico = str(DIR_LOGS / f"grafico_ppo_{run_id}.png")
    caminho_sucesso = str(DIR_LOGS / f"grafico_sucesso_ppo_{run_id}.png")
    caminho_distancia = str(DIR_LOGS / f"grafico_distancia_ppo_{run_id}.png")

    print(f"Iniciando ambiente CARLA (PPO - Execução {run_id})...")

    # modo_visual=False mantém a câmera do espectador e as caixas amarelas desligadas durante o treino
    env = CarlaEnv(
        indice_spawn=INDICE_SPAWN,
        distancia_objetivo=DISTANCIA_OBJETIVO,
        recompensa_objetivo=RECOMPENSA_OBJETIVO,
        intervalo_checkpoint=INTERVALO_CHECKPOINT,
        recompensa_checkpoint=RECOMPENSA_CHECKPOINT,
        modo_visual=False
    )
    modelo = None

    try:

        # Checagem de sanidade (evita que bugs dimensionais quebrem o código no meio de um treino longo)
        print("Validando compatibilidade do ambiente com o Gymnasium...")
        check_env(env)
        print("Validação concluída! Ambiente estruturado corretamente.")

        # Envolve no Monitor DEPOIS do check_env para não registrar os passos de teste no CSV
        env = Monitor(
            env,
            filename=caminho_csv,
            info_keywords=("is_success", "checkpoints_alcancados", "distancia_percorrida")
        )

        # Criação do modelo PPO com política convolucional para imagens
        print("\nInstanciando modelo PPO...")

        modelo = PPO(
            policy = "CnnPolicy",
            env = env,
            verbose = 1,
            learning_rate = 0.0002,  # Atualizações suaves na CNN
            n_steps = 2048,          # Passos por episódio (1024 deixou o aprendizado muito instável)
            batch_size = 64,
            ent_coef = 0.005         # Exploração moderada para não bagunçar a direção
        )

        # Salva uma cópia de segurança automaticamente a cada 5.000 passos
        checkpoint_callback = CheckpointCallback(
            save_freq = 10000,
            save_path = str(DIR_CHECKPOINTS),
            name_prefix = f"modelo_ppo_{run_id}"
        )

        # Inicia o loop de aprendizado (reduzir para 50000 se quiser apenas um teste rápido)
        total_steps = 100000
        print(f"\nIniciando treinamento por {total_steps} passos. Pressione Ctrl+C para abortar")
        modelo.learn(total_timesteps=total_steps, callback=checkpoint_callback)

        # Salva o resultado na pasta checkpoints/ppo da raiz
        caminho_modelo = str(DIR_CHECKPOINTS / f"modelo_ppo_{run_id}_final")
        modelo.save(caminho_modelo)
        print(f"\nModelo treinado e salvo com sucesso em '{caminho_modelo}.zip'")

    except KeyboardInterrupt:

        print("\nTreinamento interrompido manualmente pelo usuário.")

        if modelo is not None:

            caminho_interrompido = str(DIR_CHECKPOINTS / f"modelo_ppo_{run_id}_interrompido")
            print("Salvando o progresso atual...")

            modelo.save(caminho_interrompido)
            print(f"Progresso salvo em '{caminho_interrompido}.zip'")

    finally:

        # Fecha o ambiente com proteção para que uma queda do CARLA não impeça a geração dos gráficos
        print("\nLimpando atores e encerrando conexão com o CARLA...")
        try:

            env.close()

        except Exception as erro:

            print(f"Aviso ao encerrar o CARLA (seguindo para salvar gráficos): {erro}")

        # Gera, salva e exibe os gráficos automaticamente
        plotar_resultados(caminho_csv, caminho_grafico, caminho_sucesso, caminho_distancia, run_id)

if __name__ == '__main__':

    main()
