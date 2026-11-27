import time
from pathlib import Path
from stable_baselines3 import PPO
from carla_env import CarlaEnv  # Importa a classe criada na mesma pasta

# Resolve automaticamente a raiz do repositório (carla_gym)
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DIR_CHECKPOINTS = RAIZ_PROJETO / "checkpoints" / "ppo"

# Parâmetros compartilhados do experimento (manter idênticos ao treino e ao Q-Learning)
INDICE_SPAWN = 0
DISTANCIA_OBJETIVO = 120.0
RECOMPENSA_OBJETIVO = 500.0

# Parâmetros dos checkpoints intermediários (manter idênticos ao treino do PPO)
INTERVALO_CHECKPOINT = 15.0
RECOMPENSA_CHECKPOINT = 15.0

# Mapeamento legível dos códigos de encerramento retornados pelo ambiente
DESCRICOES_MOTIVO = {
    "sucesso": "OBJETIVO ATINGIDO!",
    "tempo_esgotado": "Limite de tempo atingido!",
    "colisao": "Encerrado por COLISÃO",
    "fora_da_faixa": "Encerrado por SAIR DA FAIXA/ROTA",
    "contramao": "Encerrado por CONTRAMÃO / DESALINHAMENTO",
    "estagnacao": "Encerrado por ESTAGNAÇÃO (carro quase parado)"
}

def encontrar_modelo_mais_recente():

    arquivos = sorted(
        DIR_CHECKPOINTS.glob("modelo_ppo*.zip"),
        key=lambda p: p.stat().st_mtime
    )

    if not arquivos:
        raise FileNotFoundError(f"Nenhum modelo PPO (.zip) encontrado em '{DIR_CHECKPOINTS}'.")

    return arquivos[-1]

def main():

    # --- ESCOLHA UMA DAS DUAS OPÇÕES A SEGUIR ---

    # 1 - Carrega automaticamente o modelo PPO mais recente salvo em checkpoints/ppo/
    caminho_modelo = encontrar_modelo_mais_recente()

    # 2 - Carrega um checkpoint específico manualmente (troque o nome conforme desejado)
    # caminho_modelo = DIR_CHECKPOINTS / "modelo_ppo_1_final.zip"

    # --------------------------------------------

    print(f"Carregando modelo PPO de: '{caminho_modelo}'")
    modelo = PPO.load(str(caminho_modelo), device="cpu")

    print("Iniciando ambiente CARLA para visualização...")

    # modo_visual=True liga a câmera do espectador; desenhar_marcadores=False mantém a visão limpa igual ao treino
    env = CarlaEnv(
        indice_spawn=INDICE_SPAWN,
        distancia_objetivo=DISTANCIA_OBJETIVO,
        recompensa_objetivo=RECOMPENSA_OBJETIVO,
        intervalo_checkpoint=INTERVALO_CHECKPOINT,
        recompensa_checkpoint=RECOMPENSA_CHECKPOINT,
        modo_visual=True,
        desenhar_marcadores=False
    )

    # Quantidade de episódios completos para assistir na demonstração
    num_episodios = 5
    sucessos = 0
    distancias_percorridas = []
    total_checkpoints = len(env.checkpoints)

    try:

        for ep in range(1, num_episodios + 1):

            print(f"\n--- Episódio de avaliação {ep}/{num_episodios} ---")
            obs, _ = env.reset()
            terminou = False
            passos = 0
            recompensa_total = 0.0
            sucesso_ep = False
            dist_final = 0.0
            dist_percorrida_ep = 0.0
            checkpoints_ep = 0
            motivo_codigo = "em_andamento"

            while not terminou:

                # deterministic=True desliga o ruído aleatório de exploração (equivalente a epsilon = 0)
                acao, _ = modelo.predict(obs, deterministic=True)
                obs, recompensa, terminated, truncated, info = env.step(acao)

                recompensa_total += recompensa
                passos += 1
                sucesso_ep = info.get("is_success", False)
                dist_final = info.get("dist_objetivo", 0.0)
                dist_percorrida_ep = info.get("distancia_percorrida", 0.0)
                checkpoints_ep = info.get("checkpoints_alcancados", 0)
                motivo_codigo = info.get("motivo_termino", motivo_codigo)
                terminou = terminated or truncated

            if sucesso_ep:
                sucessos += 1

            motivo = DESCRICOES_MOTIVO.get(motivo_codigo, f"Encerrado ({motivo_codigo})")
            distancias_percorridas.append(dist_percorrida_ep)
            duracao_seg = passos * 0.05  # Cada tick equivale a 0.05s no modo síncrono

            print(
                f"Fim do episódio {ep} | {motivo}\n"
                f"Passos: {passos} (~{duracao_seg:.1f}s simulados) | "
                f"Distância percorrida: {dist_percorrida_ep:.1f}m | "
                f"Checkpoints: {checkpoints_ep}/{total_checkpoints} | "
                f"Distância final ao alvo: {dist_final:.1f}m | "
                f"Recompensa total: {recompensa_total:.2f}"
            )
            time.sleep(2.0)  # Pausa breve antes de reposicionar o carro para o próximo episódio

        taxa_sucesso = (sucessos / num_episodios) * 100.0
        media_distancia = sum(distancias_percorridas) / len(distancias_percorridas)
        print(
            f"\nResumo da avaliação: {sucessos}/{num_episodios} sucessos ({taxa_sucesso:.1f}%) | "
            f"Distância média percorrida: {media_distancia:.1f}m"
        )

    except KeyboardInterrupt:

        print("\nVisualização interrompida manualmente pelo usuário.")

    finally:

        print("\nLimpando atores e encerrando conexão com o CARLA...")
        env.close()

if __name__ == '__main__':
    main()
    