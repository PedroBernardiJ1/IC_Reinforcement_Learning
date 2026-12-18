import time
from stable_baselines3 import PPO
from config_ppo import DIR_CHECKPOINTS, run_id_do_checkpoint, pasta_logs_do_checkpoint
from avaliacao_ppo import CENARIOS_AVALIACAO, DESCRICOES_MOTIVO, criar_ambiente, modelo_compativel, rodar_episodio

# Demonstração VISUAL de um modelo. Para comparar todos os checkpoints de um treino e escolher o melhor,
# use o avaliar_checkpoints_PPO.py (roda sem câmera do espectador e salva tudo em CSV)

# --- ESCOLHA QUAIS CONDIÇÕES DE LARGADA ASSISTIR ---

# 1 - Todas as condições (nominal, largada deslocada/girada e clima diferente)
CENARIOS = CENARIOS_AVALIACAO

# 2 - Só o episódio do treino (o CARLA síncrono é determinístico: repetir esse episódio dá sempre o mesmo resultado)
# CENARIOS = CENARIOS_AVALIACAO[:1]

# ----------------------------------------------------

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
    # caminho_modelo = DIR_CHECKPOINTS / "treinos_antigos" / "modelo_ppo_8_final.zip"   # Treinos de antes da reorganização

    # --------------------------------------------

    print(f"Carregando modelo PPO de: '{caminho_modelo}'")
    modelo = PPO.load(str(caminho_modelo), device="cpu")

    print("Iniciando ambiente CARLA para visualização...")

    # modo_visual=True liga a câmera do espectador (não muda o que a rede enxerga)
    env = criar_ambiente(
        run_id_do_checkpoint(caminho_modelo), modo_visual=True, pasta_logs=pasta_logs_do_checkpoint(caminho_modelo)
    )

    resultados = []

    try:

        compativel, detalhe = modelo_compativel(modelo, env)

        if not compativel:
            print(
                f"\nO modelo '{caminho_modelo.name}' não combina com o ambiente atual ({detalhe}).\n"
                f"Provavelmente é um modelo treinado antes das mudanças no carla_env, ou o N_FRAMES está diferente do treino. "
                f"Escolha um checkpoint novo (opção 2 acima)."
            )
            return

        for ep, cenario in enumerate(CENARIOS, start=1):

            print(f"\n--- Episódio de avaliação {ep}/{len(CENARIOS)} | condição: {cenario['nome']} ---")
            r = rodar_episodio(modelo, env, cenario)
            resultados.append(r)

            motivo = DESCRICOES_MOTIVO.get(r["motivo"], f"Encerrado ({r['motivo']})")
            print(
                f"Fim do episódio {ep} | {motivo}\n"
                f"Passos: {r['passos']} (~{r['tempo_s']:.1f}s simulados) | "
                f"Distância percorrida: {r['distancia_percorrida_m']:.1f}m | "
                f"Velocidade média: {r['velocidade_media_kmh']:.1f} km/h | "
                f"Checkpoints: {r['checkpoints_alcancados']}/{len(env.checkpoints)} | "
                f"Distância final ao alvo: {r['dist_final_objetivo_m']:.1f}m\n"
                f"Erro lateral médio/máximo: {r['erro_lateral_medio_m']:.2f}m / {r['erro_lateral_max_m']:.2f}m | "
                f"Variação média do volante: {r['variacao_volante_media']:.4f} | "
                f"Recompensa total: {r['recompensa_total']:.2f}"
            )
            time.sleep(2.0)  # Pausa curta antes de reposicionar o carro para o próximo episódio

        sucessos = sum(r["sucesso"] for r in resultados)
        print(
            f"\nResumo da avaliação: {sucessos}/{len(resultados)} condições com sucesso "
            f"({100.0 * sucessos / len(resultados):.1f}%) | "
            f"Distância média percorrida: {sum(r['distancia_percorrida_m'] for r in resultados) / len(resultados):.1f}m | "
            f"Erro lateral médio: {sum(r['erro_lateral_medio_m'] for r in resultados) / len(resultados):.2f}m"
        )

        for r in resultados:
            print(f"  {r['cenario']:<18} {'SUCESSO' if r['sucesso'] else r['motivo']}")

    except KeyboardInterrupt:

        print("\nVisualização interrompida manualmente pelo usuário.")

    finally:

        print("\nLimpando atores e encerrando conexão com o CARLA...")
        env.close()

if __name__ == '__main__':
    main()
