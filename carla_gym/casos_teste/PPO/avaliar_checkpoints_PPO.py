import csv
import re
import matplotlib.pyplot as plt
import pandas as pd
from stable_baselines3 import PPO
from config_ppo import DIR_CHECKPOINTS, DIR_LOGS, parametros_da_execucao, run_id_do_checkpoint
from avaliacao_ppo import CAMPOS_EPISODIO, CENARIOS_AVALIACAO, criar_ambiente, modelo_compativel, rodar_episodio

# Avalia TODOS os checkpoints de uma execução, com a política determinística e as mesmas condições de largada.
# Resultado: um CSV (uma linha por checkpoint x condição), um resumo no terminal e um gráfico da evolução.
# Roda sem a câmera do espectador, depois do treino (com o CARLA aberto).
#
# Por que não o EvalCallback do SB3 durante o treino: com um servidor CARLA só, um segundo ambiente disputaria o mesmo
# spawn com o carro do treino, e avaliar no próprio ambiente de treino estragaria o episódio que está no meio do rollout.
#
# Se o CARLA cair no meio, é só rodar de novo: os pares (checkpoint, condição) que já estão no CSV são pulados.

# --- ESCOLHA A EXECUÇÃO ---

# 1 - A execução do checkpoint salvo mais recentemente
RUN_ID = None

# 2 - Uma execução específica
# RUN_ID = 8

# --- ESCOLHA AS CONDIÇÕES ---

# 1 - Todas as condições (nominal, largada deslocada/girada e clima diferente)
CENARIOS = CENARIOS_AVALIACAO

# 2 - Só a nominal (mais rápido: um episódio por checkpoint)
# CENARIOS = CENARIOS_AVALIACAO[:1]

# --------------------------

CAMPOS_CSV = ["checkpoint", "passos_treino"] + CAMPOS_EPISODIO

def execucao_mais_recente():

    arquivos = sorted(DIR_CHECKPOINTS.glob("modelo_ppo_*.zip"), key=lambda p: p.stat().st_mtime)

    if not arquivos:
        raise FileNotFoundError(f"Nenhum modelo PPO (.zip) encontrado em '{DIR_CHECKPOINTS}'.")

    return run_id_do_checkpoint(arquivos[-1])

def listar_checkpoints(run_id):

    # Ordena pelo número de passos do nome; "_final" e "_interrompido" (sem número) vão para o fim
    def chave(caminho):
        encontrado = re.search(r"_(\d+)_steps\.zip$", caminho.name)
        return (int(encontrado.group(1)) if encontrado else float("inf"), caminho.name)

    return sorted(DIR_CHECKPOINTS.glob(f"modelo_ppo_{run_id}_*.zip"), key=chave)

def pares_ja_avaliados(caminho_csv):

    if not caminho_csv.exists():
        return set()

    with open(caminho_csv, newline="") as arquivo:
        return {(linha["checkpoint"], linha["cenario"]) for linha in csv.DictReader(arquivo)}

def resumir_e_plotar(caminho_csv, caminho_grafico, run_id):

    df = pd.read_csv(caminho_csv)

    if df.empty:
        print("Nenhum episódio avaliado ainda.")
        return

    df["sucesso"] = df["sucesso"].astype(str).str.lower().isin(["true", "1", "1.0"])

    # Um resumo por checkpoint, juntando todas as condições
    resumo = df.groupby(["passos_treino", "checkpoint"]).agg(
        sucesso_pct=("sucesso", lambda s: 100.0 * s.mean()),
        condicoes=("sucesso", "size"),
        distancia_media_m=("distancia_percorrida_m", "mean"),
        distancia_min_m=("distancia_percorrida_m", "min"),
        erro_lateral_medio_m=("erro_lateral_medio_m", "mean"),
        erro_lateral_max_m=("erro_lateral_max_m", "max"),
        variacao_volante_media=("variacao_volante_media", "mean"),
        tempo_medio_s=("tempo_s", "mean")
    ).reset_index().sort_values(["passos_treino", "checkpoint"])

    nominal = df[df["cenario"] == "nominal"].set_index("checkpoint")["sucesso"]
    resumo["nominal"] = resumo["checkpoint"].map(nominal).map({True: "sucesso", False: "falha"}).fillna("-")

    print(f"\nResumo por checkpoint (execução {run_id}, {len(CENARIOS)} condições por checkpoint):")
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(resumo.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Melhor checkpoint: maior taxa de sucesso; no empate, o que vai mais longe, depois o mais centralizado e por fim o
    # volante mais suave. A distância vem antes do erro lateral porque, enquanto ninguém chega ao destino (0% em todos),
    # é ela que mostra qual checkpoint está mais perto de conseguir
    melhor = resumo.sort_values(
        ["sucesso_pct", "distancia_media_m", "erro_lateral_medio_m", "variacao_volante_media"],
        ascending=[False, False, True, True]
    ).iloc[0]
    print(
        f"\nMelhor checkpoint: {melhor['checkpoint']} ({int(melhor['passos_treino'])} passos) | "
        f"sucesso {melhor['sucesso_pct']:.1f}% | distância média {melhor['distancia_media_m']:.1f}m | "
        f"erro lateral médio {melhor['erro_lateral_medio_m']:.3f}m"
    )

    # Quais condições cada checkpoint falha (ajuda a ver o que a rede ainda não generaliza)
    falhas = df[~df["sucesso"]].groupby("cenario").size().sort_values(ascending=False)
    if not falhas.empty:
        print("\nFalhas por condição (somando todos os checkpoints):")
        for cenario, quantidade in falhas.items():
            print(f"  {cenario:<18} {quantidade}")

    fig, (ax1, ax_dist, ax2, ax3) = plt.subplots(4, 1, figsize=(10, 14), sharex=True)

    ax1.plot(resumo["passos_treino"], resumo["sucesso_pct"], marker="o", color="green", label="Todas as condições")
    sucesso_nominal = df[df["cenario"] == "nominal"].groupby("passos_treino")["sucesso"].mean() * 100.0
    if not sucesso_nominal.empty:
        ax1.plot(
            sucesso_nominal.index, sucesso_nominal.values, marker="x", linestyle="--", color="gray",
            label="Só a condição nominal"
        )
    ax1.set_ylabel("Taxa de sucesso (%)")
    ax1.set_ylim(-5, 105)
    ax1.set_title(f"Avaliação determinística dos checkpoints - PPO no CARLA (Town01) - Execução {run_id}")
    ax1.legend()
    ax1.grid(True)

    # Distância percorrida: separa os checkpoints mesmo quando todos têm 0% de sucesso (até onde cada um chega na rota)
    ax_dist.plot(resumo["passos_treino"], resumo["distancia_media_m"], marker="o", color="teal", label="Média das condições")
    ax_dist.plot(
        resumo["passos_treino"], resumo["distancia_min_m"], marker="o", color="teal", alpha=0.4,
        label="Pior condição"
    )
    distancia_nominal = df[df["cenario"] == "nominal"].groupby("passos_treino")["distancia_percorrida_m"].mean()
    if not distancia_nominal.empty:
        ax_dist.plot(
            distancia_nominal.index, distancia_nominal.values, marker="x", linestyle="--", color="gray",
            label="Só a condição nominal"
        )
    distancia_objetivo = parametros_da_execucao(run_id)[0]["distancia_objetivo"]
    ax_dist.axhline(distancia_objetivo, color="black", linestyle=":", alpha=0.6, label=f"Objetivo ({distancia_objetivo:g} m)")
    ax_dist.set_ylabel("Distância percorrida (m)")
    ax_dist.set_ylim(0, distancia_objetivo * 1.1)
    ax_dist.legend(loc="lower right", bbox_to_anchor=(1.0, 0.5))  # Acima da metade do eixo e abaixo da linha do objetivo
    ax_dist.grid(True)

    ax2.plot(resumo["passos_treino"], resumo["erro_lateral_medio_m"], marker="o", color="indigo", label="Médio")
    ax2.plot(resumo["passos_treino"], resumo["erro_lateral_max_m"], marker="o", color="purple", alpha=0.5, label="Máximo")
    ax2.set_ylabel("Erro lateral (m)")
    ax2.legend()
    ax2.grid(True)

    ax3.plot(resumo["passos_treino"], resumo["variacao_volante_media"], marker="o", color="darkorange")
    ax3.set_ylabel("Variação média do volante\n(zigue-zague)")
    ax3.set_xlabel("Passos de treino do checkpoint")
    ax3.grid(True)

    fig.tight_layout()
    fig.savefig(caminho_grafico, dpi=150)
    plt.close(fig)
    print(f"\nGráfico da avaliação salvo em '{caminho_grafico}'")

def main():

    run_id = RUN_ID if RUN_ID is not None else execucao_mais_recente()
    checkpoints = listar_checkpoints(run_id)

    if not checkpoints:
        print(f"Nenhum checkpoint da execução {run_id} em '{DIR_CHECKPOINTS}'.")
        return

    DIR_LOGS.mkdir(parents=True, exist_ok=True)
    caminho_csv = DIR_LOGS / f"avaliacao_ppo_{run_id}.csv"
    caminho_grafico = DIR_LOGS / f"grafico_avaliacao_ppo_{run_id}.png"

    feitos = pares_ja_avaliados(caminho_csv)
    pendentes = [
        (ckpt, [c for c in CENARIOS if (ckpt.name, c["nome"]) not in feitos]) for ckpt in checkpoints
    ]
    pendentes = [(ckpt, cenarios) for ckpt, cenarios in pendentes if cenarios]
    total_episodios = sum(len(cenarios) for _, cenarios in pendentes)

    print(
        f"Execução {run_id}: {len(checkpoints)} checkpoints x {len(CENARIOS)} condições | "
        f"{len(feitos)} episódios já estavam no CSV | {total_episodios} a rodar"
    )

    if total_episodios > 0:

        env = criar_ambiente(run_id, modo_visual=False)
        arquivo_novo = not caminho_csv.exists()

        try:

            with open(caminho_csv, "a", newline="") as arquivo:

                escritor = csv.DictWriter(arquivo, fieldnames=CAMPOS_CSV)
                if arquivo_novo:
                    escritor.writeheader()

                feitos_agora = 0

                for ckpt, cenarios in pendentes:

                    modelo = PPO.load(str(ckpt), device="cpu")
                    compativel, detalhe = modelo_compativel(modelo, env)

                    if not compativel:
                        print(f"Pulando '{ckpt.name}': não combina com o ambiente atual ({detalhe})")
                        continue

                    for cenario in cenarios:

                        resultado = rodar_episodio(modelo, env, cenario)
                        escritor.writerow({"checkpoint": ckpt.name, "passos_treino": modelo.num_timesteps, **resultado})
                        arquivo.flush()  # Grava na hora: se o CARLA cair, o que já rodou não se perde
                        feitos_agora += 1

                        print(
                            f"[{feitos_agora}/{total_episodios}] {ckpt.name} | {cenario['nome']:<18} | "
                            f"{'SUCESSO' if resultado['sucesso'] else resultado['motivo']:<15} | "
                            f"erro lateral médio {resultado['erro_lateral_medio_m']:.2f}m"
                        )

        except KeyboardInterrupt:

            print("\nAvaliação interrompida. Rode de novo para continuar de onde parou.")

        finally:

            print("\nLimpando atores e encerrando conexão com o CARLA...")
            try:
                env.close()
            except Exception as erro:
                print(f"Aviso ao encerrar o CARLA (seguindo para o resumo): {erro}")

    if caminho_csv.exists():
        resumir_e_plotar(caminho_csv, caminho_grafico, run_id)

if __name__ == '__main__':
    main()
