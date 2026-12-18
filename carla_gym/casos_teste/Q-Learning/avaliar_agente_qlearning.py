import csv
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from carla_grid_env import CarlaGridEnv, resumir_avaliacao, imprimir_resumo_avaliacao  # Mesma pasta

# Resolve automaticamente a raiz do repositório (carla_gym)
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DIR_LOGS = RAIZ_PROJETO / "logs" / "qlearning"
DIR_CHECKPOINTS = RAIZ_PROJETO / "checkpoints" / "qlearning"

# Parâmetros compartilhados do experimento (manter idênticos ao treino e ao config_ppo.py do PPO)
INDICE_SPAWN = 0
DISTANCIA_OBJETIVO = 120.0
RECOMPENSA_OBJETIVO = 500.0

# Tamanho da célula só para as tabelas antigas (.npy). As novas (.npz) guardam o tamanho com que foram treinadas
TAMANHO_CELULA_TABELAS_ANTIGAS = 15.0

# Episódios assistidos no CARLA, da origem fixa ao destino fixo. O grid é determinístico e a política é gulosa
# (sem sorteio), então os episódios saem idênticos: servem para assistir. A medida de desempenho de verdade é
# a avaliação saindo de todas as células, que roda antes (sem animação) e vai para um CSV
NUM_EPISODIOS_VISUAIS = 5

def encontrar_qtable_mais_recente():

    arquivos = sorted(
        list(DIR_CHECKPOINTS.glob("q_table_carla*.npz")) + list(DIR_CHECKPOINTS.glob("q_table_carla*.npy")),
        key=lambda p: p.stat().st_mtime
    )

    if not arquivos:
        raise FileNotFoundError(
            f"Nenhuma Tabela Q encontrada em '{DIR_CHECKPOINTS}'. Rode o treino primeiro, ou escolha uma tabela "
            "de 'treinos_antigos' pela opção 2 do main()."
        )

    return arquivos[-1]

def carregar_qtable(caminho):

    # Formato novo (.npz): tabela + geometria do grid. Formato antigo (.npy): só a tabela
    if caminho.suffix == ".npz":

        with np.load(caminho) as dados:
            geometria = {chave: dados[chave] for chave in dados.files}

        return geometria.pop("q_table"), geometria

    return np.load(caminho), None

def pasta_logs_da_tabela(caminho):

    # CSV e mapa vão para a pasta de logs "espelho" da tabela:
    # checkpoints/qlearning/x.npz -> logs/qlearning | checkpoints/qlearning/treinos_antigos/x.npz -> logs/qlearning/treinos_antigos
    try:
        return DIR_LOGS / Path(caminho).resolve().parent.relative_to(DIR_CHECKPOINTS.resolve())
    except ValueError:
        return DIR_LOGS  # Tabela fora de checkpoints/qlearning

def salvar_avaliacao_csv(caminho_csv, resultados):

    # Uma linha por célula de partida: dá para ver em quais regiões do mapa a política funciona e em quais não
    with open(caminho_csv, "w", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(resultados[0].keys()))
        escritor.writeheader()
        escritor.writerows(resultados)

    print(f"Avaliação célula por célula salva em '{caminho_csv}'")

# Como cada resultado aparece no mapa: cor e formato (o formato repete a informação da cor, para quem não distingue cores)
ESTILO_MOTIVO = {
    "sucesso": ("#0aac23", "s", "Chega ao destino"),
    "ciclo": ("#fbb315", "o", "Anda em círculo"),
    "parede": ("#dc3c3d", "X", "Bate numa parede"),
    "limite_de_passos": ("#8a8a8a", "^", "Limite de passos")
}

def rota_gulosa(env, q_table, origem):

    # Células que o agente percorre seguindo o argmax da Tabela Q (mesmas regras de avaliar_politica_gulosa)
    rota = [origem]
    visitadas = {origem}

    for _ in range(env.max_steps):
        dx, dy, _ = env.acoes[int(np.argmax(q_table[env.coord_para_id[rota[-1]]]))]
        proxima = (rota[-1][0] + dx, rota[-1][1] + dy)

        if proxima not in env.coord_para_id:
            break

        rota.append(proxima)

        if proxima == env.destino_coord or proxima in visitadas:
            break

        visitadas.add(proxima)

    return rota

def salvar_mapa_avaliacao(env, q_table, resultados, caminho_png, titulo):

    # Mapa do grid visto de cima: cada célula pintada conforme o que acontece se o agente partir dela.
    # Coordenadas em metros do CARLA. No CARLA +Y aponta para o Sul, então o eixo Y é invertido (Norte para cima)
    def em_metros(celulas):
        return (
            [env.base_x + cx * env.tamanho_celula for cx, _ in celulas],
            [env.base_y + cy * env.tamanho_celula for _, cy in celulas]
        )

    fig, ax = plt.subplots(figsize=(11, 9))

    # Caminho ótimo (BFS) por baixo, tracejado, e a rota que o agente faz por cima
    xs, ys = em_metros(env.calcular_caminho_bfs(env.inicio_coord, env.destino_coord)["caminho"])
    ax.plot(xs, ys, color="#8a8a8a", linewidth=6, linestyle=(0, (2, 1.5)), alpha=0.6, zorder=1)
    xs, ys = em_metros(rota_gulosa(env, q_table, env.inicio_coord))
    ax.plot(xs, ys, color="#0b0b0b", linewidth=2, zorder=4)

    legenda = []

    for motivo, (cor, marcador, descricao) in ESTILO_MOTIVO.items():

        do_motivo = [r for r in resultados if r["motivo"] == motivo]
        if not do_motivo:
            continue

        # Células visitadas no treino: preenchidas. Nunca visitadas: só o contorno
        for exploradas, preenchimento in ((True, cor), (False, "white")):
            grupo = [(r["celula_x"], r["celula_y"]) for r in do_motivo if r["explorada_no_treino"] == exploradas]
            if grupo:
                xs, ys = em_metros(grupo)
                ax.scatter(xs, ys, s=70, marker=marcador, facecolors=preenchimento, edgecolors=cor,
                           linewidths=1.5, zorder=3)

        legenda.append(Line2D([], [], color=cor, marker=marcador, linestyle="none", markersize=9,
                              label=f"{descricao}: {len(do_motivo)}"))

    # Origem e destino, com nome escrito (não dependem só do símbolo)
    for coord, nome, marcador in ((env.inicio_coord, "ORIGEM", "*"), (env.destino_coord, "DESTINO", "P")):
        (x,), (y,) = em_metros([coord])
        ax.scatter([x], [y], s=320, marker=marcador, color="#0b0b0b", edgecolors="white", linewidths=1.5, zorder=5)
        ax.annotate(nome, (x, y), xytext=(10, 10), textcoords="offset points", fontsize=10,
                    fontweight="bold", color="#0b0b0b", zorder=6)

    legenda += [
        Line2D([], [], color="#8a8a8a", marker="s", markerfacecolor="white", linestyle="none", markersize=9,
               label="Contorno vazio: o treino nunca passou ali"),
        Line2D([], [], color="#0b0b0b", linewidth=2, label="Rota do agente a partir da origem"),
        Line2D([], [], color="#8a8a8a", linewidth=4, linestyle=(0, (2, 1.5)), alpha=0.6, label="Caminho ótimo (BFS)")
    ]

    resumo = resumir_avaliacao(resultados)
    ax.set_title(
        f"{titulo}\nSaindo de cada célula: {resumo['sucesso_pct']:.1f}% chegam ao destino | "
        f"{resumo['otimas_pct']:.1f}% pelo caminho ótimo | células de {env.tamanho_celula:g} m"
    )
    ax.set_xlabel("X no CARLA (m)")
    ax.set_ylabel("Y no CARLA (m)  [Norte para cima]")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.grid(True, color="#e7e7e7", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.legend(handles=legenda, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)

    fig.tight_layout()
    fig.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)  # Só salva: a avaliação segue direto para os episódios animados
    print(f"Mapa da avaliação salvo em '{caminho_png}'")

def main():

    # --- ESCOLHA UMA DAS DUAS OPÇÕES A SEGUIR ---

    # 1 - Carrega automaticamente a Tabela Q mais recente salva em checkpoints/qlearning/
    caminho_qtable = encontrar_qtable_mais_recente()

    # 2 - Carrega uma execução específica manualmente (troque o número conforme desejado)
    # caminho_qtable = DIR_CHECKPOINTS / "q_table_carla_1_fixa.npz"
    # caminho_qtable = DIR_CHECKPOINTS / "treinos_antigos" / "q_table_carla_3.npz"   # Treinos de antes da reorganização

    # --------------------------------------------

    q_table, geometria = carregar_qtable(caminho_qtable)
    print(f"Tabela Q carregada de: '{caminho_qtable}'")

    # Tabelas a partir da origem aleatória registram como foram treinadas (as anteriores eram todas de origem fixa)
    if geometria is not None and "origem_aleatoria" in geometria:
        modo_treino = "origem aleatória" if bool(geometria["origem_aleatoria"]) else "origem fixa"
    else:
        modo_treino = "origem fixa"
    print(f"Treinada com: {modo_treino}")

    tamanho_celula = float(geometria["tamanho_celula"]) if geometria is not None else TAMANHO_CELULA_TABELAS_ANTIGAS

    print("Iniciando ambiente Grid no CARLA em modo visual...")
    env = CarlaGridEnv(
        tamanho_celula=tamanho_celula,
        modo_visual=True,
        indice_spawn=INDICE_SPAWN,
        distancia_objetivo=DISTANCIA_OBJETIVO,
        recompensa_objetivo=RECOMPENSA_OBJETIVO
    )

    try:

        if geometria is not None:

            # Tabela nova: confere célula por célula (e origem e destino) se ela é deste grid
            diferencas = env.comparar_geometria(geometria)

            if diferencas:
                raise ValueError(
                    f"Tabela Q incompatível com o grid atual (diferem: {', '.join(diferencas)}). "
                    "Rode primeiro o treino_agente_qlearning.py com a configuração atual."
                )

        else:

            # Tabela antiga (.npy): só dá para conferir o número de estados (dois grids diferentes com o mesmo
            # número de células passariam)
            print("AVISO: tabela no formato antigo (.npy), sem a geometria do grid: só o número de estados é conferido.")

            if q_table.shape[0] != env.observation_space.n:
                raise ValueError(
                    f"Tabela Q incompatível: o arquivo tem {q_table.shape[0]} estados, "
                    f"mas o grid atual ({tamanho_celula:.1f}m) possui {env.observation_space.n}. "
                    "Rode primeiro o treino_agente_qlearning.py com a nova configuração."
                )

        # Avaliação de verdade: a política gulosa saindo de cada célula do grid, comparada com o caminho ótimo do BFS
        print("\n--- Avaliação saindo de todas as células (sem animação) ---")
        resultados = env.avaliar_politica_gulosa(q_table)
        imprimir_resumo_avaliacao(resumir_avaliacao(resultados))

        pasta_logs = pasta_logs_da_tabela(caminho_qtable)
        pasta_logs.mkdir(parents=True, exist_ok=True)

        salvar_avaliacao_csv(pasta_logs / f"avaliacao_{caminho_qtable.stem}.csv", resultados)
        salvar_mapa_avaliacao(
            env, q_table, resultados, pasta_logs / f"mapa_avaliacao_{caminho_qtable.stem}.png",
            f"Política aprendida ({caminho_qtable.name}, treino com {modo_treino})"
        )

        # Desenha as células do grid, a ORIGEM e o DESTINO no mapa
        env.definir_modo_visual(True)

        for ep in range(1, NUM_EPISODIOS_VISUAIS + 1):

            print(f"\n--- Episódio visual {ep}/{NUM_EPISODIOS_VISUAIS} (Origem fixa -> Destino fixo) ---")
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
                motivo = "OBJETIVO ATINGIDO!"
            else:
                motivo = "Limite de passos atingido (não chegou ao objetivo)"

            print(
                f"Fim do episódio {ep} | {motivo}\n"
                f"Passos: {passos} (ótimo: {env.passos_otimos}) | "
                f"Recompensa total: {recompensa_total:.1f}"
            )
            time.sleep(2.0) # Pausa rápida antes do próximo episódio

    except KeyboardInterrupt:

        print("\nVisualização interrompida manualmente pelo usuário.")

    finally:

        print("\nLimpando atores e encerrando conexão com o CARLA...")
        env.close()

if __name__ == '__main__':
    main()
