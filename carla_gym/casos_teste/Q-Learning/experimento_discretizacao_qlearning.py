import os
import csv
import time
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from carla_grid_env import CarlaGridEnv, resumir_avaliacao  # Importa a classe criada na mesma pasta

# Acha a raiz do repositório (carla_gym) sozinho, não importa de onde o script seja executado
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DIR_LOGS = RAIZ_PROJETO / "logs" / "qlearning" / "discretizacao"
# Cada rodada do experimento ganha a própria pasta numerada dentro desta, com o modo de origem no nome
# (discretizacao_1_fixa, discretizacao_2_aleatoria...)

# Parâmetros compartilhados do experimento (manter idênticos ao treino do Q-Learning e ao config_ppo.py do PPO)
INDICE_SPAWN = 0
DISTANCIA_OBJETIVO = 120.0
RECOMPENSA_OBJETIVO = 500.0

# Tamanhos de célula a comparar (os três dividem os 120 m exatamente)
TAMANHOS_CELULA = [5.0, 10.0, 15.0]

# Hiperparâmetros do Q-Learning (os mesmos do treino_agente_qlearning.py: a única variável do experimento é a célula).
# A exceção é o número de episódios: o treino usa 3000 (basta para 15 m), mas com origem aleatória as células de 10 m
# precisam de até 6000 para aprender o mapa inteiro (rodada 5 do relatório). Com 10000 sobra margem, e os resultados
# de 15 m e da origem fixa, que já estabilizam antes de 3000, não mudam
EPISODIOS = 10000
ALPHA = 0.1
GAMMA = 0.99
EPSILON_INICIAL = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.9985

# O Q-Learning tem sorteio no meio, então uma rodada só não prova nada: cada tamanho roda com várias sementes
SEMENTES = list(range(10))

# --- ORIGEM DOS EPISÓDIOS DE TREINO (igual ao treino_agente_qlearning.py) ---
# Valor padrão. Também dá para escolher no terminal, sem editar o arquivo (o terminal tem prioridade):
#   python experimento_discretizacao_qlearning.py --origem aleatoria
#   python experimento_discretizacao_qlearning.py --origem fixa

# 1 - ORIGEM ALEATÓRIA: cada episódio começa numa célula sorteada; a convergência é medida saindo de TODAS as células
ORIGEM_ALEATORIA = True

# 2 - ORIGEM FIXA: todo episódio começa na origem do PPO; a convergência é medida saindo só da origem
# ORIGEM_ALEATORIA = False

# ----------------------------------------------------------------------------

# --- LIMITE DE PASSOS POR EPISÓDIO ---
# Com o mesmo limite em passos, células menores ganham um percurso máximo menor em metros (200 passos = 1000 m com
# 5 m e 3000 m com 15 m), e o experimento mistura o efeito do tamanho da célula com o do limite.

# 1 - PROPORCIONAL À CÉLULA: o limite vale a mesma distância em metros para todos os tamanhos (600, 300 e 200 passos)
LIMITE_PROPORCIONAL = True

# 2 - FIXO: o mesmo número de passos para todos os tamanhos (o que as rodadas 1 e 2 usaram)
# LIMITE_PROPORCIONAL = False

LIMITE_PASSOS_FIXO = 200      # O mesmo max_steps do carla_grid_env.py
DISTANCIA_LIMITE_M = 3000.0   # 200 passos de 15 m: com 15 m o limite continua igual ao do treino

# ----------------------------------------------------------------------------

# De quantos em quantos episódios a política gulosa é testada para medir a convergência.
# Na origem aleatória o teste sai de todas as células (centenas de caminhos), então é feito com menos frequência
INTERVALO_AVALIACAO = 10
INTERVALO_AVALIACAO_ALEATORIA = 50

# Quantas vezes o BFS é repetido só para o tempo dele ser medido com precisão (uma rodada dura microssegundos)
REPETICOES_BFS = 200

# Como cada modo aparece no nome da pasta ("" = rodadas de antes do modo ir para o nome)
SUFIXOS_MODO = ("_fixa", "_aleatoria", "")

def ler_argumentos():

    parser = argparse.ArgumentParser(description="Experimento de discretização do Q-Learning (Town01)")
    parser.add_argument(
        "--origem", choices=["fixa", "aleatoria"], default=None,
        help="Onde cada episódio de treino começa. Sem esta opção, vale o ORIGEM_ALEATORIA do arquivo."
    )
    return parser.parse_args()

def obter_proximo_id():

    # Primeiro número de rodada sem pasta, para nunca sobrescrever uma rodada anterior.
    # A numeração é uma só para os dois modos (como no treino)
    contador = 1
    while any((DIR_LOGS / f"discretizacao_{contador}{sufixo}").exists() for sufixo in SUFIXOS_MODO):
        contador += 1
    return contador

def limite_de_passos(tamanho_celula):

    # Limite de passos por episódio para este tamanho de célula (ver LIMITE_PROPORCIONAL)
    if LIMITE_PROPORCIONAL:
        return int(round(DISTANCIA_LIMITE_M / tamanho_celula))
    return LIMITE_PASSOS_FIXO

def descricao_limite():

    # Texto curto para títulos e resumo
    if LIMITE_PROPORCIONAL:
        return f"limite de {DISTANCIA_LIMITE_M:.0f} m por episódio"
    return f"limite de {LIMITE_PASSOS_FIXO} passos por episódio"

def calcular_media_movel(valores, janela):

    # Média móvel desde o primeiro episódio (igual à do treino_agente_qlearning.py)
    arr = np.asarray(valores, dtype=float)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    indices = np.arange(1, len(arr) + 1)
    inicios = np.maximum(0, indices - janela)
    return (cumsum[indices] - cumsum[inicios]) / (indices - inicios)

def caminho_guloso(env, q_table):

    # Segue a política gulosa (argmax da Tabela Q) a partir da origem, com as mesmas regras de movimento do step()
    coord = env.inicio_coord
    caminho = [coord]

    for _ in range(env.max_steps):

        acao = int(np.argmax(q_table[env.coord_para_id[coord]]))
        dx, dy, _ = env.acoes[acao]
        proxima = (coord[0] + dx, coord[1] + dy)

        # Movimento inválido deixa o carro parado na célula, igual ao ambiente
        if proxima in env.coord_para_id:
            coord = proxima
            caminho.append(coord)

        if coord == env.destino_coord:
            return caminho, True

    return caminho, False

def medir_estatico(env):

    # Parte do experimento que não depende de sorteio: tamanho do grid, BFS e erros da discretização
    inicio = time.perf_counter()
    for _ in range(REPETICOES_BFS):
        bfs = env.calcular_caminho_bfs(env.inicio_coord, env.destino_coord)
    tempo_bfs_ms = (time.perf_counter() - inicio) / REPETICOES_BFS * 1000.0

    # Distância de cada célula até o destino (um BFS saindo do destino, que expande o mapa inteiro).
    # É a referência da origem aleatória: o planejador clássico resolve todas as origens de uma vez
    distancias = env.distancias_ate(env.destino_coord)

    erros = np.asarray(env.erros_quantizacao)
    distancia_bfs_m = env.passos_otimos * env.tamanho_celula

    rota_passos = len(env.rota_celulas) - 1
    rota_valida = all(c in env.coord_para_id for c in env.rota_celulas)

    return {
        "tamanho_celula": env.tamanho_celula,
        "limite_passos": env.max_steps,
        "num_estados": env.num_estados,
        "passos_otimos": env.passos_otimos,
        "distancia_bfs_m": distancia_bfs_m,
        "erro_comprimento_pct": (distancia_bfs_m - DISTANCIA_OBJETIVO) / DISTANCIA_OBJETIVO * 100.0,
        "erro_origem_m": env.coord_para_loc[env.inicio_coord].distance(env.origem_location),
        "erro_destino_m": env.coord_para_loc[env.destino_coord].distance(env.destino_location),
        "erro_quant_medio_m": float(np.mean(erros)),
        "erro_quant_p95_m": float(np.percentile(erros, 95)),
        "celulas_ambiguas": env.celulas_ambiguas,
        "celulas_juncao": env.celulas_juncao,
        "n_caminhos_otimos": bfs["n_caminhos_otimos"],
        "bfs_nos_expandidos": bfs["nos_expandidos"],
        "bfs_tempo_ms": tempo_bfs_ms,
        "bfs_mapa_nos_expandidos": len(distancias),
        "distancia_media_ao_destino": float(np.mean([d for c, d in distancias.items() if c != env.destino_coord])),
        "distancia_max_ao_destino": max(distancias.values()),
        "rota_ppo_passos": rota_passos,
        "rota_ppo_valida": rota_valida,
        "rota_ppo_e_otima": rota_valida and rota_passos == env.passos_otimos,
        "rota_ppo_igual_bfs": env.rota_celulas == bfs["caminho"],
        "caminho_bfs": bfs["caminho"],
        "distancias": distancias
    }

def treinar_uma_vez(env, semente, estatico, origem_aleatoria):

    rng = np.random.default_rng(semente)
    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    epsilon = EPSILON_INICIAL
    distancias = estatico["distancias"]

    sucessos = np.zeros(EPISODIOS)
    passos_ep = np.zeros(EPISODIOS, dtype=int)
    passos_otimos_ep = np.zeros(EPISODIOS, dtype=int)  # Ótimo da origem de cada episódio (fixo na origem fixa)
    avaliacoes = []  # (episódio, política ótima/convergida naquele teste)
    curva_todas = []  # Só na origem aleatória: (episódio, % de células que chegam, % pelo caminho ótimo)
    tempo_treino = 0.0
    intervalo = INTERVALO_AVALIACAO_ALEATORIA if origem_aleatoria else INTERVALO_AVALIACAO

    for ep in range(EPISODIOS):

        inicio_ep = time.perf_counter()

        # A semente vai no primeiro reset e controla o sorteio da origem (na origem fixa não há sorteio)
        estado, _ = env.reset(seed=semente if ep == 0 else None, options={"origem_aleatoria": origem_aleatoria})
        passos_otimos_ep[ep] = distancias[env.coord_atual]
        terminou = False

        while not terminou:

            # Política epsilon-greedy (mesma do treino, só que com o gerador da semente para repetir o resultado)
            if rng.random() < epsilon:
                acao = int(rng.integers(env.action_space.n))
            else:
                acao = int(np.argmax(q_table[estado]))

            proximo_estado, recompensa, terminated, truncated, info = env.step(acao)

            # Equação de Bellman do Q-Learning
            melhor_futuro = 0.0 if terminated else np.max(q_table[proximo_estado])
            q_table[estado, acao] += ALPHA * (recompensa + GAMMA * melhor_futuro - q_table[estado, acao])

            estado = proximo_estado
            passos_ep[ep] += 1
            sucessos[ep] = 1.0 if info.get("is_success", False) else 0.0
            terminou = terminated or truncated

        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        tempo_treino += time.perf_counter() - inicio_ep

        # Fora do cronômetro: testa a política gulosa de tempos em tempos
        if (ep + 1) % intervalo == 0:

            if origem_aleatoria:
                # Convergido = a política chega ao destino saindo de TODAS as células
                resumo = resumir_avaliacao(env.avaliar_politica_gulosa(q_table))
                curva_todas.append((ep + 1, resumo["sucesso_pct"], resumo["otimas_pct"]))
                avaliacoes.append((ep + 1, resumo["sucesso_pct"] == 100.0))
            else:
                # Convergido = a política chega ao destino saindo da origem, em exatamente passos_otimos passos
                caminho, chegou = caminho_guloso(env, q_table)
                avaliacoes.append((ep + 1, chegou and len(caminho) - 1 == env.passos_otimos))

    # "Primeiro" é a primeira vez que o teste passou; "estável" é a partir de quando ele nunca mais falhou
    ep_primeiro_otimo = next((ep for ep, ok in avaliacoes if ok), None)
    ep_estavel = None

    for ep, ok in reversed(avaliacoes):

        if not ok:
            break

        ep_estavel = ep

    caminho_final, chegou_final = caminho_guloso(env, q_table)
    passos_ate_estavel = int(np.sum(passos_ep[:ep_estavel])) if ep_estavel is not None else None

    # Política final saindo de todas as células (nos dois modos, para comparar a origem fixa com a aleatória)
    resumo_final = resumir_avaliacao(env.avaliar_politica_gulosa(q_table))

    return {
        "semente": semente,
        "convergiu": ep_estavel is not None,
        "ep_primeiro_otimo": ep_primeiro_otimo,
        "ep_estavel": ep_estavel,
        "passos_ate_estavel": passos_ate_estavel,
        "passos_finais": (len(caminho_final) - 1) if chegou_final else None,
        "caminho_igual_bfs": chegou_final and caminho_final == estatico["caminho_bfs"],
        "atualizacoes_totais": int(np.sum(passos_ep)),
        "tempo_treino_s": tempo_treino,
        "q_table_kb": q_table.nbytes / 1024.0,
        "cobertura_estados_pct": float(np.mean(np.any(q_table != 0.0, axis=1))) * 100.0,
        "sucesso_ultimos_100_pct": float(np.mean(sucessos[-100:])) * 100.0,
        "todas_chegam_final_pct": resumo_final["sucesso_pct"],
        "todas_otimas_final_pct": resumo_final["otimas_pct"],
        "sucessos": sucessos,
        "passos_ep": passos_ep,
        "passos_otimos_ep": passos_otimos_ep,
        "curva_todas": curva_todas
    }

def mediana_ou_nan(valores):

    validos = [v for v in valores if v is not None]
    return float(np.median(validos)) if validos else float("nan")

def imprimir_resumo(estaticos, execucoes, origem_aleatoria):

    modo = "origem aleatória" if origem_aleatoria else "origem fixa"
    print("\n" + "=" * 100)
    print(f"RESUMO DO EXPERIMENTO DE DISCRETIZAÇÃO (Q-Learning, Town01, {modo}, {descricao_limite()})")
    print("=" * 100)

    for tamanho in estaticos:

        e = estaticos[tamanho]
        runs = execucoes.get(tamanho, [])

        print(f"\n--- Células de {tamanho:.0f} m ---")
        print(
            f"Grid: {e['num_estados']} estados | Limite: {e['limite_passos']} passos por episódio | Rota ótima (BFS): {e['passos_otimos']} passos = "
            f"{e['distancia_bfs_m']:.0f} m (erro de {e['erro_comprimento_pct']:+.1f}% sobre os {DISTANCIA_OBJETIVO:.0f} m) | "
            f"Caminhos ótimos distintos: {e['n_caminhos_otimos']}"
        )
        print(
            f"Erro de posição: origem {e['erro_origem_m']:.1f} m | destino {e['erro_destino_m']:.1f} m | "
            f"quantização média {e['erro_quant_medio_m']:.1f} m (p95 {e['erro_quant_p95_m']:.1f} m) | "
            f"Células ambíguas: {e['celulas_ambiguas']} | Células com cruzamento: {e['celulas_juncao']}"
        )
        print(
            f"Rota do PPO: {e['rota_ppo_passos']} passos | válida no grid: {e['rota_ppo_valida']} | "
            f"tem o comprimento ótimo: {e['rota_ppo_e_otima']} | igual ao caminho do BFS: {e['rota_ppo_igual_bfs']}"
        )
        print(
            f"Custo do BFS: {e['bfs_nos_expandidos']} nós expandidos | {e['bfs_tempo_ms']:.3f} ms | "
            f"distância ao destino: média {e['distancia_media_ao_destino']:.1f} e máxima {e['distancia_max_ao_destino']} passos"
        )

        if not runs:
            continue

        convergidas = [r for r in runs if r["convergiu"]]

        if origem_aleatoria:
            print(f"Q-Learning: {len(convergidas)}/{len(runs)} sementes chegaram a 100% das células alcançando o destino")
            nos_referencia = e["bfs_mapa_nos_expandidos"]
        else:
            print(
                f"Q-Learning: {len(convergidas)}/{len(runs)} sementes convergiram para o ótimo | "
                f"caminho final idêntico ao BFS em {sum(1 for r in runs if r['caminho_igual_bfs'])}/{len(runs)}"
            )
            nos_referencia = e["bfs_nos_expandidos"]

        if convergidas:

            ep_mediano = mediana_ou_nan([r["ep_estavel"] for r in convergidas])
            passos_medianos = mediana_ou_nan([r["passos_ate_estavel"] for r in convergidas])
            print(
                f"Episódios até ficar estável (mediana): {ep_mediano:.0f} | "
                f"Interações até ficar estável (mediana): {passos_medianos:.0f} "
                f"({passos_medianos / nos_referencia:.0f}x os nós do BFS)"
            )

        chegam = [r["todas_chegam_final_pct"] for r in runs]
        otimas = [r["todas_otimas_final_pct"] for r in runs]
        print(
            f"Política final saindo de todas as células: chegam {np.mean(chegam):.1f}% (de {min(chegam):.1f} a {max(chegam):.1f}) | "
            f"pelo caminho ótimo {np.mean(otimas):.1f}% (de {min(otimas):.1f} a {max(otimas):.1f})"
        )
        print(
            f"Tempo de treino: {np.mean([r['tempo_treino_s'] for r in runs]):.1f} s (média) | "
            f"Tabela Q: {runs[0]['q_table_kb']:.0f} KB | "
            f"Estados visitados: {np.mean([r['cobertura_estados_pct'] for r in runs]):.0f}% | "
            f"Sucesso nos últimos 100 episódios: {np.mean([r['sucesso_ultimos_100_pct'] for r in runs]):.0f}%"
        )

    print("\n" + "=" * 100)

def salvar_csvs(estaticos, execucoes, pasta):

    # Uma linha por tamanho de célula (parte sem sorteio)
    caminho_estatico = pasta / "discretizacao_estatico.csv"
    campos_estaticos = [k for k in next(iter(estaticos.values())).keys() if k not in ("caminho_bfs", "distancias")]

    with open(caminho_estatico, "w", newline="") as arquivo:

        escritor = csv.DictWriter(arquivo, fieldnames=campos_estaticos)
        escritor.writeheader()

        for e in estaticos.values():
            escritor.writerow({k: e[k] for k in campos_estaticos})

    # Uma linha por tamanho de célula e semente (parte do Q-Learning)
    caminho_execucoes = pasta / "discretizacao_execucoes.csv"
    campos_execucoes = [
        "tamanho_celula", "semente", "convergiu", "ep_primeiro_otimo", "ep_estavel", "passos_ate_estavel",
        "passos_finais", "caminho_igual_bfs", "atualizacoes_totais", "tempo_treino_s", "q_table_kb",
        "cobertura_estados_pct", "sucesso_ultimos_100_pct", "todas_chegam_final_pct", "todas_otimas_final_pct"
    ]

    with open(caminho_execucoes, "w", newline="") as arquivo:

        escritor = csv.DictWriter(arquivo, fieldnames=campos_execucoes)
        escritor.writeheader()

        for tamanho, runs in execucoes.items():
            for r in runs:
                linha = {k: r[k] for k in campos_execucoes if k != "tamanho_celula"}
                linha["tamanho_celula"] = tamanho
                escritor.writerow(linha)

    print(f"Tabelas salvas em '{caminho_estatico}' e '{caminho_execucoes}'")

def plotar_resultados(estaticos, execucoes, pasta, n_rodada, origem_aleatoria):

    tamanhos = [t for t in estaticos if execucoes.get(t)]
    cores = {t: c for t, c in zip(estaticos, ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"])}
    rotulos = [f"{t:.0f} m" for t in estaticos]
    janela = 50
    modo = "origem aleatória" if origem_aleatoria else "origem fixa"

    # Figura 1: curvas de aprendizado (média e desvio entre as sementes).
    # Na origem aleatória ganha um painel a mais: a política testada saindo de todas as células
    if tamanhos:

        n_paineis = 3 if origem_aleatoria else 2
        fig, eixos = plt.subplots(n_paineis, 1, figsize=(10, 4 * n_paineis), sharex=True)
        ax1, ax2 = eixos[0], eixos[1]

        for t in tamanhos:

            runs = execucoes[t]
            suave_sucesso = np.array([calcular_media_movel(r["sucessos"] * 100.0, janela) for r in runs])

            # Passos divididos pelo ótimo da origem de cada episódio (na origem fixa, é sempre o mesmo ótimo)
            suave_passos = np.array([
                calcular_media_movel(r["passos_ep"] / np.maximum(r["passos_otimos_ep"], 1), janela) for r in runs
            ])

            for ax, curvas in ((ax1, suave_sucesso), (ax2, suave_passos)):
                media = curvas.mean(axis=0)
                desvio = curvas.std(axis=0)
                ax.plot(media, linewidth=2, color=cores[t], label=f"Células de {t:.0f} m")
                ax.fill_between(np.arange(len(media)), media - desvio, media + desvio, color=cores[t], alpha=0.15)

            if origem_aleatoria:
                episodios = [ep for ep, _, _ in runs[0]["curva_todas"]]
                for indice, estilo, nome in ((1, "-", "chegam ao destino"), (2, "--", "pelo caminho ótimo")):
                    curvas = np.array([[ponto[indice] for ponto in r["curva_todas"]] for r in runs])
                    eixos[2].plot(
                        episodios, curvas.mean(axis=0), linewidth=2, linestyle=estilo, color=cores[t],
                        label=f"{t:.0f} m - {nome}"
                    )

        ax1.set_ylabel("Taxa de sucesso no treino (%)")
        ax1.set_title(
            f"Q-Learning: efeito do tamanho da célula (média ± desvio, {len(SEMENTES)} sementes)\n"
            f"rodada {n_rodada}, {modo}, {descricao_limite()}"
        )
        ax1.set_ylim(-5, 105)
        ax1.legend()
        ax1.grid(True)

        ax2.set_ylabel("Passos por episódio / passos ótimos")
        ax2.set_yscale("log")
        ax2.grid(True, which="both")

        if origem_aleatoria:
            eixos[2].set_ylabel("Células (%)")
            eixos[2].set_title(
                f"Política gulosa saindo de todas as células (média das sementes, testada a cada {INTERVALO_AVALIACAO_ALEATORIA} ep.)"
            )
            eixos[2].set_ylim(-5, 105)
            eixos[2].legend(fontsize=8, ncol=len(tamanhos))
            eixos[2].grid(True)

        eixos[-1].set_xlabel("Episódio")
        fig.tight_layout()
        caminho = pasta / "grafico_discretizacao_aprendizado.png"
        fig.savefig(caminho, dpi=150)
        print(f"Gráfico de aprendizado salvo em '{caminho}'")

    # Figura 2: painel de resumo (tamanho do problema, convergência, custo e erro de posição)
    fig2, ((bx1, bx2), (bx3, bx4)) = plt.subplots(2, 2, figsize=(12, 9))
    posicoes = np.arange(len(estaticos))

    # Painel 1: tamanho do problema
    bx1.bar(posicoes, [estaticos[t]["num_estados"] for t in estaticos], color=[cores[t] for t in estaticos])
    bx1.set_xticks(posicoes)
    bx1.set_xticklabels(rotulos)
    bx1.set_ylabel("Estados (células do grid)")
    bx1.set_title("Tamanho do problema")
    bx1.set_ylim(0, max(estaticos[t]["num_estados"] for t in estaticos) * 1.2)  # Folga para o texto acima das barras
    bx1.grid(True, axis="y")

    for i, t in enumerate(estaticos):
        bx1.text(
            i, estaticos[t]["num_estados"],
            f"rota ótima: {estaticos[t]['passos_otimos']} passos\nlimite: {estaticos[t]['limite_passos']} passos",
            ha="center", va="bottom", fontsize=9
        )

    # Painel 2: episódios até a política ficar estável (ótima na origem fixa; todas as células chegando na aleatória)
    dados = [[r["ep_estavel"] for r in execucoes.get(t, []) if r["convergiu"]] for t in estaticos]
    bx2.boxplot([d if d else [np.nan] for d in dados], positions=posicoes)
    bx2.set_xticks(posicoes)
    bx2.set_xticklabels(rotulos)
    bx2.set_ylabel("Episódios até ficar estável")
    bx2.set_title("Convergência: todas as células chegam ao destino" if origem_aleatoria else "Convergência para o caminho ótimo")
    bx2.grid(True, axis="y")

    # Eixo a partir do 0 (caixas perto da base, como a de 15 m, ficam visíveis) e uma folga no topo para o texto
    maximo = max([max(d) for d in dados if d], default=1)
    bx2.set_ylim(0, maximo * 1.35)

    # Contagem no alto do painel, acima das caixas, para não cobrir nenhuma delas.
    # Na origem aleatória mostra também quanto do mapa chega pelo caminho ótimo no fim
    for i, t in enumerate(estaticos):
        runs = execucoes.get(t, [])
        texto = f"{sum(1 for r in runs if r['convergiu'])}/{len(runs)}\nconvergiram"
        if origem_aleatoria and runs:
            texto += f"\nótimas: {np.mean([r['todas_otimas_final_pct'] for r in runs]):.0f}%"
        bx2.text(i, 0.97, texto, transform=bx2.get_xaxis_transform(), ha="center", va="top", fontsize=9)

    # Painel 3: custo computacional, BFS contra Q-Learning (operações, escala log).
    # Na origem aleatória o BFS de referência é o que resolve o mapa inteiro (sai do destino e expande todas as células)
    largura = 0.35
    if origem_aleatoria:
        bfs_nos = [estaticos[t]["bfs_mapa_nos_expandidos"] for t in estaticos]
        rotulo_bfs = "BFS do mapa inteiro (nós expandidos)"
    else:
        bfs_nos = [estaticos[t]["bfs_nos_expandidos"] for t in estaticos]
        rotulo_bfs = "BFS (nós expandidos)"
    q_passos = [
        mediana_ou_nan([r["passos_ate_estavel"] for r in execucoes.get(t, []) if r["convergiu"]]) for t in estaticos
    ]
    bx3.bar(posicoes - largura / 2, bfs_nos, largura, label=rotulo_bfs, color="tab:gray")
    bx3.bar(posicoes + largura / 2, q_passos, largura, label="Q-Learning (interações até estabilizar)", color="tab:red")
    bx3.set_yscale("log")
    bx3.set_xticks(posicoes)
    bx3.set_xticklabels(rotulos)
    bx3.set_ylabel("Operações (escala log)")
    bx3.set_title("Custo computacional")
    bx3.legend(fontsize=8)
    bx3.grid(True, axis="y", which="both")

    # Painel 4: erro de posição causado pela discretização
    largura = 0.25
    bx4.bar(posicoes - largura, [estaticos[t]["erro_destino_m"] for t in estaticos], largura, label="Destino (célula x ponto real)")
    bx4.bar(posicoes, [estaticos[t]["erro_quant_medio_m"] for t in estaticos], largura, label="Quantização média")
    bx4.bar(posicoes + largura, [estaticos[t]["erro_quant_p95_m"] for t in estaticos], largura, label="Quantização p95")
    bx4.set_xticks(posicoes)
    bx4.set_xticklabels(rotulos)
    bx4.set_ylabel("Erro de posição (m)")
    bx4.set_title("Perda de resolução")
    bx4.legend(fontsize=8)
    bx4.grid(True, axis="y")

    fig2.suptitle(f"Experimento de discretização - rodada {n_rodada}, {modo}, {descricao_limite()}")
    fig2.tight_layout()
    caminho2 = pasta / "grafico_discretizacao_resumo.png"
    fig2.savefig(caminho2, dpi=150)
    print(f"Gráfico-resumo salvo em '{caminho2}'")

    # --- COMENTAR CASO NÃO QUEIRA ABRIR A JANELA DO GRÁFICO (RODAR EM LOTE) ---

    plt.show()

    # --------------------------------------------------------------------------

def main():

    # Modo desta rodada: o do terminal (--origem), se foi passado; senão, o do arquivo
    argumentos = ler_argumentos()
    origem_aleatoria = (argumentos.origem == "aleatoria") if argumentos.origem else ORIGEM_ALEATORIA
    sufixo = "_aleatoria" if origem_aleatoria else "_fixa"
    modo = "origem aleatória" if origem_aleatoria else "origem fixa"

    # A pasta só é criada na hora de salvar: uma rodada que falha antes de medir algo não gasta um número
    n_rodada = obter_proximo_id()
    pasta = DIR_LOGS / f"discretizacao_{n_rodada}{sufixo}"
    print(f"Experimento de discretização - rodada {n_rodada}, {modo}, {descricao_limite()} (resultados em '{pasta}')")

    estaticos = {}
    execucoes = {}

    try:

        for tamanho in TAMANHOS_CELULA:

            print(f"\n=== Construindo o grid com células de {tamanho:.0f} m ===")
            env = CarlaGridEnv(
                tamanho_celula=tamanho,
                modo_visual=False,
                indice_spawn=INDICE_SPAWN,
                distancia_objetivo=DISTANCIA_OBJETIVO,
                recompensa_objetivo=RECOMPENSA_OBJETIVO
            )

            # Só esta rodada do experimento usa este limite: o treino e a avaliação continuam com o do ambiente
            env.max_steps = limite_de_passos(tamanho)

            try:

                estaticos[tamanho] = medir_estatico(env)
                execucoes[tamanho] = []

                # O treino não usa o CARLA (no modo não visual o step só mexe em dicionários), então roda rápido
                for semente in SEMENTES:

                    resultado = treinar_uma_vez(env, semente, estaticos[tamanho], origem_aleatoria)
                    execucoes[tamanho].append(resultado)

                    estavel = resultado["ep_estavel"] if resultado["convergiu"] else "não convergiu"
                    print(
                        f"Células {tamanho:.0f} m | semente {semente} | estável em: {estavel} | "
                        f"passos finais: {resultado['passos_finais']} (ótimo: {env.passos_otimos}) | "
                        f"todas as células: {resultado['todas_chegam_final_pct']:.1f}% chegam, "
                        f"{resultado['todas_otimas_final_pct']:.1f}% ótimas | "
                        f"{resultado['tempo_treino_s']:.1f} s"
                    )

            finally:

                env.close()

    except KeyboardInterrupt:

        print("\nExperimento interrompido manualmente pelo usuário (resumindo o que já foi medido).")

    if estaticos:

        imprimir_resumo(estaticos, execucoes, origem_aleatoria)
        os.makedirs(pasta, exist_ok=True)
        salvar_csvs(estaticos, execucoes, pasta)
        plotar_resultados(estaticos, execucoes, pasta, n_rodada, origem_aleatoria)

if __name__ == '__main__':

    main()
