import os
import sys
import platform
import subprocess
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium
import torch
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from carla_env import CarlaEnv  # Importa a classe criada na mesma pasta
from config_ppo import (
    RAIZ_PROJETO, DIR_LOGS, DIR_CHECKPOINTS, DISTANCIA_OBJETIVO,
    parametros_ambiente, carregar_metadados, salvar_metadados, run_id_do_checkpoint, pasta_logs_do_checkpoint
)

# Os parâmetros do ambiente (spawn, distância, velocidade, N_FRAMES...) ficam no config_ppo.py, compartilhados com a avaliação

# --- TREINO ---

# Semente do PPO (pesos iniciais da rede e sorteio das ações). Para o relatório, treine a configuração final com
# 3 sementes (0, 1 e 2), uma execução por semente, e reporte média ± desvio. O CARLA não é 100% determinístico,
# então a mesma semente não reproduz o treino bit a bit, mas remove a maior fonte de variação
SEMENTE = 0

TOTAL_STEPS = 350000     # Meta de passos (numa retomada, conta os que o modelo já tem). Use 50000 para um teste rápido.
                         # O PPO sempre termina o rollout em andamento, então o total final passa um pouco da meta
FREQ_CHECKPOINT = 25000  # Salva uma cópia de segurança a cada tantos passos

# Hiperparâmetros de um treino novo (numa retomada eles vêm do arquivo salvo, e este bloco não tem efeito)
HIPERPARAMETROS_PPO = {
    "learning_rate": 0.0002,                   # Atualizações suaves na CNN
    "n_steps": 2048,                           # Passos coletados entre um update e outro (não é por episódio). Com 1024 o aprendizado ficou muito instável
    "batch_size": 256,                         # Com 64 o gradiente da CNN ficava muito ruidoso
    "ent_coef": 0.005,                         # Segura o desvio-padrão da exploração. Com 0.0 ele encolheu de 0.37 para 0.09 e o treino travou antes da curva (execução 1); com 0.01 ele não encolhia nunca (execuções antigas 3 e 4)
    "policy_kwargs": {"log_std_init": -1.0},   # Começa explorando com desvio de ~0.37 em vez de 1.0, bem menos volante aleatório
}

# Informações do ambiente que o Monitor grava no CSV, uma linha por episódio
COLUNAS_MONITOR = (
    "is_success", "checkpoints_alcancados", "distancia_percorrida", "motivo_termino", "velocidade_media_kmh",
    "erro_lateral_medio_m", "erro_lateral_max_m", "variacao_volante_media", "tempo_simulado_s", "passo_global"
)

# --- RETOMADA DO TREINO (para quando o CARLA cair no meio de uma execução) ---

# Retomar continua a MESMA execução: mesmo número, mesmo CSV (as linhas novas são anexadas), mesmo JSON e gráficos.
# Execuções antigas (CSV sem a coluna passo_global, até a 8) não podem ser emendadas e viram uma execução nova

# 1 - NÃO RETOMA O TREINO ANTERIOR
RETOMAR_DE = None

# 2 - RETOMA A PARTIR DO CHECKPOINT ESCOLHIDO (NECESSÁRIO MUDAR O NOME DO ARQUIVO NA LINHA)
# RETOMAR_DE = DIR_CHECKPOINTS / "modelo_ppo_1_interrompido.zip"
# RETOMAR_DE = DIR_CHECKPOINTS / "treinos_antigos" / "modelo_ppo_8_final.zip"   # Treinos de antes da reorganização

# ----------------------------------------------------------------------------

# --- PLOTAGEM DE GRÁFICOS (para quando o CARLA cair no meio de uma execução) ---

# 1 - NOVO TREINO, NORMAL
APENAS_PLOTAR_EXECUCAO = None

# Passa o número de uma execução anterior, só refaz os gráficos a partir do CSV, sem abrir o CARLA
# APENAS_PLOTAR_EXECUCAO = 1

# ----------------------------------------------------------------------------

def agora():

    return datetime.now().isoformat(timespec="seconds")

def obter_proximo_id():

    # Procura o primeiro número livre entre logs e checkpoints, assim nenhum treino antigo é sobrescrito
    contador = 1
    while True:
        existe_csv = (DIR_LOGS / f"ppo_{contador}.monitor.csv").exists()
        existe_json = (DIR_LOGS / f"ppo_{contador}.json").exists()
        existe_png = (DIR_LOGS / f"grafico_ppo_{contador}.png").exists()
        existe_sucesso = (DIR_LOGS / f"grafico_sucesso_ppo_{contador}.png").exists()
        existe_distancia = (DIR_LOGS / f"grafico_distancia_ppo_{contador}.png").exists()
        existe_ckpt = any(DIR_CHECKPOINTS.glob(f"modelo_ppo_{contador}_*.zip"))

        if not (existe_csv or existe_json or existe_png or existe_sucesso or existe_distancia or existe_ckpt):
            return contador
        contador += 1

def colunas_do_csv(caminho_csv):

    # A 1ª linha do Monitor é metadado em JSON; a 2ª é o cabeçalho
    with open(caminho_csv) as arquivo:
        arquivo.readline()
        return arquivo.readline().strip().split(",")

def contar_episodios(caminho_csv):

    with open(caminho_csv) as arquivo:
        return max(0, sum(1 for _ in arquivo) - 2)

def definir_execucao():

    # Devolve (número da execução, se o CSV existente deve ser continuado)
    if RETOMAR_DE is None:
        return obter_proximo_id(), False

    run_origem = run_id_do_checkpoint(RETOMAR_DE)
    csv_origem = DIR_LOGS / f"ppo_{run_origem}.monitor.csv"

    # Só emenda checkpoints da pasta atual: um de treinos_antigos tem o mesmo número de uma execução nova diferente
    da_pasta_atual = pasta_logs_do_checkpoint(RETOMAR_DE) == DIR_LOGS

    if (da_pasta_atual and run_origem is not None and csv_origem.exists()
            and colunas_do_csv(csv_origem) == ["r", "l", "t", *COLUNAS_MONITOR]):
        return run_origem, True

    novo_id = obter_proximo_id()
    motivo = "é de um treino antigo (treinos_antigos)" if not da_pasta_atual else "é do formato antigo (CSV sem passo_global)"
    print(f"A execução de '{RETOMAR_DE.name}' {motivo} e não pode ser emendada: a retomada vira a execução {novo_id}.")
    return novo_id, False

def info_git():

    # Commit do código e se havia mudanças não commitadas nos casos de teste (o commit sozinho não descreve o código nesse caso)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=RAIZ_PROJETO, capture_output=True, text=True, check=True
        ).stdout.strip()
        alteracoes = subprocess.run(
            ["git", "status", "--porcelain", "--", "casos_teste"],
            cwd=RAIZ_PROJETO, capture_output=True, text=True, check=True
        ).stdout.splitlines()
        return {"commit": commit, "arquivos_alterados_nao_commitados": [linha.strip() for linha in alteracoes]}

    except Exception as erro:
        return {"erro": str(erro)}

def versoes():

    return {
        "python": platform.python_version(),
        "stable_baselines3": stable_baselines3.__version__,
        "torch": torch.__version__,
        "gymnasium": gymnasium.__version__,
        "numpy": np.__version__
    }

def hiperparametros_do_modelo(modelo):

    # Lê os valores do próprio modelo: numa retomada eles vêm do arquivo salvo, não do bloco HIPERPARAMETROS_PPO
    taxa = modelo.learning_rate
    return {
        "learning_rate": taxa(1.0) if callable(taxa) else taxa,
        "n_steps": modelo.n_steps,
        "batch_size": modelo.batch_size,
        "n_epochs": modelo.n_epochs,
        "gamma": modelo.gamma,
        "gae_lambda": modelo.gae_lambda,
        "clip_range": modelo.clip_range(1.0),
        "ent_coef": modelo.ent_coef,
        "vf_coef": modelo.vf_coef,
        "max_grad_norm": modelo.max_grad_norm,
        "target_kl": modelo.target_kl,
        "use_sde": modelo.use_sde,
        "policy_kwargs": modelo.policy_kwargs
    }

def salvar_progresso(modelo, run_id, segmento):

    # Salva o modelo do jeito que está, para poder retomar. Usado no Ctrl+C e em qualquer erro (ex.: o CARLA caiu)
    if modelo is None:
        return

    caminho = DIR_CHECKPOINTS / f"modelo_ppo_{run_id}_interrompido"
    print("Salvando o progresso atual...")

    try:
        modelo.save(str(caminho))
        print(f"Progresso salvo em '{caminho}.zip' ({modelo.num_timesteps} passos)")

        if segmento is not None:
            segmento["modelo_salvo"] = f"{caminho.name}.zip"

    except Exception as erro:
        print(f"Não foi possível salvar o progresso: {erro}")

def filtrar_ramos_descartados(df, run_id):

    # Num treino retomado, os episódios jogados DEPOIS do checkpoint usado na retomada (e antes da queda) são de uma
    # política que foi jogada fora. Eles continuam no CSV, mas saem do gráfico para a curva não "voltar no tempo"
    if "passo_global" not in df.columns:
        return df

    passos = pd.to_numeric(df["passo_global"], errors="coerce")
    manter = pd.Series(True, index=df.index)

    metadados = carregar_metadados(run_id)
    segmentos = (metadados or {}).get("segmentos", [])

    for segmento in segmentos[1:]:
        anteriores = df.index < segmento["episodios_no_csv_antes"]
        manter &= ~(anteriores & (passos > segmento["passo_inicial"]))

    descartados = int((~manter).sum())
    if descartados > 0:
        print(f"{descartados} episódios de trechos descartados por retomadas ficaram fora dos gráficos (continuam no CSV)")

    return df[manter].reset_index(drop=True)

def resumir_terminos(df, janela):

    # Mostra por que os episódios estão acabando. É o jeito mais rápido de ver o que o agente anda aprendendo:
    # se "colisao" ou "fora_da_faixa" caem e "sucesso" ou "tempo_esgotado" sobem, o treino está indo bem
    if "motivo_termino" not in df.columns:
        return

    todos = df["motivo_termino"].value_counts(normalize=True) * 100.0
    recentes = df["motivo_termino"].tail(janela).value_counts(normalize=True) * 100.0

    print(f"\nMotivos de término dos episódios (todos | últimos {len(df.tail(janela))}):")

    for motivo in todos.index:
        print(f"  {motivo:<15} {todos[motivo]:5.1f}% | {recentes.get(motivo, 0.0):5.1f}%")

    for coluna, descricao, unidade in (
        ("velocidade_media_kmh", "Velocidade média", " km/h"),
        ("erro_lateral_medio_m", "Erro lateral médio", " m"),
        ("variacao_volante_media", "Variação média do volante", "")
    ):
        if coluna in df.columns:
            valores = pd.to_numeric(df[coluna], errors="coerce")
            print(
                f"{descricao} por episódio: {valores.mean():.3f}{unidade} "
                f"(últimos {len(df.tail(janela))}: {valores.tail(janela).mean():.3f}{unidade})"
            )

def plotar_resultados(caminho_csv, caminho_imagem, caminho_sucesso, caminho_distancia, run_id):

    if not os.path.exists(caminho_csv):
        print("Arquivo de log não encontrado para gerar o gráfico.")
        return

    # A primeira linha do Monitor é metadado em JSON, por isso o skiprows=1
    df = pd.read_csv(caminho_csv, skiprows=1)

    if df.empty:
        print("Nenhum episódio completo foi registrado ainda para plotar.")
        return

    df = filtrar_ramos_descartados(df, run_id)

    # Eixo X: passos de treino quando o CSV tem passo_global (emenda retomadas certinho); senão, número do episódio
    if "passo_global" in df.columns:
        eixo_x = pd.to_numeric(df["passo_global"], errors="coerce")
        rotulo_x = "Passos de treino"
    else:
        eixo_x = pd.Series(range(len(df)))
        rotulo_x = "Episódio"

    # Média móvel para suavizar o ruído natural do RL
    janela = min(20, len(df))
    df["recompensa_suave"] = df["r"].rolling(window=janela, min_periods=1).mean()
    df["passos_suave"] = df["l"].rolling(window=janela, min_periods=1).mean()

    # Distância percorrida (em metros) que o Monitor registrou
    if "distancia_percorrida" in df.columns:
        distancias = pd.to_numeric(df["distancia_percorrida"], errors="coerce").fillna(0.0)
    else:
        distancias = pd.Series([0.0] * len(df))

    df["distancia_suave"] = distancias.rolling(window=janela, min_periods=1).mean()

    # Taxa de sucesso (em %) que o Monitor registrou
    if "is_success" in df.columns:
        sucessos = (
            df["is_success"].astype(str).str.lower().isin(["true", "1", "1.0"]).astype(float) * 100.0
        )
    else:
        sucessos = pd.Series([0.0] * len(df))

    df["sucesso_suave"] = sucessos.rolling(window=janela, min_periods=1).mean()
    df["sucesso_acumulado"] = sucessos.expanding().mean()

    # Antes dos gráficos, um resumo em texto de como os episódios terminaram
    resumir_terminos(df, janela)

    # Painel completo (Recompensa, Passos, Distância Percorrida, Taxa de Sucesso e, nos CSVs novos, Erro Lateral)
    tem_lateral = "erro_lateral_medio_m" in df.columns
    n_paineis = 5 if tem_lateral else 4
    fig, eixos = plt.subplots(n_paineis, 1, figsize=(10, 3.5 * n_paineis), sharex=True)
    ax1, ax2, ax3, ax4 = eixos[:4]

    # Gráfico 1: Recompensa acumulada por episódio
    ax1.plot(eixo_x, df["r"], alpha=0.3, label="Recompensa por episódio")
    ax1.plot(eixo_x, df["recompensa_suave"], linewidth=2, label=f"Média móvel ({janela} ep.)")
    ax1.set_ylabel("Recompensa acumulada (escalada)")
    ax1.set_title(f"Evolução do Agente PPO no CARLA (Town01) - Execução {run_id}")
    ax1.legend()
    ax1.grid(True)

    # Gráfico 2: Passos sobrevividos por episódio
    ax2.plot(eixo_x, df["l"], alpha=0.3, color="orange", label="Passos por episódio")
    ax2.plot(eixo_x, df["passos_suave"], linewidth=2, color="red", label=f"Média móvel ({janela} ep.)")
    ax2.set_ylabel("Passos (decisões da rede)")
    ax2.legend()
    ax2.grid(True)

    # Gráfico 3: Distância percorrida por episódio
    ax3.plot(eixo_x, distancias, alpha=0.3, color="purple", label="Distância por episódio")
    ax3.plot(eixo_x, df["distancia_suave"], linewidth=2, color="indigo", label=f"Média móvel ({janela} ep.)")
    ax3.axhline(
        DISTANCIA_OBJETIVO, linestyle="--", color="gray", alpha=0.8,
        label=f"Distância do objetivo ({DISTANCIA_OBJETIVO:.0f}m)"
    )
    ax3.set_ylabel("Distância percorrida (m)")
    ax3.legend()
    ax3.grid(True)

    # Gráfico 4: Taxa de sucesso por episódio
    ax4.plot(
        eixo_x, df["sucesso_suave"], linewidth=2, color="green",
        label=f"Taxa de sucesso - média móvel ({janela} ep.)"
    )
    ax4.plot(
        eixo_x, df["sucesso_acumulado"], linewidth=1.5, linestyle="--", color="darkgreen", alpha=0.6,
        label="Taxa de sucesso acumulada"
    )
    ax4.set_ylabel("Taxa de sucesso (%)")
    ax4.set_ylim(-5, 105)
    ax4.legend()
    ax4.grid(True)

    # Gráfico 5: Erro lateral (o quanto o carro anda fora do centro da faixa)
    if tem_lateral:
        ax5 = eixos[4]
        lateral = pd.to_numeric(df["erro_lateral_medio_m"], errors="coerce")
        ax5.plot(eixo_x, lateral, alpha=0.3, color="teal", label="Erro lateral médio por episódio")
        ax5.plot(
            eixo_x, lateral.rolling(window=janela, min_periods=1).mean(), linewidth=2, color="darkslategray",
            label=f"Média móvel ({janela} ep.)"
        )
        ax5.set_ylabel("Erro lateral médio (m)")
        ax5.legend()
        ax5.grid(True)

    eixos[-1].set_xlabel(rotulo_x)

    fig.tight_layout()
    fig.savefig(caminho_imagem, dpi=150)
    print(f"Gráfico completo salvo em '{caminho_imagem}'")

    # Gráfico dedicado: Distância Percorrida x Passos de treino (ou episódios, nos CSVs antigos)
    fig_d, ax_d = plt.subplots(figsize=(10, 5))
    ax_d.plot(eixo_x, distancias, alpha=0.3, color="purple", label="Distância por episódio")
    ax_d.plot(eixo_x, df["distancia_suave"], linewidth=2, color="indigo", label=f"Média móvel ({janela} ep.)")
    ax_d.axhline(
        DISTANCIA_OBJETIVO, linestyle="--", color="gray", alpha=0.8,
        label=f"Distância do objetivo ({DISTANCIA_OBJETIVO:.0f}m)"
    )
    ax_d.set_title(f"Distância Percorrida × {rotulo_x} - PPO no CARLA (Town01) - Execução {run_id}")
    ax_d.set_xlabel(rotulo_x)
    ax_d.set_ylabel("Distância percorrida (m)")
    ax_d.legend()
    ax_d.grid(True)

    fig_d.tight_layout()
    fig_d.savefig(caminho_distancia, dpi=150)
    plt.close(fig_d)
    print(f"Gráfico de distância percorrida salvo em '{caminho_distancia}'")

    # Gráfico dedicado: Taxa de Sucesso x Passos de treino (ou episódios, nos CSVs antigos)
    fig_s, ax_s = plt.subplots(figsize=(10, 5))
    ax_s.plot(
        eixo_x, df["sucesso_suave"], linewidth=2, color="green",
        label=f"Taxa de sucesso - média móvel ({janela} ep.)"
    )
    ax_s.plot(
        eixo_x, df["sucesso_acumulado"], linewidth=1.5, linestyle="--", color="darkgreen", alpha=0.6,
        label="Taxa de sucesso acumulada"
    )
    ax_s.set_title(f"Taxa de Sucesso × {rotulo_x} - PPO no CARLA (Town01) - Execução {run_id}")
    ax_s.set_xlabel(rotulo_x)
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

    # Execução que caiu antes de gerar os gráficos: refaz tudo a partir do CSV que o Monitor já tinha gravado
    if APENAS_PLOTAR_EXECUCAO is not None:

        n = APENAS_PLOTAR_EXECUCAO
        plotar_resultados(
            str(DIR_LOGS / f"ppo_{n}.monitor.csv"),
            str(DIR_LOGS / f"grafico_ppo_{n}.png"),
            str(DIR_LOGS / f"grafico_sucesso_ppo_{n}.png"),
            str(DIR_LOGS / f"grafico_distancia_ppo_{n}.png"),
            n
        )
        return

    # Define o número desta execução para CSV, JSON, gráficos e checkpoints andarem juntos
    run_id, continuar_csv = definir_execucao()
    caminho_csv = str(DIR_LOGS / f"ppo_{run_id}.monitor.csv")
    caminho_grafico = str(DIR_LOGS / f"grafico_ppo_{run_id}.png")
    caminho_sucesso = str(DIR_LOGS / f"grafico_sucesso_ppo_{run_id}.png")
    caminho_distancia = str(DIR_LOGS / f"grafico_distancia_ppo_{run_id}.png")

    # Numa retomada da mesma execução, o ambiente usa os parâmetros com que ela começou (gravados no JSON)
    metadados = carregar_metadados(run_id) if continuar_csv else None

    if metadados is not None and "parametros_ambiente" in metadados:
        parametros = metadados["parametros_ambiente"]
        if parametros != parametros_ambiente():
            print("AVISO: o config_ppo.py mudou desde o início desta execução; a retomada usa os parâmetros originais dela.")
    else:
        parametros = parametros_ambiente()

    acao = "Continuando" if continuar_csv else "Iniciando"
    print(f"{acao} ambiente CARLA (PPO - Execução {run_id} | semente {SEMENTE})...")

    # modo_visual=False deixa a câmera do espectador e as caixas amarelas desligadas durante o treino
    env_carla = CarlaEnv(modo_visual=False, **parametros)
    env = env_carla
    modelo = None
    segmento = None
    status = "erro antes do treino começar"

    try:

        # Checagem de sanidade (melhor descobrir um erro de dimensão agora do que no meio de um treino longo)
        print("Validando compatibilidade do ambiente com o Gymnasium...")
        check_env(env_carla)
        print("Validação concluída! Ambiente estruturado corretamente.")

        episodios_antes = contar_episodios(caminho_csv) if continuar_csv else 0

        # O Monitor entra DEPOIS do check_env, senão os passos de teste iriam parar no CSV.
        # override_existing=False anexa ao CSV da execução que está sendo retomada
        env = Monitor(
            env_carla,
            filename=caminho_csv,
            info_keywords=COLUNAS_MONITOR,
            override_existing=not continuar_csv
        )

        if RETOMAR_DE is not None:

            # Continua de um checkpoint. Os hiperparâmetros vêm do arquivo salvo
            print(f"\nRetomando o modelo PPO de '{RETOMAR_DE}'...")
            modelo = PPO.load(str(RETOMAR_DE), env=env)
            modelo.set_random_seed(SEMENTE)

        else:

            # Criação do modelo PPO com política convolucional para imagens
            print("\nInstanciando modelo PPO...")
            modelo = PPO(policy="CnnPolicy", env=env, verbose=1, seed=SEMENTE, **HIPERPARAMETROS_PPO)

        passos_ja_feitos = modelo.num_timesteps

        # O contador do ambiente acompanha o do PPO (o check_env acima deu alguns passos de teste que não contam)
        env_carla.passos_globais = passos_ja_feitos

        # Metadados: criados no começo da execução e atualizados a cada retomada ("segmento" = cada learn())
        if metadados is None:
            metadados = {
                "run_id": run_id,
                "criado_em": agora(),
                "parametros_ambiente": parametros,
                "politica": "CnnPolicy",
                "hiperparametros_ppo": hiperparametros_do_modelo(modelo),
                "total_steps": TOTAL_STEPS,
                "freq_checkpoint": FREQ_CHECKPOINT,
                "segmentos": []
            }

            if RETOMAR_DE is not None:
                metadados["continua_execucao_antiga"] = RETOMAR_DE.name

        segmento = {
            "inicio": agora(),
            "retomado_de": RETOMAR_DE.name if RETOMAR_DE is not None else None,
            "semente": SEMENTE,
            "passo_inicial": int(passos_ja_feitos),
            "episodios_no_csv_antes": int(episodios_antes),
            "git": info_git(),
            "versoes": versoes(),
            "status": "em_andamento"
        }
        metadados.setdefault("segmentos", []).append(segmento)
        salvar_metadados(run_id, metadados)

        # Salva uma cópia de segurança automaticamente a cada FREQ_CHECKPOINT passos
        checkpoint_callback = CheckpointCallback(
            save_freq = FREQ_CHECKPOINT,
            save_path = str(DIR_CHECKPOINTS),
            name_prefix = f"modelo_ppo_{run_id}"
        )

        restantes = TOTAL_STEPS - passos_ja_feitos

        if restantes <= 0:

            print(f"\nO modelo já tem {passos_ja_feitos} passos, acima da meta de {TOTAL_STEPS}. Aumente TOTAL_STEPS para continuar.")

        else:

            # Numa retomada o contador de passos continua de onde parou (reset_num_timesteps=False),
            # e total_timesteps passa a significar "quantos passos a mais"
            print(f"\nIniciando treinamento por mais {restantes} passos (meta: {TOTAL_STEPS}). Pressione Ctrl+C para abortar")
            modelo.learn(
                total_timesteps=restantes,
                callback=checkpoint_callback,
                reset_num_timesteps=(RETOMAR_DE is None)
            )

        # Salva o resultado na pasta checkpoints/ppo da raiz
        caminho_modelo = str(DIR_CHECKPOINTS / f"modelo_ppo_{run_id}_final")
        modelo.save(caminho_modelo)
        segmento["modelo_salvo"] = f"modelo_ppo_{run_id}_final.zip"
        status = "concluido"
        print(f"\nModelo treinado e salvo com sucesso em '{caminho_modelo}.zip'")

    except KeyboardInterrupt:

        status = "interrompido_pelo_usuario"
        print("\nTreinamento interrompido manualmente pelo usuário.")
        salvar_progresso(modelo, run_id, segmento)

    except Exception as erro:

        # Qualquer outro erro (o mais comum: o CARLA caiu e a conexão deu timeout) também salva o modelo antes de sair,
        # senão perderia tudo desde o último checkpoint. O erro continua sendo mostrado no final (raise)
        status = f"erro: {type(erro).__name__}: {erro}"
        print(f"\nO treino parou por um erro ({type(erro).__name__}: {erro}).")
        salvar_progresso(modelo, run_id, segmento)
        raise

    finally:

        # O close fica protegido para uma queda do CARLA não impedir a geração dos gráficos
        print("\nLimpando atores e encerrando conexão com o CARLA...")
        try:

            env.close()

        except Exception as erro:

            print(f"Aviso ao encerrar o CARLA (seguindo para salvar gráficos): {erro}")

        # Fecha o registro deste trecho do treino no JSON
        if segmento is not None:
            segmento["fim"] = agora()
            segmento["status"] = status
            segmento["passo_final"] = int(modelo.num_timesteps) if modelo is not None else None
            salvar_metadados(run_id, metadados)
            print(f"Metadados da execução salvos em '{DIR_LOGS / f'ppo_{run_id}.json'}'")

        # Gera, salva e mostra os gráficos
        plotar_resultados(caminho_csv, caminho_grafico, caminho_sucesso, caminho_distancia, run_id)

if __name__ == '__main__':

    main()
