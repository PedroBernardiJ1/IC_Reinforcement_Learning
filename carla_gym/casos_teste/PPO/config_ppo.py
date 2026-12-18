import json
import re
from pathlib import Path

# Configuração única do experimento PPO: o treino e as avaliações importam daqui, então um valor
# nunca fica diferente entre um script e outro

# Acha a raiz do repositório (carla_gym) sozinho, não importa de onde o script seja executado
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DIR_LOGS = RAIZ_PROJETO / "logs" / "ppo"
DIR_CHECKPOINTS = RAIZ_PROJETO / "checkpoints" / "ppo"

# Parâmetros compartilhados do experimento (manter idênticos aos do Q-Learning)
INDICE_SPAWN = 0
DISTANCIA_OBJETIVO = 120.0
RECOMPENSA_OBJETIVO = 500.0

# Parâmetros dos checkpoints intermediários da rota
INTERVALO_CHECKPOINT = 15.0
RECOMPENSA_CHECKPOINT = 15.0

# Parâmetros de controle e observação (o modelo treinado depende deles)
VELOCIDADE_ALVO_KMH = 20.0  # Velocidade que o controlador do ambiente tenta manter (a rede cuida só do volante)
REPETICAO_ACAO = 2          # Ticks do CARLA que cada decisão da rede dura (2 ticks = 0.1s)
N_FRAMES = 4                # Quantas imagens seguidas a rede enxerga (muda o tamanho da entrada da CNN)
ESCALA_RECOMPENSA = 0.1     # O ambiente multiplica toda recompensa por isso, para o critic não ser dominado pelos bônus grandes

def parametros_ambiente():

    # Argumentos do CarlaEnv que definem a tarefa (modo_visual e desenhar_marcadores ficam de fora: só mudam a visualização)
    return {
        "indice_spawn": INDICE_SPAWN,
        "distancia_objetivo": DISTANCIA_OBJETIVO,
        "recompensa_objetivo": RECOMPENSA_OBJETIVO,
        "intervalo_checkpoint": INTERVALO_CHECKPOINT,
        "recompensa_checkpoint": RECOMPENSA_CHECKPOINT,
        "velocidade_alvo_kmh": VELOCIDADE_ALVO_KMH,
        "repeticao_acao": REPETICAO_ACAO,
        "n_frames": N_FRAMES,
        "escala_recompensa": ESCALA_RECOMPENSA
    }

def caminho_metadados(run_id, pasta_logs=DIR_LOGS):

    return Path(pasta_logs) / f"ppo_{run_id}.json"

def pasta_logs_do_checkpoint(caminho):

    # Os registros de uma execução ficam na pasta de logs "espelho" da pasta do checkpoint:
    # checkpoints/ppo/modelo_ppo_8_final.zip -> logs/ppo | checkpoints/ppo/treinos_antigos/... -> logs/ppo/treinos_antigos.
    # Assim o modelo 8 antigo nunca é confundido com um modelo 8 novo (a numeração recomeçou)
    pasta = Path(caminho).resolve().parent

    try:
        return DIR_LOGS / pasta.relative_to(DIR_CHECKPOINTS.resolve())
    except ValueError:
        return DIR_LOGS  # Checkpoint fora de checkpoints/ppo: usa a pasta de logs padrão

def carregar_metadados(run_id, pasta_logs=DIR_LOGS):

    caminho = caminho_metadados(run_id, pasta_logs)

    if run_id is None or not caminho.exists():
        return None

    with open(caminho, encoding="utf-8") as arquivo:
        return json.load(arquivo)

def salvar_metadados(run_id, metadados):

    caminho = caminho_metadados(run_id)
    caminho.parent.mkdir(parents=True, exist_ok=True)

    with open(caminho, "w", encoding="utf-8") as arquivo:
        # default=str: valores que o JSON não conhece (ex.: classes em policy_kwargs) viram texto em vez de dar erro
        json.dump(metadados, arquivo, indent=2, ensure_ascii=False, default=str)

def run_id_do_checkpoint(caminho):

    # "modelo_ppo_7_125000_steps.zip" -> 7 | "modelo_ppo_7_final.zip" -> 7
    encontrado = re.match(r"modelo_ppo_(\d+)_", Path(caminho).name)
    return int(encontrado.group(1)) if encontrado else None

def parametros_da_execucao(run_id, pasta_logs=DIR_LOGS):

    # Prefere os parâmetros gravados no JSON da execução (é com eles que o modelo foi treinado).
    # Execuções antigas, sem JSON, usam os valores atuais deste arquivo
    metadados = carregar_metadados(run_id, pasta_logs)

    if metadados is not None and "parametros_ambiente" in metadados:
        return dict(metadados["parametros_ambiente"]), "metadados da execução"

    return parametros_ambiente(), "config_ppo.py (execução sem metadados: confira se bate com o treino)"
