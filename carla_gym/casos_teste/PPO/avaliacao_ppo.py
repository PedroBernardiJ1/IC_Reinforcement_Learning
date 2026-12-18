from carla_env import CarlaEnv  # Importa a classe criada na mesma pasta
from config_ppo import DIR_LOGS, parametros_da_execucao

# Funções em comum entre a demonstração visual (avaliar_agente_PPO.py) e a avaliação em lote (avaliar_checkpoints_PPO.py)

# Condições de largada usadas na avaliação. O CARLA em modo síncrono é (praticamente) determinístico: repetir o mesmo
# episódio 5 vezes dá 5 vezes o mesmo resultado. O que informa alguma coisa é VARIAR a largada e o clima.
# "nominal" é exatamente o episódio do treino; as outras testam se a rede segue a pista ou só decorou o caminho
CENARIOS_AVALIACAO = [
    {"nome": "nominal"},
    {"nome": "lateral_esq_0.5m", "deslocamento_lateral": -0.5},
    {"nome": "lateral_dir_0.5m", "deslocamento_lateral": 0.5},
    {"nome": "yaw_esq_5graus", "desvio_yaw": -5.0},
    {"nome": "yaw_dir_5graus", "desvio_yaw": 5.0},
    {"nome": "chuva", "clima": "WetCloudyNoon"},
    {"nome": "por_do_sol", "clima": "ClearSunset"},
]

# Texto legível para cada código de término que o ambiente devolve
DESCRICOES_MOTIVO = {
    "sucesso": "OBJETIVO ATINGIDO!",
    "tempo_esgotado": "Limite de tempo atingido!",
    "colisao": "Encerrado por COLISÃO",
    "fora_da_faixa": "Encerrado por SAIR DA FAIXA/ROTA",
    "contramao": "Encerrado por CONTRAMÃO / DESALINHAMENTO",
    "estagnacao": "Encerrado por ESTAGNAÇÃO (carro quase parado)"
}

# Colunas de cada episódio avaliado (mesma ordem no CSV da avaliação em lote)
CAMPOS_EPISODIO = [
    "cenario", "sucesso", "motivo", "passos", "tempo_s", "distancia_percorrida_m", "checkpoints_alcancados",
    "dist_final_objetivo_m", "velocidade_media_kmh", "erro_lateral_medio_m", "erro_lateral_max_m",
    "variacao_volante_media", "recompensa_total"
]

def criar_ambiente(run_id, modo_visual, pasta_logs=DIR_LOGS):

    # Usa os parâmetros com que a execução foi treinada (JSON de metadados), não os do config, quando existirem.
    # pasta_logs: onde procurar o JSON (logs/ppo/treinos_antigos para os modelos antigos)
    parametros, origem = parametros_da_execucao(run_id, pasta_logs)
    print(f"Parâmetros do ambiente vindos de: {origem}")

    # desenhar_marcadores=False mantém a imagem da câmera igual à do treino
    return CarlaEnv(modo_visual=modo_visual, desenhar_marcadores=False, **parametros)

def modelo_compativel(modelo, env):

    # Barra modelos antigos (volante + acelerador, uma imagem só) antes de o predict estourar um erro de dimensão.
    # O SB3 guarda a imagem com os canais na frente, então o menor valor do shape é a quantidade de canais
    canais_modelo = min(modelo.observation_space.shape)
    canais_env = env.observation_space.shape[-1]

    if canais_modelo != canais_env or modelo.action_space.shape != env.action_space.shape:
        return False, (
            f"canais de imagem: {canais_modelo} no modelo x {canais_env} no ambiente | "
            f"ação: {modelo.action_space.shape} no modelo x {env.action_space.shape} no ambiente"
        )

    return True, ""

def rodar_episodio(modelo, env, cenario):

    # Um episódio com a política determinística (sem o ruído de exploração) na condição de largada pedida
    opcoes = {chave: valor for chave, valor in cenario.items() if chave != "nome"}
    obs, _ = env.reset(options=opcoes)

    terminou = False
    passos = 0
    recompensa_total = 0.0
    info = {}

    while not terminou:

        acao, _ = modelo.predict(obs, deterministic=True)
        obs, recompensa, terminated, truncated, info = env.step(acao)

        recompensa_total += recompensa
        passos += 1
        terminou = terminated or truncated

    return {
        "cenario": cenario["nome"],
        "sucesso": bool(info.get("is_success", False)),
        "motivo": info.get("motivo_termino", "desconhecido"),
        "passos": passos,
        "tempo_s": round(info.get("tempo_simulado_s", 0.0), 2),
        "distancia_percorrida_m": round(info.get("distancia_percorrida", 0.0), 2),
        "checkpoints_alcancados": info.get("checkpoints_alcancados", 0),
        "dist_final_objetivo_m": round(info.get("dist_objetivo", 0.0), 2),
        "velocidade_media_kmh": round(info.get("velocidade_media_kmh", 0.0), 2),
        "erro_lateral_medio_m": round(info.get("erro_lateral_medio_m", 0.0), 4),
        "erro_lateral_max_m": round(info.get("erro_lateral_max_m", 0.0), 4),
        "variacao_volante_media": round(info.get("variacao_volante_media", 0.0), 5),
        "recompensa_total": round(float(recompensa_total), 3)
    }
