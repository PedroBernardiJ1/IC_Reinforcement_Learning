import gymnasium as gym
from gymnasium import spaces
import carla
import numpy as np
import random
import queue
from collections import deque

class CarlaEnv(gym.Env):

    def __init__(
            self,
            indice_spawn=0,
            distancia_objetivo=120.0,
            recompensa_objetivo=500.0,
            raio_objetivo=5.0,
            intervalo_checkpoint=15.0,
            recompensa_checkpoint=15.0,
            raio_checkpoint=6.0,
            modo_visual=False,
            desenhar_marcadores=False,
            velocidade_alvo_kmh=20.0,
            repeticao_acao=2,
            n_frames=4,
            escala_recompensa=0.1
        ):

        super().__init__()

        self.indice_spawn = indice_spawn
        self.distancia_objetivo = distancia_objetivo
        self.recompensa_objetivo = recompensa_objetivo
        self.raio_objetivo = raio_objetivo
        self.intervalo_checkpoint = intervalo_checkpoint
        self.recompensa_checkpoint = recompensa_checkpoint
        self.raio_checkpoint = raio_checkpoint
        self.modo_visual = modo_visual                      # Liga a câmera do espectador (False no treino, True na avaliação)
        self.desenhar_marcadores = desenhar_marcadores      # Deixe False: as caixas de debug aparecem na câmera RGB e atrapalham a rede (domain shift)
        self.velocidade_alvo_kmh = velocidade_alvo_kmh      # A rede cuida só da direção; a velocidade fica com um controlador P
        self.repeticao_acao = max(1, int(repeticao_acao))   # Quantos ticks do CARLA cada decisão da rede dura (2 ticks = decide a cada 0.1s)
        self.n_frames = max(1, int(n_frames))               # Quantas imagens seguidas a rede enxerga (é o que dá noção de velocidade e de giro)
        self.escala_recompensa = escala_recompensa          # Encolhe todas as recompensas para o critic não ser dominado pelos bônus grandes

        # Conexão com o servidor CARLA (que já deve estar rodando no terminal)
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(60.0)   # Aumentado para aguentar o carregamento do mapa
        self.world = self.client.get_world()

        # Carrega o mapa (Town01) apenas se ainda não estiver ativo
        mapa_alvo = 'Town01'
        if mapa_alvo not in self.world.get_map().name:
            self.world = self.client.load_world(mapa_alvo)

        # --- DESCOMENTAR APENAS SE PRECISAR DE MAIS FPS (PRÉDIOS E ÁRVORES SERVEM DE REFERÊNCIA VISUAL PARA A CNN) ---

        # Desliga camadas pesadas do mapa para fluidez
        # self.world.unload_map_layer(carla.MapLayer.Buildings)
        # self.world.unload_map_layer(carla.MapLayer.Foliage)
        # self.world.unload_map_layer(carla.MapLayer.Props)
        # self.world.unload_map_layer(carla.MapLayer.ParkedVehicles)

        # -------------------------------------------------------------------------------------------------------------

        # Modo síncrono: o mundo só avança quando chamamos tick(), sempre em passos de 0.05s
        self.dt_sim = 0.05
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.dt_sim
        self.world.apply_settings(settings)

        # Tempo simulado que cada decisão da rede dura (usado para converter segundos em passos)
        self.dt_politica = self.dt_sim * self.repeticao_acao

        # --- Controle do carro ---

        self.steer_max = 0.5                # Fração do curso do volante que a rede pode usar (±0.5 já fecha a curva de 90° do T)
        self.fator_filtro_volante = 0.4     # Peso do comando novo no filtro do volante (menor = mais suave, porém mais lento)
        self.ganho_velocidade = 0.1         # Ganho do controlador P: acelerador = ganho * (velocidade alvo - velocidade atual)
        self.throttle_max = 0.7             # Teto do acelerador, para a arrancada não ser brusca

        # --- Recompensa (valores crus: o step multiplica tudo por escala_recompensa no final) ---

        self.peso_progresso = 1.0   # Por metro avançado ao longo da rota
        self.custo_tempo = 0.8      # Por segundo. Veio da época em que a rede controlava o acelerador (impedia rastejar); com o controlador P é quase uma constante por passo
        self.peso_lateral = 1.0     # Por segundo, cresce com o quadrado do afastamento do eixo da faixa
        self.peso_volante = 0.5     # Por unidade de variação do volante entre dois passos (é o que corta o zigue-zague)

        # Todas as formas de falhar custam parecido, para não existir "morte mais barata"
        self.pen_colisao = -30.0
        self.pen_fora_faixa = -20.0
        self.pen_contramao = -20.0
        self.pen_estagnacao = -20.0

        # --- Controle anti-cheat (saída de faixa, contramão e estagnação) ---

        self.max_lane_dist = 2.0                                        # Limite lateral na reta (impede subir na calçada/poste antes de encerrar)
        self.max_lane_dist_juncao = 3.5                                 # Limite lateral dentro do cruzamento, com folga para contornar a curva de 90°
        self.rampa_limite_faixa = 8.0                                   # Metros que o limite leva para ir de um valor ao outro (sem degrau na saída da curva)
        self.limite_alinhamento = -0.35                                 # Abaixo disso o carro está praticamente de frente para a contramão
        self.max_stagnation_steps = int(2.5 / self.dt_politica)         # 2.5s quase parado encerra o episódio
        self.max_wrong_way_steps = max(1, int(0.5 / self.dt_politica))  # 0.5s desalinhado encerra (tolera ajuste rápido saindo da curva)

        # Guarda as referências do mundo uma vez só, para não pedir ao servidor a cada step
        self.map = self.world.get_map()
        self.blueprint_library = self.world.get_blueprint_library()
        self.spawn_points = self.map.get_spawn_points()
        self.spectator = self.world.get_spectator()

        # Origem, checkpoints, rota e objetivo fixos: o caminho é sempre o mesmo e igual ao do Q-Learning
        self.spawn_fixo = self.spawn_points[self.indice_spawn]
        self.origem_location = self.spawn_fixo.location
        self.destino_location, self.checkpoints, self.rota_waypoints = self._calcular_rota_e_objetivo(
            self.origem_location, self.distancia_objetivo
        )

        # Versão fina da rota (a cada 0.5 m) usada para medir erro lateral e progresso
        self._construir_referencia_densa()

        print(
            f"[PPO] Origem fixa: ({self.origem_location.x:.1f}, {self.origem_location.y:.1f}) | "
            f"Destino fixo: ({self.destino_location.x:.1f}, {self.destino_location.y:.1f}) | "
            f"Checkpoints: {len(self.checkpoints)} (+{self.recompensa_checkpoint:.1f} cada) | "
            f"Recompensa alvo: +{self.recompensa_objetivo:.1f} | "
            f"Modo visual: {self.modo_visual} | Marcadores 3D: {self.desenhar_marcadores}"
        )

        print(
            f"[PPO] Velocidade alvo: {self.velocidade_alvo_kmh:.0f} km/h | "
            f"Decisão a cada {self.dt_politica:.2f}s ({self.repeticao_acao} ticks) | "
            f"Frames empilhados: {self.n_frames} | Escala da recompensa: {self.escala_recompensa}"
        )

        # Só desenha caixas/textos 3D se pedirem (lembre de reiniciar o CARLA para limpar desenhos antigos)
        if self.desenhar_marcadores:
            self._desenhar_rota_e_objetivo()

        # Traffic Manager: só dirige carros se o _gerar_trafego for descomentado no reset (hoje o tráfego está desligado)
        self.tm = self.client.get_trafficmanager(8000)
        self.tm.set_synchronous_mode(True)

        self.npc_list = [] # Guarda os veículos de tráfego (NPCs)

        # Espaços do Gymnasium
        # Ação contínua com um único valor: o volante (-1 a 1). Acelerador e freio não são mais decisão da rede
        self.action_space = spaces.Box(
            low = np.array([-1.0], dtype=np.float32),
            high = np.array([1.0], dtype=np.float32),
            dtype = np.float32
        )

        # Imagem 84x84 RGB, com os últimos n_frames empilhados no eixo dos canais (3 canais por frame)
        self.observation_space = spaces.Box(
            low = 0, high = 255, shape = (84, 84, 3 * self.n_frames), dtype = np.uint8
        )

        self.vehicle = None
        self.sensor_list = []
        self.image_queue = queue.Queue()
        self.collision_history = []
        self.frames = deque(maxlen=self.n_frames)

        # Limite de tempo por episódio, para o carro não rodar infinitamente se ficar travado
        self.tempo_max_episodio = 50.0 # Segundos simulados
        self.max_steps = int(self.tempo_max_episodio / self.dt_politica)
        self.current_step = 0

        # Progresso nos checkpoints e métricas de deslocamento do episódio
        self.checkpoint_atual = 0
        self.distancia_percorrida = 0.0
        self.ultima_posicao = None
        self.soma_velocidade = 0.0

        # Posição do carro na rota (índice da referência e distância percorrida sobre ela)
        self.idx_rota = 0
        self.s_anterior = 0.0

        # Estado do volante e contadores de passos seguidos
        self.steer_anterior = 0.0
        self.stagnation_steps = 0   # Passos seguidos com o carro quase parado
        self.wrong_way_steps = 0    # Passos seguidos desalinhado (evita encerrar por 1 passo abrindo a curva)

        # Métricas de qualidade da direção no episódio (só medem, não entram na recompensa)
        self.soma_erro_lateral = 0.0
        self.erro_lateral_max = 0.0
        self.n_medicoes_laterais = 0
        self.soma_variacao_volante = 0.0

        # Contador de passos de toda a vida do treino (o script de treino o acerta para o num_timesteps do PPO,
        # e ele vai para o CSV do Monitor: é o que permite emendar a curva de um treino retomado)
        self.passos_globais = 0

        # Quanto tempo esperar a imagem da câmera antes de concluir que o servidor travou (sem isso o treino congela)
        self.timeout_sensor = 10.0

        # Clima que o servidor tinha ao abrir o ambiente: a avaliação pode trocar o clima, e ele é devolvido no close(),
        # senão o próximo treino rodaria com a chuva que sobrou da avaliação
        self.clima_inicial = self.world.get_weather()
        self.clima_alterado = False

    def _calcular_rota_e_objetivo(self, origem_loc, distancia_alvo):

        # Anda pela pista a partir da origem sempre pelo mesmo caminho (igual ao Q-Learning)
        wp = self.map.get_waypoint(
            origem_loc, project_to_road=True, lane_type=carla.LaneType.Driving
        )

        # Guarda todos os waypoints da missão, inclusive a curva do "T"
        rota_waypoints = [wp]
        distancia_acumulada = 0.0

        # Passo de 2 m mantido: com outro passo a rota deixaria de ser a mesma do Q-Learning
        passo = 2.0

        checkpoints = []
        proxima_marca = self.intervalo_checkpoint
        limite_ultimo_cp = distancia_alvo - (self.intervalo_checkpoint * 0.5)

        while distancia_acumulada < distancia_alvo:

            proximos = wp.next(passo)
            if not proximos:
                break

            # Nas bifurcações, ordena por coordenada para escolher sempre o mesmo ramo
            proximos.sort(
                key=lambda w: (round(w.transform.location.x, 2), round(w.transform.location.y, 2))
            )
            proximo_wp = proximos[0]
            distancia_acumulada += wp.transform.location.distance(proximo_wp.transform.location)
            wp = proximo_wp
            rota_waypoints.append(wp)

            # Marca um checkpoint a cada intervalo, sem encostar no destino final
            if distancia_acumulada >= proxima_marca and distancia_acumulada < limite_ultimo_cp:
                checkpoints.append(wp.transform.location)
                proxima_marca += self.intervalo_checkpoint

        return wp.transform.location, checkpoints, rota_waypoints

    def _construir_referencia_densa(self):

        # Um waypoint a cada 2 m é grosso demais para medir erro lateral e progresso sem "degraus".
        # Aqui a rota é interpolada a cada 0.5 m (posição e direção) e guardada em arrays do numpy.
        espacamento = 0.5

        posicoes = []
        direcoes = []
        em_juncao = []

        for atual, proximo in zip(self.rota_waypoints[:-1], self.rota_waypoints[1:]):

            p0 = atual.transform.location
            p1 = proximo.transform.location
            f0 = atual.transform.get_forward_vector()
            f1 = proximo.transform.get_forward_vector()

            n_pontos = max(1, int(round(p0.distance(p1) / espacamento)))

            for k in range(n_pontos):

                t = k / n_pontos
                posicoes.append((p0.x + t * (p1.x - p0.x), p0.y + t * (p1.y - p0.y)))
                direcoes.append((f0.x + t * (f1.x - f0.x), f0.y + t * (f1.y - f0.y)))
                em_juncao.append(bool(atual.is_junction or proximo.is_junction))

        # O último waypoint fecha a lista
        ultimo = self.rota_waypoints[-1]
        loc_ultimo = ultimo.transform.location
        fwd_ultimo = ultimo.transform.get_forward_vector()
        posicoes.append((loc_ultimo.x, loc_ultimo.y))
        direcoes.append((fwd_ultimo.x, fwd_ultimo.y))
        em_juncao.append(bool(ultimo.is_junction))

        self.ref_pos = np.array(posicoes, dtype=np.float64)

        # Direção da pista em cada ponto, normalizada no plano 2D
        self.ref_dir = np.array(direcoes, dtype=np.float64)
        self.ref_dir /= np.linalg.norm(self.ref_dir, axis=1, keepdims=True) + 1e-6

        # Distância acumulada (em metros) ao longo da rota: é a "régua" do progresso
        trechos = np.linalg.norm(np.diff(self.ref_pos, axis=0), axis=1)
        self.ref_s = np.concatenate([[0.0], np.cumsum(trechos)])

        # Limite lateral de cada ponto: apertado na reta, folgado no cruzamento e com uma rampa entre os dois.
        # Antes o limite caía de 3.5 m para 2.0 m de um waypoint para o outro, e quem saía largo da curva
        # era encerrado no mesmo instante. Com a rampa o carro tem alguns metros para voltar ao centro.
        em_juncao = np.array(em_juncao, dtype=bool)
        fator_juncao = np.zeros(len(self.ref_s))

        if em_juncao.any():

            s_juncao = self.ref_s[em_juncao]
            dist_juncao = np.min(np.abs(self.ref_s[:, None] - s_juncao[None, :]), axis=1)
            fator_juncao = np.clip(1.0 - dist_juncao / self.rampa_limite_faixa, 0.0, 1.0)

        self.ref_limite = self.max_lane_dist + (self.max_lane_dist_juncao - self.max_lane_dist) * fator_juncao

    def _localizar_na_rota(self, loc):

        # Procura o ponto da rota mais próximo só numa janela em volta do último índice (10 m para trás e 40 m para frente).
        # Assim a busca nunca "pula" para outro trecho da rota que passe perto (como no cruzamento).
        ini = max(0, self.idx_rota - 20)
        fim = min(len(self.ref_pos), self.idx_rota + 80)

        dx = self.ref_pos[ini:fim, 0] - loc.x
        dy = self.ref_pos[ini:fim, 1] - loc.y
        idx = ini + int(np.argmin(dx * dx + dy * dy))
        self.idx_rota = idx

        # Vetor do ponto da rota até o carro, separado em lateral (para o lado) e longitudinal (ao longo da pista).
        # O lateral sai sem sinal: diz o quanto o carro está fora do eixo, mas não para qual lado
        tx, ty = self.ref_dir[idx]
        ex = loc.x - self.ref_pos[idx, 0]
        ey = loc.y - self.ref_pos[idx, 1]

        lateral = float(abs(tx * ey - ty * ex))
        longitudinal = float(tx * ex + ty * ey)

        # Distância percorrida sobre a rota, contínua (soma a sobra entre dois pontos da referência)
        s = float(self.ref_s[idx] + longitudinal)

        return idx, lateral, s

    def _desenhar_rota_e_objetivo(self):

        # life_time curto (60s) para as marcações antigas não ficarem presas no servidor entre testes
        tempo_vida = 60.0

        # Checkpoints intermediários em amarelo no asfalto
        for idx, cp_loc in enumerate(self.checkpoints, start=1):

            box_cp = carla.BoundingBox(
                carla.Location(x=cp_loc.x, y=cp_loc.y, z=cp_loc.z + 0.5),
                carla.Vector3D(1.5, 1.5, 0.5)
            )
            self.world.debug.draw_box(
                box_cp, carla.Rotation(), thickness=0.12,
                color=carla.Color(255, 220, 0), life_time=tempo_vida
            )
            self.world.debug.draw_string(
                carla.Location(x=cp_loc.x, y=cp_loc.y, z=cp_loc.z + 2.5),
                f"CP {idx}", draw_shadow=True,
                color=carla.Color(255, 220, 0), life_time=tempo_vida
            )

        # Destino final em verde
        loc = self.destino_location
        box_dest = carla.BoundingBox(
            carla.Location(x=loc.x, y=loc.y, z=loc.z + 1.5),
            carla.Vector3D(2.5, 2.5, 1.5)
        )
        self.world.debug.draw_box(
            box_dest, carla.Rotation(), thickness=0.25,
            color=carla.Color(0, 255, 0), life_time=tempo_vida
        )
        self.world.debug.draw_string(
            carla.Location(x=loc.x, y=loc.y, z=loc.z + 4.0),
            "DESTINO", draw_shadow=True,
            color=carla.Color(0, 255, 0), life_time=tempo_vida
        )

    def reset(self, seed=None, options=None):

        # options (opcional, usado só na avaliação) aceita:
        #   "deslocamento_lateral": metros para a direita (+) ou esquerda (-) do spawn fixo
        #   "desvio_yaw": graus somados à direção do carro na largada (+ aponta para a direita)
        #   "clima": nome de um preset de carla.WeatherParameters (ex.: "WetCloudyNoon", "ClearSunset")
        # Sem options o episódio é idêntico ao do treino
        super().reset(seed=seed)
        options = options or {}

        # O clima vem primeiro: um nome errado dá erro antes de o carro atual ser destruído
        self._aplicar_clima(options.get("clima"))

        self.current_step = 0
        self.stagnation_steps = 0
        self.wrong_way_steps = 0
        self.checkpoint_atual = 0
        self.distancia_percorrida = 0.0
        self.soma_velocidade = 0.0
        self.steer_anterior = 0.0
        self.idx_rota = 0
        self.soma_erro_lateral = 0.0
        self.erro_lateral_max = 0.0
        self.n_medicoes_laterais = 0
        self.soma_variacao_volante = 0.0
        self._limpar_atores()
        self.collision_history.clear()

        # Spawn do veículo (Tesla Model 3 como base)
        vehicle_bp = self.blueprint_library.filter('model3')[0]

        # -------------------------------------- ESCOLHA UMA DAS DUAS OPÇÕES A SEGUIR --------------------------------------

        # 1 - Spawn Fixo - Sempre no mesmo ponto (padronizado com o Q-Learning), com perturbação opcional da avaliação
        spawn_point = self._ponto_de_partida(
            options.get("deslocamento_lateral", 0.0), options.get("desvio_yaw", 0.0)
        )

        # 2 - Spawn Aleatório - Usar depois que aprender a andar reto (evita overfitting).
        # Atenção: a rota de referência é calculada a partir do spawn fixo, então aqui também seria preciso recalculá-la
        # (e o _localizar_na_rota assume que o carro começa no início dessa rota)
        # spawn_point = random.choice(self.spawn_points)

        # -----------------------------------------------------------------------------------------------------------------

        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)

        # --- DESCOMENTAR APENAS QUANDO QUISER ADICIONAR TRÁFEGO (MANTIDO OFF PARA PARIDADE COM Q-LEARNING E MAIOR FPS) ---

        # self._gerar_trafego(quantidade_veiculos=15)

        # -----------------------------------------------------------------------------------------------------------------

        self._configurar_camera()
        self._configurar_sensor_colisao()

        # Já posiciona a câmera do espectador no primeiro frame
        if self.modo_visual:
            self._atualizar_espectador()

        # Dois ticks para a suspensão assentar; o frame do primeiro é descartado
        _ = self._obter_imagem(self.world.tick())
        frame = self._obter_imagem(self.world.tick())

        # Sem histórico no começo: o primeiro frame preenche todas as posições da pilha
        self.frames.clear()
        for _ in range(self.n_frames):
            self.frames.append(frame)

        observation = np.concatenate(self.frames, axis=-1)

        # Posição inicial do carro e o ponto de partida do progresso na rota
        loc_inicial = self.vehicle.get_transform().location
        self.ultima_posicao = loc_inicial
        _, _, self.s_anterior = self._localizar_na_rota(loc_inicial)

        # Gymnasium espera (observação, dicionário de info)
        return observation, {}

    def step(self, action):

        self.current_step += 1
        self.passos_globais += 1

        # Direção: a rede manda um valor em [-1, 1], mas só usamos metade do curso do volante.
        # Depois um filtro mistura com o volante do passo anterior, o que tira o tremor da exploração aleatória.
        steer_cmd = self.steer_max * float(np.clip(action[0], -1.0, 1.0))
        steer = (1.0 - self.fator_filtro_volante) * self.steer_anterior + self.fator_filtro_volante * steer_cmd
        variacao_volante = abs(steer - self.steer_anterior)
        self.steer_anterior = steer
        self.soma_variacao_volante += variacao_volante

        # Velocidade: controlador P simples em torno da velocidade alvo.
        # Sem freio, porque a Town01 é plana e soltar o acelerador já basta.
        v_kmh = 3.6 * self.vehicle.get_velocity().length()
        throttle = float(np.clip(
            self.ganho_velocidade * (self.velocidade_alvo_kmh - v_kmh), 0.0, self.throttle_max
        ))

        control = carla.VehicleControl(throttle=throttle, steer=steer, brake=0.0)
        self.vehicle.apply_control(control)

        # O mesmo comando vale por repeticao_acao ticks. A câmera manda uma imagem por tick, e cada uma é retirada da fila na hora
        for _ in range(self.repeticao_acao):

            imagem = self._esperar_imagem(self.world.tick())

            # A câmera do servidor só acompanha o carro no modo visual (economiza CPU durante o treino)
            if self.modo_visual:
                self._atualizar_espectador()

            # Se bateu no meio da repetição, não adianta simular o resto
            if len(self.collision_history) > 0:
                break

        # Só o frame do último tick vai para a rede (empilhado com os anteriores)
        observation = self._empilhar_frame(self._converter_imagem(imagem))

        reward, terminated, sucesso, dist_objetivo, motivo_termino = self._calcular_recompensa(variacao_volante)
        reward = float(reward * self.escala_recompensa)

        # Limite de tempo do episódio (só trunca se não terminou antes)
        truncated = (self.current_step >= self.max_steps) and (not terminated)
        if truncated:
            motivo_termino = "tempo_esgotado"

        # Informações extras registradas pelo Monitor (usadas nos gráficos e no diagnóstico da avaliação)
        info = {
            "is_success": bool(sucesso),
            "dist_objetivo": float(dist_objetivo),
            "checkpoints_alcancados": int(self.checkpoint_atual),
            "distancia_percorrida": float(self.distancia_percorrida),
            "velocidade_media_kmh": float(self.soma_velocidade / max(1, self.current_step)),
            "motivo_termino": motivo_termino,
            "erro_lateral_medio_m": float(self.soma_erro_lateral / max(1, self.n_medicoes_laterais)),
            "erro_lateral_max_m": float(self.erro_lateral_max),
            "variacao_volante_media": float(self.soma_variacao_volante / max(1, self.current_step)),
            "tempo_simulado_s": float(self.current_step * self.dt_politica),
            "passo_global": int(self.passos_globais)
        }

        return observation, reward, terminated, truncated, info

    def _ponto_de_partida(self, deslocamento_lateral=0.0, desvio_yaw=0.0):

        # Sem perturbação: exatamente o spawn fixo de sempre
        if deslocamento_lateral == 0.0 and desvio_yaw == 0.0:
            return self.spawn_fixo

        # Desloca a largada para o lado (vetor "direita" do próprio spawn) e gira o carro um pouco.
        # Serve para testar se a rede segue a pista ou só repete o caminho que decorou
        base = self.spawn_fixo
        direita = base.get_right_vector()

        local = carla.Location(
            x=base.location.x + direita.x * float(deslocamento_lateral),
            y=base.location.y + direita.y * float(deslocamento_lateral),
            z=base.location.z
        )
        rotacao = carla.Rotation(
            pitch=base.rotation.pitch,
            yaw=base.rotation.yaw + float(desvio_yaw),
            roll=base.rotation.roll
        )

        return carla.Transform(local, rotacao)

    def _aplicar_clima(self, nome_clima=None):

        if nome_clima:

            if not hasattr(carla.WeatherParameters, nome_clima):
                raise ValueError(f"Clima '{nome_clima}' não existe em carla.WeatherParameters")

            self.world.set_weather(getattr(carla.WeatherParameters, nome_clima))
            self.clima_alterado = True

        elif self.clima_alterado:

            # Episódio sem clima pedido depois de um com clima trocado: volta ao clima original
            self.world.set_weather(self.clima_inicial)
            self.clima_alterado = False

    def _configurar_camera(self):

        camera_bp = self.blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', '84')
        camera_bp.set_attribute('image_size_y', '84')

        # Inclinada um pouco para baixo: o asfalto perto do carro (faixa, meio-fio) ocupa mais pixels
        # dos 84x84 e é isso que a rede precisa ver para se manter centralizada
        camera_transform = carla.Transform(
            carla.Location(x=1.5, z=2.4),
            carla.Rotation(pitch=-15.0)
        )

        camera = self.world.spawn_actor(camera_bp, camera_transform, attach_to=self.vehicle)
        camera.listen(lambda image: self.image_queue.put(image))
        self.sensor_list.append(camera)

    def _configurar_sensor_colisao(self):

        col_bp = self.blueprint_library.find('sensor.other.collision')
        col_sensor = self.world.spawn_actor(col_bp, carla.Transform(), attach_to=self.vehicle)
        col_sensor.listen(lambda event: self.collision_history.append(event))
        self.sensor_list.append(col_sensor)

    def _converter_imagem(self, image):

        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))

        # O CARLA entrega BGRA. Sem o alfa sobra BGR, o que não faz diferença para a CNN desde que a ordem seja sempre a mesma
        array = array[:, :, :3].copy()

        return array

    def _esperar_imagem(self, frame):

        # Espera a imagem do frame que o world.tick() acabou de simular.
        # - timeout: se a câmera parar de mandar imagens (servidor travado ou caído), vira um erro em vez de congelar
        # - número do frame: uma imagem atrasada que sobrou na fila é jogada fora, em vez de ir para a rede no lugar da atual
        while True:

            try:
                imagem = self.image_queue.get(timeout=self.timeout_sensor)
            except queue.Empty:
                raise RuntimeError(
                    f"A câmera não entregou o frame {frame} em {self.timeout_sensor:g}s "
                    f"(o servidor CARLA caiu ou travou?)"
                ) from None

            if imagem.frame >= frame:
                return imagem

    def _obter_imagem(self, frame):

        return self._converter_imagem(self._esperar_imagem(frame))

    def _empilhar_frame(self, frame):

        # O frame mais antigo sai sozinho (deque com maxlen) e as imagens são coladas no eixo dos canais
        self.frames.append(frame)

        return np.concatenate(self.frames, axis=-1)

    def _calcular_recompensa(self, variacao_volante):

        # Posição, orientação e velocidade do carro neste instante
        transform = self.vehicle.get_transform()
        loc = transform.location
        veh_fwd = transform.get_forward_vector()
        vel = self.vehicle.get_velocity()
        v_kmh = 3.6 * vel.length()
        self.soma_velocidade += v_kmh

        # Distância real percorrida no plano 2D (soma antes de qualquer condição de parada)
        if self.ultima_posicao is not None:
            deslocamento = float(
                np.hypot(loc.x - self.ultima_posicao.x, loc.y - self.ultima_posicao.y)
            )
            self.distancia_percorrida += deslocamento

        self.ultima_posicao = loc

        # Distância 2D até o ponto objetivo fixo
        dist_objetivo = float(
            np.hypot(loc.x - self.destino_location.x, loc.y - self.destino_location.y)
        )

        # Colisão: encerra na hora com punição severa
        if len(self.collision_history) > 0:
            return self.pen_colisao, True, False, dist_objetivo, "colisao"

        # Chegou ao objetivo: encerra com a recompensa máxima e marca sucesso
        if dist_objetivo <= self.raio_objetivo:
            return float(self.recompensa_objetivo), True, True, dist_objetivo, "sucesso"

        # Onde o carro está na rota: erro lateral, distância percorrida sobre ela e limite de faixa daquele trecho
        idx, dist_center, s_atual = self._localizar_na_rota(loc)
        limite_faixa = float(self.ref_limite[idx])

        # Métrica de centralização do episódio (medida antes das condições de parada, para contar também a saída de faixa)
        self.soma_erro_lateral += dist_center
        self.erro_lateral_max = max(self.erro_lateral_max, dist_center)
        self.n_medicoes_laterais += 1

        # Alinhamento entre o carro e a direção da pista (produto escalar 2D entre -1 e 1)
        tx, ty = self.ref_dir[idx]
        veh_norm = np.hypot(veh_fwd.x, veh_fwd.y) + 1e-6
        alignment = float((veh_fwd.x * tx + veh_fwd.y * ty) / veh_norm)

        # Saiu da faixa ou chegou perto demais do meio-fio/poste
        if dist_center > limite_faixa:
            return self.pen_fora_faixa, True, False, dist_objetivo, "fora_da_faixa"

        # Contramão só conta se durar alguns passos seguidos (tolera ajuste rápido saindo da curva)
        if alignment < self.limite_alinhamento:

            self.wrong_way_steps += 1

            if self.wrong_way_steps >= self.max_wrong_way_steps:
                return self.pen_contramao, True, False, dist_objetivo, "contramao"

        else:
            self.wrong_way_steps = 0

        # Estagnação usa a velocidade real do carro (a projetada na pista zera em curva fechada, mesmo com ele andando).
        # Com o controlador P cuidando da velocidade, isso quase nunca acontece: fica como proteção
        if v_kmh < 1.5:

            self.stagnation_steps += 1

            if self.stagnation_steps >= self.max_stagnation_steps:
                return self.pen_estagnacao, True, False, dist_objetivo, "estagnacao"

        else:
            self.stagnation_steps = 0

        # Fator de centralização (1.0 no eixo da faixa até 0.0 no limite daquele trecho)
        centering_factor = max(0.0, 1.0 - (dist_center / limite_faixa))

        # Progresso em metros ao longo da própria rota. Medido assim, cortar a curva não rende nada,
        # coisa que a distância em linha reta até o checkpoint acabava premiando
        progresso = float(np.clip(s_atual - self.s_anterior, -2.0, 2.0))
        self.s_anterior = s_atual

        if progresso > 0.0:
            recompensa_progresso = self.peso_progresso * progresso * centering_factor # Avançar torto, perto da calçada, quase não pontua
        else:
            recompensa_progresso = self.peso_progresso * progresso # Recuar continua punindo por inteiro

        # Checkpoint intermediário: precisa ser pego em ordem e só vale uma vez por episódio
        bonus_checkpoint = 0.0
        if self.checkpoint_atual < len(self.checkpoints):

            cp = self.checkpoints[self.checkpoint_atual]
            if np.hypot(loc.x - cp.x, loc.y - cp.y) <= self.raio_checkpoint:

                self.checkpoint_atual += 1
                bonus_checkpoint = float(self.recompensa_checkpoint)

        # Custos de tempo e de afastamento lateral, proporcionais à duração do passo para não mudarem se a repetição de ação mudar
        custo_tempo = self.custo_tempo * self.dt_politica
        penalidade_lateral = self.peso_lateral * self.dt_politica * (dist_center / limite_faixa) ** 2

        # Pune a mudança de volante, não o volante em si: assim fazer curva sai de graça, mas balançar o volante custa
        penalidade_volante = self.peso_volante * variacao_volante

        reward = (
            recompensa_progresso
            + bonus_checkpoint
            - custo_tempo
            - penalidade_lateral
            - penalidade_volante
        )

        return float(reward), False, False, dist_objetivo, "em_andamento"

    def _atualizar_espectador(self):

        transform = self.vehicle.get_transform()

        # Posição 5 metros atrás e 2.5 metros acima da base do carro
        nova_posicao = transform.location + carla.Location(z=2.5) - transform.get_forward_vector() * 5.0

        # Coloca a câmera do servidor para acompanhar o carro
        self.spectator.set_transform(carla.Transform(nova_posicao, transform.rotation))

    def _gerar_trafego(self, quantidade_veiculos=15):

        # Fica longe da origem e do destino fixos para não bloquear a largada nem a chegada
        pontos_spawn = [
            sp for sp in self.spawn_points
            if sp.location.distance(self.origem_location) > 10.0
            and sp.location.distance(self.destino_location) > 10.0
        ]
        random.shuffle(pontos_spawn)

        # Todos os modelos de carros, caminhões e motos disponíveis
        blueprints_veiculos = self.blueprint_library.filter('vehicle.*')

        # Tenta criar a quantidade desejada de carros espalhados pelo mapa
        for i in range(min(quantidade_veiculos, len(pontos_spawn))):

            bp = random.choice(blueprints_veiculos)

            # try_spawn_actor não quebra o código se o ponto estiver ocupado
            npc = self.world.try_spawn_actor(bp, pontos_spawn[i])

            if npc is not None:

                # Entrega a direção do carro para o Traffic Manager
                npc.set_autopilot(True, self.tm.get_port())
                self.npc_list.append(npc)

    def _limpar_atores(self):

        # Para o stream dos sensores antes de destruí-los
        for sensor in self.sensor_list:

            if sensor.is_alive:

                sensor.stop()
                sensor.destroy()

        # Remove os veículos de tráfego (NPCs)
        for npc in self.npc_list:

            if npc.is_alive:
                npc.destroy()

        self.npc_list.clear()

        # Remove o carro
        if self.vehicle and self.vehicle.is_alive:
            self.vehicle.destroy()

        self.vehicle = None
        self.sensor_list.clear()

        # Esvazia a fila de imagens que sobrou do episódio anterior
        while not self.image_queue.empty():
            self.image_queue.get()

    def close(self):

        self._limpar_atores()

        # Devolve ao servidor o clima que ele tinha quando o ambiente foi aberto
        if self.clima_alterado:
            self.world.set_weather(self.clima_inicial)
            self.clima_alterado = False

        settings = self.world.get_settings()
        settings.synchronous_mode = False
        self.world.apply_settings(settings)
        self.tm.set_synchronous_mode(False)
