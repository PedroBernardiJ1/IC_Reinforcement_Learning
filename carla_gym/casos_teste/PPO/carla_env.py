import gymnasium as gym
from gymnasium import spaces
import carla
import numpy as np
import random
import queue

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
            desenhar_marcadores=False
        ):

        super().__init__()

        self.indice_spawn = indice_spawn
        self.distancia_objetivo = distancia_objetivo
        self.recompensa_objetivo = recompensa_objetivo
        self.raio_objetivo = raio_objetivo
        self.intervalo_checkpoint = intervalo_checkpoint
        self.recompensa_checkpoint = recompensa_checkpoint
        self.raio_checkpoint = raio_checkpoint
        self.modo_visual = modo_visual                 # Controla a câmera do espectador (False no treino, True na avaliação)
        self.desenhar_marcadores = desenhar_marcadores # Mantido False por padrão: caixas debug entram na câmera RGB e causam domain shift
        
        # Conexão com o servidor CARLA (que já deve estar rodando no terminal)
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(60.0) # Aumentado para aguentar o carregamento do mapa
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
        
        # Ativação do Modo Síncrono
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        self.world.apply_settings(settings)

        # Cache de referências do mundo (evita chamadas repetidas e travamentos por step)
        self.map = self.world.get_map()
        self.blueprint_library = self.world.get_blueprint_library()
        self.spawn_points = self.map.get_spawn_points()
        self.spectator = self.world.get_spectator()

        # Origem, checkpoints intermediários, waypoints da rota e objetivo fixos (mesma rota determinística do Q-Learning)
        self.spawn_fixo = self.spawn_points[self.indice_spawn]
        self.origem_location = self.spawn_fixo.location
        self.destino_location, self.checkpoints, self.rota_waypoints = self._calcular_rota_e_objetivo(
            self.origem_location, self.distancia_objetivo
        )

        print(
            f"[PPO] Origem fixa: ({self.origem_location.x:.1f}, {self.origem_location.y:.1f}) | "
            f"Destino fixo: ({self.destino_location.x:.1f}, {self.destino_location.y:.1f}) | "
            f"Checkpoints: {len(self.checkpoints)} (+{self.recompensa_checkpoint:.1f} cada) | "
            f"Recompensa alvo: +{self.recompensa_objetivo:.1f} | "
            f"Modo visual: {self.modo_visual} | Marcadores 3D: {self.desenhar_marcadores}"
        )

        # Só desenha caixas/textos 3D se explicitamente solicitado (lembre de reiniciar o CARLA para limpar desenhos antigos)
        if self.desenhar_marcadores:
            self._desenhar_rota_e_objetivo()

        # Gera Tráfego
        self.tm = self.client.get_trafficmanager(8000)
        self.tm.set_synchronous_mode(True)
        
        self.npc_list = [] # Guarda os veículos aleatórios
        
        # Espaços do Gymnasium
        # Ação Contínua [Volante (-1 a 1), Aceleração/Frenagem (-1 a 1)]
        self.action_space = spaces.Box(
            low = np.array([-1.0, -1.0], dtype=np.float32),
            high = np.array([1.0, 1.0], dtype=np.float32),
            dtype = np.float32
        )
        
        # Matriz 3D da Imagem (84x84 pixels, 3 canais de cor RGB)
        self.observation_space = spaces.Box(low=0, high=255, shape=(84, 84, 3), dtype = np.uint8)
        
        self.vehicle = None
        self.sensor_list = []
        self.image_queue = queue.Queue()
        self.collision_history = []
        
        # Limite de passos por episódio para o carro não rodar infinitamente se ficar travado
        self.max_steps = 1000
        self.current_step = 0

        # Controle de progresso nos checkpoints e métricas de deslocamento do episódio
        self.checkpoint_atual = 0
        self.distancia_percorrida = 0.0
        self.ultima_posicao = None
        self.dist_alvo_anterior = None

        # Controle anti-cheat (estagnação, contramão e saída de faixa)
        self.stagnation_steps = 0       # Conta passos seguidos com o carro quase parado
        self.wrong_way_steps = 0        # Conta passos seguidos desalinhado (evita encerrar por 1 tick abrindo a curva)
        self.max_lane_dist = 2.0        # Limite rígido na reta (impede subir na calçada/poste antes de encerrar)
        self.max_lane_dist_juncao = 3.5 # Tolerância extra dentro de cruzamentos para contornar curvas de 90°

    def _calcular_rota_e_objetivo(self, origem_loc, distancia_alvo):

        # Segue a pista a partir da origem de forma determinística (idêntico ao Q-Learning)
        wp = self.map.get_waypoint(
            origem_loc, project_to_road=True, lane_type=carla.LaneType.Driving
        )

        # Guarda toda a sequência de waypoints da missão para servir de referência fiel (inclusive na curva do "T")
        rota_waypoints = [wp]
        distancia_acumulada = 0.0
        passo = 2.0

        checkpoints = []
        proxima_marca = self.intervalo_checkpoint
        limite_ultimo_cp = distancia_alvo - (self.intervalo_checkpoint * 0.5)

        while distancia_acumulada < distancia_alvo:

            proximos = wp.next(passo)
            if not proximos:
                break

            # Ordena ramificações por coordenada para garantir o mesmo destino nos dois cenários
            proximos.sort(
                key=lambda w: (round(w.transform.location.x, 2), round(w.transform.location.y, 2))
            )
            proximo_wp = proximos[0]
            distancia_acumulada += wp.transform.location.distance(proximo_wp.transform.location)
            wp = proximo_wp
            rota_waypoints.append(wp)

            # Registra checkpoints intermediários ao longo da pista sem sobrepor o destino final
            if distancia_acumulada >= proxima_marca and distancia_acumulada < limite_ultimo_cp:
                checkpoints.append(wp.transform.location)
                proxima_marca += self.intervalo_checkpoint

        return wp.transform.location, checkpoints, rota_waypoints

    def _obter_alvo_atual(self):

        # Retorna o próximo checkpoint ainda não coletado, ou o destino final após concluir todos
        if self.checkpoint_atual < len(self.checkpoints):
            return self.checkpoints[self.checkpoint_atual]

        return self.destino_location

    def _obter_waypoint_rota_mais_proximo(self, loc):

        # Usa os waypoints da própria missão para evitar que um desvio na curva puxe a faixa da contramão
        return min(
            self.rota_waypoints,
            key=lambda w: np.hypot(loc.x - w.transform.location.x, loc.y - w.transform.location.y)
        )

    def _desenhar_rota_e_objetivo(self):

        # life_time curto (60s) para evitar que marcações antigas fiquem presas no servidor entre testes
        tempo_vida = 60.0

        # Desenha os checkpoints intermediários em amarelo no asfalto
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

        # Desenha o destino final destacado em verde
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

        super().reset(seed=seed)
        self.current_step = 0
        self.stagnation_steps = 0
        self.wrong_way_steps = 0
        self.checkpoint_atual = 0
        self.distancia_percorrida = 0.0
        self._limpar_atores()
        self.collision_history.clear()
        
        # Spawn do veículo (Tesla Model 3 como base)
        vehicle_bp = self.blueprint_library.filter('model3')[0]

        # --- ESCOLHA UMA DAS DUAS OPÇÕES A SEGUIR ---

        # Spawn Fixo - Sempre no mesmo ponto (padronizado com o Q-Learning)
        spawn_point = self.spawn_fixo

        # Spawn Aleatório - Usar depois que aprender a andar reto (evita overfitting)
        # spawn_point = random.choice(self.spawn_points)

        # ------------------------------------------------------------

        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)

        # --- DESCOMENTAR APENAS QUANDO QUISER ADICIONAR TRÁFEGO (MANTIDO OFF PARA PARIDADE COM Q-LEARNING E MAIOR FPS) ---

        # self._gerar_trafego(quantidade_veiculos=15)

        # -----------------------------------------------------------------------------------------------------------------

        self._configurar_camera()
        self._configurar_sensor_colisao()

        # Posiciona a câmera já no primeiro frame quando estiver em modo visual
        if self.modo_visual:
            self._atualizar_espectador()
        
        # Inicialização do mundo (2 ticks para a suspensão assentar antes do 1º frame válido)
        self.world.tick()
        _ = self._obter_imagem()
        self.world.tick()
        observation = self._obter_imagem()

        # Registra posição inicial e distância até o 1º alvo após a suspensão assentar
        loc_inicial = self.vehicle.get_transform().location
        alvo_inicial = self._obter_alvo_atual()
        self.ultima_posicao = loc_inicial
        self.dist_alvo_anterior = float(
            np.hypot(loc_inicial.x - alvo_inicial.x, loc_inicial.y - alvo_inicial.y)
        )
        
        # Retorna (observação, dicionário_de_info) padrão do Gymnasium
        return observation, {}

    def step(self, action):

        self.current_step += 1
        
        # Tradução da saída da rede neural para a física do carro
        steer = float(np.clip(action[0], -1.0, 1.0))

        # --- ESCOLHA UMA DAS DUAS OPÇÕES A SEGUIR ---

        # 1 - Dinâmica Original - Permite acelerar e frear
        throttle = float(max(0.0, action[1]))
        brake = float(abs(min(0.0, action[1])))

        # 2 - Dinâmica Divertida - Permite apenas aceleração e garante um mínimo de 20%
        # throttle = float(np.clip((action[1] + 1.0) / 2.0, 0.2, 1.0))
        # brake = 0.0 # Desativa o freio nas primeiras horas de treino

        # ---------------------------------------------------
        
        control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
        self.vehicle.apply_control(control)
        
        # Atualiza a câmera do servidor apenas no modo visual (economiza CPU durante o treino)
        if self.modo_visual:
            self._atualizar_espectador()
        
        # Avança o tempo síncrono
        self.world.tick()
        
        # Coleta os dados do novo estado
        observation = self._obter_imagem()
        reward, terminated, sucesso, dist_objetivo, motivo_termino = self._calcular_recompensa(steer)
        
        # Condição de limite de tempo do episódio (só trunca se não terminou antes)
        truncated = (self.current_step >= self.max_steps) and (not terminated)
        if truncated:
            motivo_termino = "tempo_esgotado"

        # Informações extras registradas pelo Monitor (usadas nos gráficos e no diagnóstico da avaliação)
        info = {
            "is_success": bool(sucesso),
            "dist_objetivo": float(dist_objetivo),
            "checkpoints_alcancados": int(self.checkpoint_atual),
            "distancia_percorrida": float(self.distancia_percorrida),
            "motivo_termino": motivo_termino
        }
        
        return observation, reward, terminated, truncated, info

    def _configurar_camera(self):

        camera_bp = self.blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', '84')
        camera_bp.set_attribute('image_size_y', '84')
        camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
        
        camera = self.world.spawn_actor(camera_bp, camera_transform, attach_to=self.vehicle)
        camera.listen(lambda image: self.image_queue.put(image))
        self.sensor_list.append(camera)

    def _configurar_sensor_colisao(self):

        col_bp = self.blueprint_library.find('sensor.other.collision')
        col_sensor = self.world.spawn_actor(col_bp, carla.Transform(), attach_to=self.vehicle)
        col_sensor.listen(lambda event: self.collision_history.append(event))
        self.sensor_list.append(col_sensor)

    def _obter_imagem(self):

        image = self.image_queue.get()
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3].copy() # Remove o canal Alpha para deixar apenas RGB

        return array

    def _calcular_recompensa(self, steer):

        # Coleta posição, orientação e velocidade atuais do veículo
        transform = self.vehicle.get_transform()
        loc = transform.location
        veh_fwd = transform.get_forward_vector()
        vel = self.vehicle.get_velocity()

        # Acumula distância real percorrida no plano 2D antes de qualquer condição de parada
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

        # Colisão: encerra imediatamente com punição severa
        if len(self.collision_history) > 0:
            return -50.0, True, False, dist_objetivo, "colisao"

        # Chegou ao ponto objetivo: encerra com recompensa muito alta e marca sucesso
        if dist_objetivo <= self.raio_objetivo:
            return float(self.recompensa_objetivo), True, True, dist_objetivo, "sucesso"

        # Busca o waypoint mais próximo pertencente à rota da missão (evita troca brusca para a contramão no CP 4)
        wp = self._obter_waypoint_rota_mais_proximo(loc)
        wp_loc = wp.transform.location
        wp_fwd = wp.transform.get_forward_vector()

        # Distância lateral 2D até o eixo central da rota planejada
        dist_center = float(np.hypot(loc.x - wp_loc.x, loc.y - wp_loc.y))

        # Alvo imediato (próximo checkpoint ou destino final) usado para recompensa densa de progresso
        alvo_atual = self._obter_alvo_atual()
        dx_alvo = alvo_atual.x - loc.x
        dy_alvo = alvo_atual.y - loc.y
        dist_alvo_atual = float(np.hypot(dx_alvo, dy_alvo))

        # Dentro de junções, relaxa tolerâncias e penalidade de volante para facilitar a curva de 90°
        if wp.is_junction:
            limite_faixa = self.max_lane_dist_juncao
            limite_alinhamento = -0.35
            peso_volante = 0.02
        else:
            limite_faixa = self.max_lane_dist
            limite_alinhamento = -0.1
            peso_volante = 0.15

        # Alinhamento do carro com a direção correta do segmento da rota (produto escalar 2D entre -1 e 1)
        veh_norm = np.hypot(veh_fwd.x, veh_fwd.y) + 1e-6
        wp_norm = np.hypot(wp_fwd.x, wp_fwd.y) + 1e-6
        alignment = (veh_fwd.x * wp_fwd.x + veh_fwd.y * wp_fwd.y) / (veh_norm * wp_norm)

        # Velocidade projetada na direção correta da rota (em km/h)
        v_aligned_kmh = 3.6 * ((vel.x * wp_fwd.x + vel.y * wp_fwd.y) / wp_norm)

        # Saiu da rota/faixa ou aproximou-se demais do meio-fio/poste
        if dist_center > limite_faixa:
            return -30.0, True, False, dist_objetivo, "fora_da_faixa"

        # Exige 10 ticks seguidos (0.5s) desalinhado para encerrar por contramão (tolera ajustes rápidos saindo da curva)
        if alignment < limite_alinhamento:

            self.wrong_way_steps += 1

            if self.wrong_way_steps >= 10:
                return -30.0, True, False, dist_objetivo, "contramao"

        else:
            self.wrong_way_steps = 0

        # Anti-estacionamento: pune a cada tick quase parado (-0.25) e encerra com -50 após 2.5s (50 ticks)
        penalidade_lento = 0.0
        if v_aligned_kmh < 1.5:
            
            self.stagnation_steps += 1
            penalidade_lento = -0.25
            
            if self.stagnation_steps >= 50:

                return -50.0, True, False, dist_objetivo, "estagnacao"
            
        else:
            self.stagnation_steps = 0

        # Fator de centralização (1.0 no eixo da faixa até 0.0 no limite)
        centering_factor = max(0.0, 1.0 - (dist_center / limite_faixa))

        # Progresso denso acoplado à centralização: avançar torto na beira da calçada quase não pontua
        if self.dist_alvo_anterior is not None:
            progresso = float(np.clip(self.dist_alvo_anterior - dist_alvo_atual, -2.0, 2.0))
        else:
            progresso = 0.0

        if progresso > 0.0:
            recompensa_progresso = 1.0 * progresso * centering_factor
        else:
            recompensa_progresso = 1.0 * progresso  # Afastar-se do alvo continua punindo integralmente

        self.dist_alvo_anterior = dist_alvo_atual

        # Verifica avanço no próximo checkpoint intermediário (em ordem e sem repetição no episódio)
        bonus_checkpoint = 0.0
        if self.checkpoint_atual < len(self.checkpoints) and dist_alvo_atual <= self.raio_checkpoint:

            self.checkpoint_atual += 1
            bonus_checkpoint = float(self.recompensa_checkpoint)

            # Recalcula a distância de referência para o novo alvo (evita salto artificial no passo seguinte)
            novo_alvo = self._obter_alvo_atual()
            self.dist_alvo_anterior = float(np.hypot(loc.x - novo_alvo.x, loc.y - novo_alvo.y))

        # Penalidade de volante adaptativa (0.15 na reta para estabilidade; 0.02 em junções para liberar a curva)
        steer_penalty = peso_volante * (steer ** 2)

        # --- DESCOMENTAR CASO ESTEJA NA DINÂMICA DIVERTIDA ---
        
        # Penalidade se estiver muito devagar
        
        # if v_aligned_kmh < 3.0:
        #     return float(-0.5 - steer_penalty + recompensa_progresso + bonus_checkpoint), False, False, dist_objetivo, "em_andamento"

        # ---------------------------------------------------

        # Bônus auxiliar por tick equilibrado (máx +0.50) para manter a condução reta e estável até a curva
        speed_reward = float(np.clip(v_aligned_kmh / 20.0, 0.0, 1.0))
        alignment_pos = max(0.0, alignment)
        bonus_conducao = 0.5 * (speed_reward * centering_factor * alignment_pos)

        reward = (
            bonus_conducao
            + recompensa_progresso
            + bonus_checkpoint
            + penalidade_lento
            - steer_penalty
        )

        return float(reward), False, False, dist_objetivo, "em_andamento"

    def _atualizar_espectador(self):

        transform = self.vehicle.get_transform()
        
        # Calcula uma posição 5 metros atrás e 2.5 metros acima do teto do carro
        nova_posicao = transform.location + carla.Location(z=2.5) - transform.get_forward_vector() * 5.0
        
        # Coloca a câmera do servidor para acompanhar o carro
        self.spectator.set_transform(carla.Transform(nova_posicao, transform.rotation))

    def _gerar_trafego(self, quantidade_veiculos=15):
        
        # Filtra pontos longe da origem e do destino fixos para não bloquear a largada nem a chegada
        pontos_spawn = [
            sp for sp in self.spawn_points
            if sp.location.distance(self.origem_location) > 10.0
            and sp.location.distance(self.destino_location) > 10.0
        ]
        random.shuffle(pontos_spawn)
        
        # Filtra todos os modelos de carros, caminhões e motos disponíveis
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

        # Limpa os sensores com segurança (para o stream antes de destruir)
        for sensor in self.sensor_list:

            if sensor.is_alive:

                sensor.stop()
                sensor.destroy()

        # Limpa os outros veículos
        for npc in self.npc_list:

            if npc.is_alive:
                npc.destroy()
        
        # Reseta a lista de "controle" de veículos
        self.npc_list.clear()

        # Limpa o carro
        if self.vehicle and self.vehicle.is_alive:
            self.vehicle.destroy()

        self.vehicle = None
        self.sensor_list.clear()
        
        while not self.image_queue.empty():
            self.image_queue.get()

    def close(self):

        self._limpar_atores()

        settings = self.world.get_settings()
        settings.synchronous_mode = False
        self.world.apply_settings(settings)
        self.tm.set_synchronous_mode(False)
        