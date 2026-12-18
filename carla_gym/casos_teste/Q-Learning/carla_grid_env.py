import gymnasium as gym
from gymnasium import spaces
from collections import deque
import carla
import numpy as np
import time

class CarlaGridEnv(gym.Env):

    def __init__(
        self,
        tamanho_celula=15.0,
        modo_visual=False,
        indice_spawn=0,
        distancia_objetivo=120.0,
        recompensa_objetivo=500.0
    ):

        super().__init__()

        self.tamanho_celula = tamanho_celula
        self.modo_visual = modo_visual
        self.indice_spawn = indice_spawn
        self.distancia_objetivo = distancia_objetivo
        self.recompensa_objetivo = recompensa_objetivo

        # Conexão com o servidor CARLA (que já deve estar rodando no terminal)
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(60.0)
        self.world = self.client.get_world()

        # Carrega o Town01 (mapa em formato de grade) apenas se ainda não estiver ativo
        mapa_alvo = 'Town01'
        if mapa_alvo not in self.world.get_map().name:
            self.world = self.client.load_world(mapa_alvo)

        # Ativação do Modo Síncrono
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        self.world.apply_settings(settings)

        # Referências em cache
        self.map = self.world.get_map()
        self.blueprint_library = self.world.get_blueprint_library()
        self.spawn_points = self.map.get_spawn_points()
        self.spectator = self.world.get_spectator()

        # Mapeamento de ações estilo Táxi: id -> (dx, dy, yaw_carla)
        # No sistema do CARLA: +X = Leste (0°), +Y = Sul (90°), -Y = Norte (-90°), -X = Oeste (180°)
        self.acoes = {
            0: (0, -1, -90.0),  # Norte
            1: (0,  1,  90.0),  # Sul
            2: (1,  0,   0.0),  # Leste
            3: (-1, 0, 180.0),  # Oeste
        }

        # Origem e objetivo fixos (mesma regra no PPO)
        self.spawn_fixo = self.spawn_points[self.indice_spawn]
        self.origem_location = self.spawn_fixo.location
        self.destino_location = self._calcular_ponto_objetivo(
            self.origem_location, self.distancia_objetivo
        )

        # Grid real diretamente do eixo central das ruas
        self._construir_grid()

        # Espaços discretos do Gymnasium (compatíveis com Tabela Q)
        self.observation_space = spaces.Discrete(self.num_estados)
        self.action_space = spaces.Discrete(4)

        self.vehicle = None
        self.coord_atual = None
        self.yaw_atual = 0.0
        self.max_steps = 200
        self.current_step = 0

    def _calcular_ponto_objetivo(self, origem_loc, distancia_alvo):

        # Segue a pista a partir da origem de forma determinística (mesma regra do PPO) e devolve o ponto final.
        # Também guarda a rota inteira em self.rota_waypoints, usada nas métricas da discretização
        wp = self.map.get_waypoint(
            origem_loc, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        distancia_acumulada = 0.0
        passo = 2.0

        # Guarda a rota inteira (mesma regra do PPO) para depois ver por quais células ela passa
        rota = [wp]

        while distancia_acumulada < distancia_alvo:

            proximos = wp.next(passo)
            if not proximos:
                break

            # Ordena ramificações por coordenada para garantir o mesmo destino no Q-Learning e no PPO
            proximos.sort(
                key=lambda w: (round(w.transform.location.x, 2), round(w.transform.location.y, 2))
            )
            proximo_wp = proximos[0]
            distancia_acumulada += wp.transform.location.distance(proximo_wp.transform.location)
            wp = proximo_wp
            rota.append(wp)

        self.rota_waypoints = rota

        return wp.transform.location

    def _obter_ponto_central_via(self, wp):

        # Em ruas de mão dupla fora de cruzamentos, projeta o ponto no eixo central entre as duas faixas
        loc = wp.transform.location

        if not wp.is_junction:

            faixa_oposta = wp.get_left_lane()
            if (
                faixa_oposta is not None
                and faixa_oposta.lane_type == carla.LaneType.Driving
                and (faixa_oposta.lane_id * wp.lane_id) < 0
            ):
                loc_oposta = faixa_oposta.transform.location
                if loc.distance(loc_oposta) < 6.0:
                    return carla.Location(
                        x=(loc.x + loc_oposta.x) * 0.5,
                        y=(loc.y + loc_oposta.y) * 0.5,
                        z=(loc.z + loc_oposta.z) * 0.5
                    )

        return loc

    def _otimizar_deslocamento_grade(self, valores):

        # Ajusta a fase da grade para centralizar os eixos das ruas nas células
        arr = np.asarray(valores, dtype=float)
        melhor_offset = 0.0
        menor_erro = float("inf")

        for offset in np.linspace(0.0, self.tamanho_celula, 40, endpoint=False):
            indices = np.round((arr - offset) / self.tamanho_celula)
            centros = offset + indices * self.tamanho_celula
            erro = float(np.mean((arr - centros) ** 2))

            if erro < menor_erro:
                menor_erro = erro
                melhor_offset = float(offset)

        # Garante índices de grade não negativos preservando o alinhamento ótimo
        base = melhor_offset + np.floor((float(np.min(arr)) - melhor_offset) / self.tamanho_celula) * self.tamanho_celula
        return float(base)

    def _construir_grid(self):

        # Gera waypoints a cada 2m nas faixas de rodagem (LaneType.Driving) para cobrir todas as ruas, sem buracos
        waypoints = [
            wp for wp in self.map.generate_waypoints(2.0)
            if wp.lane_type == carla.LaneType.Driving
        ]

        # Projeta cada waypoint para o eixo central da rua
        pontos_centrais = [self._obter_ponto_central_via(wp) for wp in waypoints]

        # Alinha automaticamente a grade aos eixos principais das ruas do mapa
        base_x = self._otimizar_deslocamento_grade([p.x for p in pontos_centrais])
        base_y = self._otimizar_deslocamento_grade([p.y for p in pontos_centrais])
        self.base_x = base_x
        self.base_y = base_y

        # Agrupa pontos de linha central em células (gx, gy)
        pontos_por_celula = {}
        wps_por_celula = {}

        for wp, loc in zip(waypoints, pontos_centrais):
            gx = int(round((loc.x - base_x) / self.tamanho_celula))
            gy = int(round((loc.y - base_y) / self.tamanho_celula))
            coord = (gx, gy)

            pontos_por_celula.setdefault(coord, []).append(loc)
            wps_por_celula.setdefault(coord, []).append(wp)

        # Calcula a posição representativa de cada célula usando a mediana
        celulas_loc = {}
        celulas_yaw = {}

        for coord, lista_locs in pontos_por_celula.items():
            med_x = float(np.median([p.x for p in lista_locs]))
            med_y = float(np.median([p.y for p in lista_locs]))
            med_z = float(np.median([p.z for p in lista_locs]))
            loc_celula = carla.Location(x=med_x, y=med_y, z=med_z)

            celulas_loc[coord] = loc_celula

            wp_mais_proximo = min(
                wps_por_celula[coord],
                key=lambda w: w.transform.location.distance(loc_celula)
            )
            celulas_yaw[coord] = wp_mais_proximo.transform.rotation.yaw

        # Mantém apenas o maior componente conectado via BFS (garante que toda célula chega ao destino)
        visitados = set()
        maior_componente = set()

        for inicio in celulas_loc:
            if inicio in visitados:
                continue

            fila = deque([inicio])
            componente = {inicio}
            visitados.add(inicio)

            while fila:
                cx, cy = fila.popleft()
                for dx, dy, _ in self.acoes.values():
                    vizinho = (cx + dx, cy + dy)
                    if vizinho in celulas_loc and vizinho not in visitados:
                        visitados.add(vizinho)
                        componente.add(vizinho)
                        fila.append(vizinho)

            if len(componente) > len(maior_componente):
                maior_componente = componente

        # Ordena as células válidas e dá um número a cada uma (esse número é o estado, a linha da Tabela Q)
        coords_validas = sorted(maior_componente)
        self.coord_para_loc = {c: celulas_loc[c] for c in coords_validas}
        self.coord_para_yaw = {c: celulas_yaw[c] for c in coords_validas}
        self.coord_para_id = {c: idx for idx, c in enumerate(coords_validas)}
        self.id_para_coord = {idx: c for idx, c in enumerate(coords_validas)}
        self.num_estados = len(coords_validas)

        # --- Métricas de qualidade da discretização (usadas no experimento de tamanho de célula) ---

        # Erro de quantização: distância de cada ponto da rua até a posição que representa a célula dele
        self.erros_quantizacao = [
            float(np.hypot(p.x - celulas_loc[c].x, p.y - celulas_loc[c].y))
            for c in coords_validas for p in pontos_por_celula[c]
        ]

        # Células que juntam trechos de ruas diferentes (fora de cruzamento) e células que pegam cruzamento
        self.celulas_ambiguas = 0
        self.celulas_juncao = 0

        for c in coords_validas:

            ruas_fora_de_juncao = {w.road_id for w in wps_por_celula[c] if not w.is_junction}

            if len(ruas_fora_de_juncao) >= 2:
                self.celulas_ambiguas += 1

            if any(w.is_junction for w in wps_por_celula[c]):
                self.celulas_juncao += 1

        # Células por onde a rota do PPO passa, na ordem e sem repetir (mesma projeção usada para montar o grid)
        self.rota_celulas = []

        for wp in self.rota_waypoints:

            loc = self._obter_ponto_central_via(wp)
            coord = (
                int(round((loc.x - base_x) / self.tamanho_celula)),
                int(round((loc.y - base_y) / self.tamanho_celula))
            )

            if not self.rota_celulas or self.rota_celulas[-1] != coord:
                self.rota_celulas.append(coord)

        # Mapeia a origem e o destino compartilhados com o PPO para as células mais próximas do grid
        self.inicio_coord = min(
            coords_validas,
            key=lambda c: self.coord_para_loc[c].distance(self.origem_location)
        )
        self.destino_coord = min(
            coords_validas,
            key=lambda c: self.coord_para_loc[c].distance(self.destino_location)
        )
        self.inicio_id = self.coord_para_id[self.inicio_coord]
        self.destino_id = self.coord_para_id[self.destino_coord]

        # Calcula a menor distância em passos entre a origem fixa e o destino fixo
        self.passos_otimos = self._calcular_distancia_bfs(self.inicio_coord, self.destino_coord)

        print(
            f"[Q-Learning] Grid Town01 ({self.tamanho_celula:.1f}m): {self.num_estados} células válidas | "
            f"Origem: ({self.origem_location.x:.1f}, {self.origem_location.y:.1f}) -> célula {self.inicio_coord} | "
            f"Destino: ({self.destino_location.x:.1f}, {self.destino_location.y:.1f}) -> célula {self.destino_coord} | "
            f"Rota ótima: {self.passos_otimos} passos | Recompensa alvo: +{self.recompensa_objetivo:.1f}"
        )

    def _calcular_distancia_bfs(self, origem, destino):

        # Menor número de passos entre duas células (busca em largura); -1 se o destino não for alcançável
        distancias = {origem: 0}
        fila = deque([origem])

        while fila:
            cx, cy = fila.popleft()
            if (cx, cy) == destino:
                return distancias[(cx, cy)]

            for dx, dy, _ in self.acoes.values():
                vizinho = (cx + dx, cy + dy)
                if vizinho in self.coord_para_id and vizinho not in distancias:
                    distancias[vizinho] = distancias[(cx, cy)] + 1
                    fila.append(vizinho)

        return -1

    def calcular_caminho_bfs(self, origem, destino):

        # Mesmo BFS de _calcular_distancia_bfs, mas devolvendo também o caminho, o custo (nós expandidos)
        # e quantos caminhos mínimos diferentes existem
        distancias = {origem: 0}
        pais = {origem: None}
        n_caminhos = {origem: 1}
        fila = deque([origem])
        expandidos = 0

        while fila:

            atual = fila.popleft()
            expandidos += 1

            # Todos os predecessores do destino já foram expandidos aqui, então a contagem de caminhos está completa
            if atual == destino:
                break

            for dx, dy, _ in self.acoes.values():

                vizinho = (atual[0] + dx, atual[1] + dy)

                if vizinho not in self.coord_para_id:
                    continue

                if vizinho not in distancias:
                    distancias[vizinho] = distancias[atual] + 1
                    pais[vizinho] = atual
                    n_caminhos[vizinho] = n_caminhos[atual]
                    fila.append(vizinho)

                elif distancias[vizinho] == distancias[atual] + 1:
                    n_caminhos[vizinho] += n_caminhos[atual]

        if destino not in distancias:
            return {"caminho": [], "nos_expandidos": expandidos, "n_caminhos_otimos": 0}

        caminho = []
        no = destino

        while no is not None:
            caminho.append(no)
            no = pais[no]

        caminho.reverse()

        return {"caminho": caminho, "nos_expandidos": expandidos, "n_caminhos_otimos": n_caminhos[destino]}

    def distancias_ate(self, destino):

        # Menor número de passos de CADA célula até o destino, com um BFS só (saindo do destino).
        # Funciona porque no grid toda ligação é de mão dupla: se dá para ir de A a B, dá para voltar de B a A
        distancias = {destino: 0}
        fila = deque([destino])

        while fila:
            cx, cy = fila.popleft()
            for dx, dy, _ in self.acoes.values():
                vizinho = (cx + dx, cy + dy)
                if vizinho in self.coord_para_id and vizinho not in distancias:
                    distancias[vizinho] = distancias[(cx, cy)] + 1
                    fila.append(vizinho)

        return distancias

    def _origens_sorteaveis(self):

        # Células que podem ser origem na origem aleatória: todas as que alcançam o destino, menos o próprio destino.
        # Ordenadas para o sorteio não depender da ordem interna do dicionário. Calculado uma vez e guardado
        if getattr(self, "_cache_origens", None) is None:
            alcancaveis = self.distancias_ate(self.destino_coord)
            self._cache_origens = [c for c in sorted(alcancaveis) if c != self.destino_coord]

        return self._cache_origens

    def avaliar_politica_gulosa(self, q_table):

        # Segue o argmax da Tabela Q a partir de TODAS as células e compara com o caminho ótimo do BFS.
        # Usa só a lógica do grid (as mesmas regras de movimento do step), sem tocar no CARLA, então é instantâneo.
        # Como o grid e a política gulosa são determinísticos, bater numa "parede" ou repetir uma célula
        # significa que o agente ficaria preso para sempre: o teste para ali mesmo
        otimos = self.distancias_ate(self.destino_coord)
        resultados = []

        for coord in sorted(self.coord_para_id):

            if coord == self.destino_coord:
                continue

            estado_id = self.coord_para_id[coord]
            atual = coord
            visitadas = {coord}
            passos = 0
            motivo = "limite_de_passos"

            while passos < self.max_steps:

                dx, dy, _ = self.acoes[int(np.argmax(q_table[self.coord_para_id[atual]]))]
                proxima = (atual[0] + dx, atual[1] + dy)
                passos += 1

                if proxima not in self.coord_para_id:
                    motivo = "parede"
                    break

                atual = proxima

                if atual == self.destino_coord:
                    motivo = "sucesso"
                    break

                if atual in visitadas:
                    motivo = "ciclo"
                    break

                visitadas.add(atual)

            sucesso = motivo == "sucesso"
            passos_otimos = otimos.get(coord, -1)

            resultados.append({
                "celula_x": coord[0],
                "celula_y": coord[1],
                "estado_id": estado_id,
                "origem_fixa": coord == self.inicio_coord,
                "explorada_no_treino": bool(np.any(q_table[estado_id] != 0.0)),  # Linha zerada = o treino nunca passou por ali
                "motivo": motivo,
                "sucesso": sucesso,
                "passos": passos,
                "passos_otimos": passos_otimos,
                "passos_extras": (passos - passos_otimos) if sucesso else ""
            })

        return resultados

    def exportar_geometria(self):

        # O que define o grid, para salvar junto da Tabela Q (a linha i da tabela é a célula coords[i]).
        # As ligações não precisam ser salvas: no grid elas saem direto das células (vizinhas N/S/L/O)
        return {
            "tamanho_celula": np.float64(self.tamanho_celula),
            "coords": np.array([self.id_para_coord[i] for i in range(self.num_estados)], dtype=np.int64),
            "inicio_coord": np.array(self.inicio_coord, dtype=np.int64),
            "destino_coord": np.array(self.destino_coord, dtype=np.int64)
        }

    def comparar_geometria(self, geometria):

        # Lista as diferenças entre o grid salvo com uma Tabela Q e o grid atual (lista vazia = compatível)
        atual = self.exportar_geometria()
        diferencas = []

        if float(geometria["tamanho_celula"]) != float(atual["tamanho_celula"]):
            diferencas.append(
                f"tamanho da célula ({float(geometria['tamanho_celula'])} m no arquivo x {float(atual['tamanho_celula'])} m agora)"
            )

        for chave, descricao in (
            ("coords", "células do grid"),
            ("inicio_coord", "célula de origem"),
            ("destino_coord", "célula de destino")
        ):
            if not np.array_equal(geometria[chave], atual[chave]):
                diferencas.append(descricao)

        return diferencas

    def definir_modo_visual(self, ativo=True):

        self.modo_visual = ativo

        if ativo:
            self._desenhar_grid_no_mapa()
            self.world.tick()

    def _desenhar_grid_no_mapa(self):

        # Desenha todas as células válidas do grid no asfalto do CARLA
        meia_celula = self.tamanho_celula * 0.42

        for coord, loc in self.coord_para_loc.items():

            if coord == self.destino_coord:
                # Destino destacado em verde alto com legenda
                box = carla.BoundingBox(
                    carla.Location(x=loc.x, y=loc.y, z=loc.z + 1.5),
                    carla.Vector3D(meia_celula, meia_celula, 1.5)
                )
                self.world.debug.draw_box(
                    box, carla.Rotation(), thickness=0.25,
                    color=carla.Color(0, 255, 0), life_time=600.0
                )
                self.world.debug.draw_string(
                    carla.Location(x=loc.x, y=loc.y, z=loc.z + 4.0),
                    "DESTINO", draw_shadow=True,
                    color=carla.Color(0, 255, 0), life_time=600.0
                )
            elif coord == self.inicio_coord:
                # Origem fixa destacada em ciano com legenda
                box = carla.BoundingBox(
                    carla.Location(x=loc.x, y=loc.y, z=loc.z + 1.0),
                    carla.Vector3D(meia_celula, meia_celula, 1.0)
                )
                self.world.debug.draw_box(
                    box, carla.Rotation(), thickness=0.20,
                    color=carla.Color(0, 220, 255), life_time=600.0
                )
                self.world.debug.draw_string(
                    carla.Location(x=loc.x, y=loc.y, z=loc.z + 3.5),
                    "ORIGEM", draw_shadow=True,
                    color=carla.Color(0, 220, 255), life_time=600.0
                )
            else:
                # Células comuns de rua desenhadas em azul claro no chão
                box = carla.BoundingBox(
                    carla.Location(x=loc.x, y=loc.y, z=loc.z + 0.15),
                    carla.Vector3D(meia_celula, meia_celula, 0.05)
                )
                self.world.debug.draw_box(
                    box, carla.Rotation(), thickness=0.08,
                    color=carla.Color(80, 140, 255), life_time=600.0
                )

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)
        self.current_step = 0

        # Onde o episódio começa (escolhido por quem chama, via options):
        #   options={"inicio_coord": (gx, gy)}  -> a célula pedida
        #   options={"origem_aleatoria": True}  -> uma célula sorteada entre as que alcançam o destino
        #   sem options                         -> a origem fixa (padronizada com o PPO)
        # O sorteio usa self.np_random, controlado pela semente de env.reset(seed=...): mesma semente = mesmos sorteios
        if options and "inicio_coord" in options:
            self.coord_atual = tuple(options["inicio_coord"])
        elif options and options.get("origem_aleatoria"):
            candidatos = self._origens_sorteaveis()
            self.coord_atual = candidatos[int(self.np_random.integers(len(candidatos)))]
        else:
            self.coord_atual = self.inicio_coord

        loc_inicial = self.coord_para_loc[self.coord_atual]
        self.yaw_atual = self.coord_para_yaw[self.coord_atual]

        # No modo visual, posiciona o Tesla Model 3 e a câmera aérea
        if self.modo_visual:
            self._posicionar_veiculo(loc_inicial, self.yaw_atual)
            self._atualizar_espectador(loc_inicial)
            self.world.tick()

        estado_id = self.coord_para_id[self.coord_atual]
        return estado_id, {}

    def step(self, action):

        self.current_step += 1
        action = int(action)

        dx, dy, yaw_alvo = self.acoes[action]
        coord_anterior = self.coord_atual
        proxima_coord = (coord_anterior[0] + dx, coord_anterior[1] + dy)

        terminated = False
        sucesso = False

        # Verifica se a célula vizinha é uma rua válida do grid
        if proxima_coord not in self.coord_para_id:

            # Penalidade estilo Táxi por tentar sair da pista / bater na parede (o carro fica na mesma célula)
            reward = -10.0

            if self.modo_visual:
                self.world.tick()
                time.sleep(0.05)
        else:
            self.coord_atual = proxima_coord

            if self.modo_visual:
                self._animar_transicao(coord_anterior, proxima_coord, yaw_alvo)

            self.yaw_atual = yaw_alvo

            if proxima_coord == self.destino_coord:
                reward = float(self.recompensa_objetivo)
                terminated = True
                sucesso = True
            else:
                # Custo de -1 por passo (força o agente a descobrir o menor caminho)
                reward = -1.0

        # Condição de limite de tempo do episódio (só trunca se não terminou antes)
        truncated = (self.current_step >= self.max_steps) and (not terminated)
        estado_id = self.coord_para_id[self.coord_atual]

        return estado_id, reward, terminated, truncated, {"is_success": bool(sucesso)}

    def _posicionar_veiculo(self, location, yaw):

        transform = carla.Transform(
            carla.Location(x=location.x, y=location.y, z=location.z + 0.5),
            carla.Rotation(pitch=0.0, yaw=yaw, roll=0.0)
        )

        if self.vehicle is None or not self.vehicle.is_alive:
            vehicle_bp = self.blueprint_library.filter('model3')[0]
            self.vehicle = self.world.try_spawn_actor(vehicle_bp, transform)

            if self.vehicle is None:
                transform.location.z += 1.0
                self.vehicle = self.world.spawn_actor(vehicle_bp, transform)

            # Desativa física para permitir transições suaves fiéis às 4 direções do grid (N/S/L/O)
            self.vehicle.set_simulate_physics(False)
        else:
            self.vehicle.set_transform(transform)

    def _animar_transicao(self, coord_origem, coord_destino, yaw_alvo, subpassos=8):

        loc_ini = self.coord_para_loc[coord_origem]
        loc_fim = self.coord_para_loc[coord_destino]

        # Calcula a menor rotação angular para o carro virar suavemente
        diff_yaw = ((yaw_alvo - self.yaw_atual + 180.0) % 360.0) - 180.0

        # Pinta o rastro da rota escolhida no asfalto em amarelo
        self.world.debug.draw_line(
            carla.Location(x=loc_ini.x, y=loc_ini.y, z=loc_ini.z + 0.4),
            carla.Location(x=loc_fim.x, y=loc_fim.y, z=loc_fim.z + 0.4),
            thickness=0.25, color=carla.Color(255, 220, 0), life_time=600.0
        )

        for i in range(1, subpassos + 1):
            t = i / subpassos
            x = loc_ini.x + (loc_fim.x - loc_ini.x) * t
            y = loc_ini.y + (loc_fim.y - loc_ini.y) * t
            z = loc_ini.z + (loc_fim.z - loc_ini.z) * t + 0.3
            yaw = self.yaw_atual + diff_yaw * t

            nova_loc = carla.Location(x=x, y=y, z=z)
            self.vehicle.set_transform(carla.Transform(nova_loc, carla.Rotation(yaw=yaw)))
            self._atualizar_espectador(nova_loc)

            self.world.tick()
            time.sleep(0.025)

    def _atualizar_espectador(self, loc):

        # Câmera aérea fixa na orientação bússola: Norte = cima, Sul = baixo, Leste = direita, Oeste = esquerda
        pos_camera = carla.Location(x=loc.x, y=loc.y + 18.0, z=loc.z + 48.0)
        rot_camera = carla.Rotation(pitch=-70.0, yaw=-90.0, roll=0.0)
        self.spectator.set_transform(carla.Transform(pos_camera, rot_camera))

    def close(self):

        if self.vehicle and self.vehicle.is_alive:
            self.vehicle.destroy()

        self.vehicle = None

        settings = self.world.get_settings()
        settings.synchronous_mode = False
        self.world.apply_settings(settings)

def resumir_avaliacao(resultados):

    # Resume o resultado de avaliar_politica_gulosa() em poucos números
    total = len(resultados)
    sucessos = [r for r in resultados if r["sucesso"]]
    otimas = [r for r in sucessos if r["passos_extras"] == 0]

    motivos = {}
    for r in resultados:
        motivos[r["motivo"]] = motivos.get(r["motivo"], 0) + 1

    return {
        "celulas_avaliadas": total,
        "sucesso_pct": 100.0 * len(sucessos) / max(1, total),
        "otimas_pct": 100.0 * len(otimas) / max(1, total),
        "passos_extras_medio": float(np.mean([r["passos_extras"] for r in sucessos])) if sucessos else float("nan"),
        "exploradas_pct": 100.0 * sum(r["explorada_no_treino"] for r in resultados) / max(1, total),
        "motivos": motivos,
        "origem_fixa": next((r for r in resultados if r["origem_fixa"]), None)
    }

def imprimir_resumo_avaliacao(resumo):

    origem = resumo["origem_fixa"]

    if origem is not None:
        status = "chegou" if origem["sucesso"] else f"NÃO chegou ({origem['motivo']})"
        print(f"Saindo da origem fixa: {status} em {origem['passos']} passos (ótimo: {origem['passos_otimos']})")

    print(
        f"Saindo de cada uma das {resumo['celulas_avaliadas']} células: "
        f"{resumo['sucesso_pct']:.1f}% chegam ao destino | "
        f"{resumo['otimas_pct']:.1f}% pelo caminho ótimo | "
        f"passos extras médios (entre as que chegam): {resumo['passos_extras_medio']:.2f}"
    )
    print(
        f"Células que o treino chegou a visitar: {resumo['exploradas_pct']:.1f}% | "
        f"Como terminaram: {resumo['motivos']}"
    )
        