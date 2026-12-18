# Q-Learning no CARLA: mudanças no código, origem fixa × aleatória e experimento de discretização

Referência de comparação: o código do commit `be441f7` (último commit antes destas mudanças).
Todos os resultados abaixo foram obtidos no CARLA 0.9.13 real (Town01), em dezembro de 2026.

---

## 1. O problema

O Q-Learning resolve um problema de **planejamento de rota em grid**, não de controle do carro:

- O mapa Town01 é dividido em células quadradas (15 m no treino padrão). Só viram células os pontos que caem em ruas.
- **Estado:** a célula em que o carro está. **Ações:** Norte, Sul, Leste e Oeste.
- **Recompensas:** −1 por passo, −10 ao tentar entrar numa célula que não é rua (o carro fica parado), +500 ao chegar ao destino.
- Origem e destino fixos, os mesmos do PPO (ponto de spawn 0 e um destino a 120 m de rota). Limite de 200 passos por episódio.
- Hiperparâmetros: 3000 episódios, α = 0,1, γ = 0,99, ε de 1,0 até 0,05 (fator 0,9985 por episódio).

**Nada disso foi alterado.** Recompensas, ações, regras do grid e hiperparâmetros são os mesmos do código anterior,
então os resultados novos podem ser comparados diretamente com os antigos. A única novidade no problema é
**opcional**: o treino pode sortear a célula de partida de cada episódio (origem aleatória, seção 4). O destino
continua fixo, e a avaliação continua medindo a política a partir de todas as células.

---

## 2. O que mudou no código

### 2.1 Organização

| Antes | Agora |
|---|---|
| Duas cópias do ambiente: `carla_gym/carla_grid_env.py` (mais completa, fora do git) e `casos_teste/Q-Learning/carla_grid_env.py` | Uma só, em `casos_teste/Q-Learning/`, com tudo o que as duas tinham |
| `experimento_discretizacao_qlearning.py` solto na raiz de `carla_gym/` | Em `casos_teste/Q-Learning/`, junto do ambiente que ele usa |
| Treinos antigos misturados com os novos | Treinos antigos em `checkpoints/*/treinos_antigos/` e `logs/*/treinos_antigos/`; a numeração recomeçou do 1 |

### 2.2 Treino (`treino_agente_qlearning.py`)

1. **Semente (`SEMENTE = 0`).** Antes o sorteio da exploração usava o `np.random` global, sem semente: cada treino
   saía diferente. Agora há um gerador próprio com semente, que também controla o sorteio da origem.
   **Mesma semente = mesmo treino, sorteio por sorteio.** Isso foi confirmado no CARLA real: duas execuções com a
   semente 0 geraram CSV e Tabela Q idênticos byte a byte.
2. **Origem fixa ou aleatória.** Escolhida no terminal (`--origem fixa` ou `--origem aleatoria`) ou, sem a opção,
   pela constante `ORIGEM_ALEATORIA` do arquivo. Na origem aleatória, cada episódio começa numa célula sorteada entre
   as que alcançam o destino.
3. **O modo vai no nome dos arquivos.** Por exemplo: `q_table_carla_2_aleatoria.npz`, `qlearning_2_aleatoria.csv`.
   A numeração é uma só para os dois modos.
4. **Histórico em CSV** (`logs/qlearning/qlearning_N_<modo>.csv`): uma linha por episódio com recompensa, passos,
   sucesso, epsilon, a célula de partida e o menor número de passos possível a partir dela. Antes, os números só
   existiam dentro do gráfico.
5. **Refazer gráficos sem o CARLA** (`APENAS_PLOTAR_EXECUCAO = N`): lê o CSV e gera os gráficos de novo.
6. **Gráfico de passos com referência.** Na origem aleatória, cada episódio tem um ótimo diferente. Uma linha
   tracejada mostra o ótimo médio das origens sorteadas: o treino converge quando a curva de passos encosta nela.
7. **Tabela salva com a geometria do grid** (`checkpoints/qlearning/q_table_carla_N_<modo>.npz`, antes `.npy`): além
   da tabela, guarda as células do grid na ordem dos estados, a origem, o destino, o tamanho da célula, a semente, o
   modo de origem e os hiperparâmetros.
8. **Resumo da política no fim do treino:** testa a política a partir de todas as células (ver 2.3).

### 2.3 Avaliação (`avaliar_agente_qlearning.py`)

1. **Avaliação a partir de todas as células.** Antes, a avaliação rodava 5 episódios saindo da origem fixa. Como o
   grid e a política gulosa são determinísticos, os 5 saíam idênticos: era sempre "100% de sucesso", sem informação
   nova. Agora a política é testada **saindo de cada célula do grid** e comparada com o menor caminho possível (BFS).
   Para cada célula, registra se chegou ao destino, se foi pelo caminho ótimo, quantos passos extras deu, se o treino
   chegou a visitar a célula e por que parou:
   - `sucesso`: chegou ao destino;
   - `parede`: escolheu uma ação que não leva a uma rua (ficaria parado para sempre);
   - `ciclo`: voltou a uma célula por onde já tinha passado (ficaria andando em círculo para sempre).

   É só lógica do grid, sem animar o CARLA, então leva menos de um segundo. Sai em
   `logs/qlearning/avaliacao_q_table_carla_N_<modo>.csv`. Como não há sorteio, avaliar a mesma tabela de novo dá
   exatamente o mesmo resultado (e sobrescreve os mesmos arquivos).
2. **Mapa da avaliação** (`logs/qlearning/mapa_avaliacao_q_table_carla_N_<modo>.png`): o grid visto de cima, cada
   célula colorida pelo resultado, com a origem, o destino, a rota do agente e o caminho ótimo. O título diz com qual
   modo de origem a tabela foi treinada.
3. **Conferência da tabela com o grid.** Antes só se comparava o número de estados (dois grids diferentes com o
   mesmo número de células passariam). Agora, com o `.npz`, a avaliação confere célula por célula, além da origem,
   do destino e do tamanho da célula, e recusa uma tabela de outro grid. O tamanho da célula também passou a vir
   do arquivo, em vez de precisar ser copiado à mão. As tabelas antigas (`.npy`) continuam funcionando, com um aviso.
4. **Os 5 episódios animados no CARLA continuam**, sempre da origem fixa, depois da avaliação de todas as células.

### 2.4 Ambiente (`carla_grid_env.py`)

Novas funções, todas sem mudar o comportamento do `step`:

- `calcular_caminho_bfs` (caminho ótimo, nós expandidos e número de caminhos ótimos) e `distancias_ate` (distância
  de todas as células até o destino);
- `avaliar_politica_gulosa`, `resumir_avaliacao` e `imprimir_resumo_avaliacao` (a avaliação de 2.3);
- `exportar_geometria` e `comparar_geometria` (o `.npz` de 2.2);
- medidas usadas pelo experimento: erro de quantização, células ambíguas (que misturam ruas diferentes), células
  de cruzamento e a rota do PPO convertida para o grid.

A origem aleatória, que antes existia só como um bloco comentado no `reset`, virou uma opção
(`env.reset(options={"origem_aleatoria": True})`). Sem a opção, o `reset` continua usando a origem fixa, então a
avaliação e o experimento não mudaram. O sorteio usa o gerador do Gymnasium (`self.np_random`), controlado pela
semente.

### 2.5 Experimento de discretização

Movido para `casos_teste/Q-Learning/`. Cada rodada agora vai para uma pasta numerada, com o modo de origem no nome
(`logs/qlearning/discretizacao/discretizacao_N_<modo>/`), em vez de sobrescrever a anterior. Assim como o treino,
aceita `--origem fixa` ou `--origem aleatoria`. Com origem aleatória, a convergência passa a ser medida a partir de
todas as células (a cada 50 episódios): "convergido" é quando todas as células chegam ao destino. Nos dois modos, a
política final também é avaliada a partir de todas as células.

Depois da rodada 2, o experimento ganhou a opção `LIMITE_PROPORCIONAL` (ligada por padrão): o limite de passos por
episódio passa a valer a mesma distância em metros para todos os tamanhos (3000 m: 600 passos com 5 m, 300 com 10 m e
200 com 15 m), em vez de 200 passos para todos. Isso vale só para o experimento: o treino e a avaliação continuam com
200 passos, que com 15 m é o mesmo limite. As rodadas 1 e 2 usaram 200 passos; com `LIMITE_PROPORCIONAL = False` o
experimento reproduz exatamente os números delas. As rodadas 3 e 4 usaram o limite proporcional (seção 5.6).

Depois da rodada 4, o número de episódios do experimento passou de 3000 para **10000** (seção 5.7). O treino continua
com 3000.

---

## 3. Execução 1: origem fixa (células de 15 m)

Grid de 186 células; a rota ótima entre a origem e o destino tem 9 passos.

| Medida | Resultado |
|---|---|
| Média móvel de sucesso (50 episódios) chega a 100% | episódio 129 |
| Sucesso nos últimos 1000 episódios | 100% |
| Passos médios nos últimos 1000 episódios | 9,5 (o ótimo é 9; a diferença vem dos 5% de ações aleatórias) |
| Política gulosa saindo da origem fixa | 9 passos, o caminho ótimo |
| **Política gulosa saindo de cada uma das 185 outras células** | **11,4% chegam ao destino** (21 células, todas pelo caminho ótimo) |
| Onde não chega | 92 células em ciclo e 72 em parede |
| Células visitadas durante o treino | 67% |

O comportamento é o mesmo do código anterior: a execução 2 antiga, sem semente, também chegava ao ótimo saindo da
origem e tinha 12,4% de sucesso saindo de todas as células. A diferença vem só do sorteio.

![Mapa da avaliação da execução 1](logs/qlearning/mapa_avaliacao_q_table_carla_1_fixa.png)

**Conclusão: a política aprendeu uma rota, não o mapa.** Ela é perfeita a partir da origem fixa, mas só funciona no
"corredor" em volta dessa rota. As células que chegam ao destino estão a no máximo 15 passos dele (8,3 em média); as
que falham estão, em média, a 24 passos.

Isso decorre do próprio treino, e não de um erro:

- Todo episódio começa na mesma célula, então quase toda a experiência é perto da rota.
- A tabela começa zerada e todas as recompensas intermediárias são negativas. Numa célula pouco visitada, a ação
  nunca testada (valor 0) parece melhor que as testadas (valores negativos), e a política escolhe justamente ela.
- Numa célula **nunca visitada**, a linha da tabela é toda zero e o `argmax` escolhe a ação 0 (Norte). Das 61
  células nunca visitadas, 54 terminam em `parede`: em toda rua horizontal não há rua ao Norte.

Antes da avaliação a partir de todas as células, esse comportamento já existia, mas não aparecia em nenhuma medida.

---

## 4. Execução 2: origem aleatória, e a comparação com a execução 1

**Pergunta:** a política da execução 1 só funciona perto da rota porque o agente **decorou** um caminho, ou porque o
método não consegue **aprender** o mapa? Para separar as duas hipóteses, a execução 2 mudou uma única coisa: cada
episódio de treino começa numa célula sorteada. Semente, grid, destino, recompensas, hiperparâmetros e número de
episódios são os mesmos.

### 4.1 Resultados lado a lado

| | Execução 1 (origem fixa) | Execução 2 (origem aleatória) |
|---|---|---|
| Origens diferentes usadas no treino | 1 | 185 (todas) |
| Passos ótimos até o destino, em média, a partir das origens do treino | 9 | 21,9 |
| Interações com o ambiente em 3000 episódios | 52.437 | 139.746 (2,7×) |
| Sucesso nos episódios 1 a 500 | 91,0% | 53,0% |
| Média móvel de sucesso (50 episódios) chega a 100% | episódio 129 | episódio 641 |
| ... e fica em 100% a partir do episódio | 183 | 699 |
| Últimos 1000 episódios: passos extras médios, com 5% de ações aleatórias | 0,49 | 1,27 |
| Política gulosa saindo da origem fixa | 9 passos (ótimo) | 9 passos (ótimo) |
| **Política gulosa saindo de todas as 185 células: chegam ao destino** | **11,4%** | **100%** |
| **... pelo caminho ótimo** | **11,4%** | **95,1%** |
| Passos extras médios entre as que chegam | 0 | 0,13 |
| Onde não chega | 92 em ciclo, 72 em parede | nenhuma |
| Células visitadas durante o treino | 67% | 100% |

![Mapa da avaliação da execução 2](logs/qlearning/mapa_avaliacao_q_table_carla_2_aleatoria.png)

![Treino da execução 2](logs/qlearning/grafico_qlearning_2_aleatoria.png)

### 4.2 Conclusões

1. **O método aprende o mapa; o problema da execução 1 era a experiência, não o algoritmo.** Com a mesma tabela,
   os mesmos hiperparâmetros e o mesmo número de episódios, só mudando de onde os episódios começam, a política passa
   de 11,4% para 100% das células chegando ao destino. Na execução 1 o agente **decorou** uma rota; na 2 ele
   **aprendeu** uma política para o mapa inteiro.
2. **Aprender o mapa custa mais que decorar uma rota.** A execução 2 leva de 4 a 5 vezes mais episódios para
   resolver o problema (100% de sucesso pela primeira vez no episódio 641, contra 129; estável a partir do 699, contra
   183) e usa 2,7 vezes mais interações. O problema é maior: 185 origens, a 21,9 passos do destino em média, contra
   uma origem a 9 passos.
3. **Não houve perda na rota original.** Saindo da origem fixa, a execução 2 continua fazendo os 9 passos ótimos.
4. **A política não é perfeita: 9 células (4,9%) chegam com passos extras, e a tabela mostra por quê.** São 7 com
   2 passos a mais, uma com 4 e uma com 6, todas a 28–37 passos do destino, no terço do mapa mais distante dele
   (a rua curta no alto, ao centro, em x ≈ 150 m, e o alto da rua da direita, em x ≈ 390 m). Comparando o maior valor
   aprendido de cada célula com o valor ótimo teórico (n − 1 passos de −1 e depois +500, descontados por γ):

   | Distância até o destino | Células | Valor aprendido ÷ valor ótimo (mediana) |
   |---|---|---|
   | 1 a 27 passos | 123 | 1,00 |
   | 28 a 39 passos | 62 | 0,53 |
   | As 9 células com passos extras | 9 | entre −0,06 e 0,38 |

   Até 27 passos, a tabela convergiu para os valores exatos. Além disso, os valores ainda estão no meio do caminho: a
   recompensa do destino volta pela tabela uma atualização por vez e, em 3000 episódios, ainda não chegou por completo
   às células mais distantes. Na maioria delas a ordem entre as ações já está certa, e a política acerta mesmo com
   valores incompletos; nas 9 células, a informação mal chegou, e a escolha ainda é parcialmente errada.

   **Mais episódios não resolvem.** Numa simulação fora do CARLA, no mesmo grid e com 5 sementes, a porcentagem de
   células pelo caminho ótimo para de mudar depois de 3000 episódios (95–99%, conforme a semente) e fica igual até
   10.000. O motivo, visto na célula (11, 1): a melhor ação (Sul) tem valor −1,7, calculado no começo do treino,
   quando a tabela ainda não sabia nada; uma ação pior (Leste) já tem 293,6. Como a célula é um beco pouco visitado e
   ε = 5%, o Sul quase nunca é tentado de novo, e, quando é, α = 0,1 corrige só 10% do erro. O valor fica "congelado".
   Mais exploração (ε mínimo 0,20) ou um decaimento de ε mais lento também não resolveram. O que resolveu nas 5
   sementes foi combinar **α = 1** (válido porque o ambiente é determinístico) com a **tabela iniciada em valores
   otimistas** (500): 100% das células pelo caminho ótimo já com 2000 episódios. Isso ainda não foi testado no CARLA.
5. **Os números de treino das duas execuções não são diretamente comparáveis.** Na execução 2, "passos por episódio"
   depende de qual origem foi sorteada. Por isso o gráfico dela tem a linha tracejada do ótimo médio, e a comparação
   justa é a avaliação a partir de todas as células.
6. **A comparação é limpa graças à semente.** As duas execuções usam a semente 0 e diferem só no modo de origem.
   Antes do treino no CARLA, a execução 2 foi simulada fora do CARLA (o treino sem animação usa só a lógica do grid),
   e o resultado no CARLA saiu idêntico, byte a byte.

---

## 5. Experimento de discretização

**Pergunta:** como o tamanho da célula afeta a qualidade do grid e o aprendizado do Q-Learning?

**Como foi feito:** para células de 5, 10 e 15 m, o grid foi montado a partir do Town01 e o Q-Learning foi treinado
**10 vezes (sementes 0 a 9)**, com os mesmos hiperparâmetros do treino padrão. Foram cinco rodadas, que variam o modo
de origem, o limite de passos por episódio e o número de episódios:

| Rodada | Origem dos episódios | Limite de passos (5 / 10 / 15 m) | Episódios | Seções |
|---|---|---|---|---|
| 1 (`discretizacao_1_fixa/`) | fixa | 200 / 200 / 200 | 3000 | 5.1 a 5.4 |
| 2 (`discretizacao_2_aleatoria/`) | aleatória | 200 / 200 / 200 | 3000 | 5.5 |
| 3 (`discretizacao_3_aleatoria/`) | aleatória | 600 / 300 / 200 (3000 m) | 3000 | 5.6 |
| 4 (`discretizacao_4_fixa/`) | fixa | 600 / 300 / 200 (3000 m) | 3000 | 5.6 |
| 5 (`discretizacao_5_aleatoria/`) | aleatória | 600 / 300 / 200 (3000 m) | 10000 | 5.7 |

Com origem fixa, a política é testada a cada 10 episódios saindo da origem, e "estável" é o episódio a partir do qual
ela sempre fez o caminho ótimo até o fim do treino. Com origem aleatória, ela é testada a cada 50 episódios saindo de
todas as células, e "estável" é a partir de quando todas as células sempre chegaram ao destino.

Os arquivos ficam em `logs/qlearning/discretizacao/`.

### 5.1 Qualidade do grid

| | 5 m | 10 m | 15 m |
|---|---|---|---|
| Estados (células) | 635 | 293 | 186 |
| Rota ótima | 25 passos | 13 passos | 9 passos |
| Comprimento da rota no grid (rota real: 120 m) | 125 m (+4,2%) | 130 m (+8,3%) | 135 m (+12,5%) |
| Distância entre a célula de destino e o destino real | 2,7 m | 4,3 m | 6,5 m |
| Erro de quantização: média / 95% dos pontos abaixo de | 1,3 / 2,5 m | 2,6 / 4,5 m | 4,0 / 7,1 m |
| Células ambíguas (misturam ruas diferentes) | 8 | 8 | 7 |
| Caminhos ótimos diferentes | 2 | 1 | 1 |
| Rota do PPO convertida para o grid | válida e ótima | válida, ótima e igual à do BFS | válida, ótima e igual à do BFS |

### 5.2 Aprendizado com origem fixa (rodada 1, mediana das 10 sementes)

| | 5 m | 10 m | 15 m |
|---|---|---|---|
| Sementes que convergiram para o ótimo | 10/10 | 10/10 | 10/10 |
| Episódios até ficar estável | 250 (220 a 280) | 60 (40 a 60) | 20 (9 sementes em 20, uma em 30) |
| Interações até ficar estável | ≈ 44 mil | ≈ 10,7 mil | ≈ 3,4 mil |
| Nós expandidos pelo BFS | 83 | 41 | 28 |
| Interações do Q-Learning ÷ nós do BFS | ≈ 530× | ≈ 260× | ≈ 120× |
| Estados visitados no treino | 25 a 30% | 37 a 50% | 58 a 73% |
| Tempo de um treino completo | ≈ 0,7 s | ≈ 0,4 s | ≈ 0,3 s |

![Resumo da rodada 1, origem fixa](logs/qlearning/discretizacao/discretizacao_1_fixa/grafico_discretizacao_resumo.png)

![Curvas de aprendizado da rodada 1, origem fixa](logs/qlearning/discretizacao/discretizacao_1_fixa/grafico_discretizacao_aprendizado.png)

### 5.3 Conclusões da rodada com origem fixa

1. **Há uma troca entre resolução e custo de aprendizado.** Passar de 15 m para 5 m reduz o erro de posição cerca de
   3 vezes e o erro de comprimento da rota de 12,5% para 4,2%, mas o Q-Learning passa a precisar de cerca de **13 vezes
   mais interações** para estabilizar.
2. **O que mais pesa é o comprimento da rota, não só o número de estados.** De 15 m para 5 m o número de estados
   aumenta 3,4 vezes, mas o custo aumenta 13 vezes. A recompensa do destino precisa "voltar" até a origem uma
   atualização por vez, e a rota passa de 9 para 25 passos. A execução 2 (seção 4.2, item 4) mostra o mesmo efeito
   diretamente na tabela: até 27 passos do destino os valores convergiram, e além disso ainda não.
3. **Com 15 m, o erro de posição passa da largura de uma faixa** (cerca de 3,5 m): 95% dos pontos ficam a até 7,1 m da
   célula. Para planejar a rota quarteirão por quarteirão isso basta; para dizer onde o carro está na rua, não.
4. **10 m é um meio-termo razoável:** aprende cerca de 4 vezes mais rápido que 5 m e tem cerca de metade do erro de 15 m.
5. **Para este problema, o planejamento clássico é muito mais eficiente que o aprendizado.** Com o mapa conhecido e
   determinístico, o BFS encontra o caminho ótimo expandindo 28 a 83 nós, em cerca de 0,1 ms. O Q-Learning precisa de
   120 a 530 vezes mais interações para chegar ao mesmo caminho. O aprendizado por reforço se justifica quando o modelo
   do ambiente não é conhecido, o que não é o caso aqui. É a diferença de papel entre o Q-Learning (planejar a rota) e
   o PPO (controlar o carro a partir da câmera).
6. **Quanto mais fino o grid, menor a parte dele que o treino com origem fixa visita** (cerca de 28% com 5 m). A
   seção 4 mostra que a origem aleatória resolve isso com 15 m; a seção 5.5 mostra o que acontece com células menores.
7. **O experimento é reproduzível:** rodado três vezes com origem fixa, deu exatamente os mesmos números. Só os tempos
   medidos em segundos variam um pouco, porque dependem da carga do computador no momento. As rodadas 3 e 4 confirmam
   isso de novo: com 15 m, cujo limite continuou em 200 passos, elas repetem exatamente as rodadas 2 e 1.

### 5.4 Cuidados ao ler os resultados

- Com 5 m, o caminho final aparece como "diferente do BFS" em 8 das 10 sementes porque **existem 2 caminhos ótimos**
  de 25 passos: o agente encontrou um deles, e o BFS escolheu o outro. Todos são ótimos.
- No gráfico de aprendizado das rodadas 1 e 2, as curvas de passos/ótimo começam em alturas diferentes (≈ 8 para 5 m,
  ≈ 20 para 15 m) por causa do limite de 200 passos (200/25 = 8 e 200/9 ≈ 22). Com o limite proporcional (rodadas 3 e
  4) elas começam quase na mesma altura (600/25 = 24, 300/13 ≈ 23 e 200/9 ≈ 22). O que importa é a queda até 1.
- A estabilização tem precisão de 10 episódios, porque a política só é testada a cada 10.
- A convergência é medida só a partir da origem fixa, numa única rota. Ela não diz que a política funciona no resto
  do mapa (ver seção 3).
- O "custo" compara interações com o ambiente com nós expandidos pelo BFS: são operações de natureza diferente, e a
  comparação vale como ordem de grandeza.

### 5.5 Rodada 2: origem aleatória

Mesmos grids, sementes, hiperparâmetros e número de episódios da rodada 1; só muda a origem dos episódios. Agora a
política precisa funcionar a partir de **todas** as células, não só da origem.

| | 5 m | 10 m | 15 m |
|---|---|---|---|
| Estados (células) | 635 | 293 | 186 |
| Distância até o destino: média / máxima | 74,5 / 157 passos | 34,0 / 60 passos | 22,4 / 39 passos |
| Sementes em que todas as células chegaram ao destino | **0/10** | **0/10** | **10/10** |
| Episódios até ficar estável (mediana) | — | — | 2575 (2100 a 2800) |
| No fim: células que chegam ao destino (média) | 16,2% (15,0 a 18,1) | 88,2% (84,9 a 90,4) | 100% |
| No fim: células pelo caminho ótimo (média) | 16,1% (14,8 a 17,5) | 87,6% (84,9 a 89,4) | 97,2% (95,1 a 99,5) |
| Sucesso nos últimos 100 episódios de treino | 35% (30 a 43) | 100% | 100% |
| Interações em 3000 episódios (média) | ≈ 524 mil | ≈ 250 mil | ≈ 143 mil |
| ... na rodada 1, com origem fixa | ≈ 136 mil | ≈ 73 mil | ≈ 52 mil |
| Interações até ficar estável ÷ nós do BFS do mapa inteiro | — | — | ≈ 710× |

![Resumo da rodada 2, origem aleatória](logs/qlearning/discretizacao/discretizacao_2_aleatoria/grafico_discretizacao_resumo.png)

![Curvas de aprendizado da rodada 2, origem aleatória](logs/qlearning/discretizacao/discretizacao_2_aleatoria/grafico_discretizacao_aprendizado.png)

**Conclusões:**

1. **Com a origem aleatória, o efeito do tamanho da célula fica muito maior.** Com origem fixa, os três tamanhos
   convergiram em todas as sementes (só mais devagar com células menores). Com origem aleatória, em 3000 episódios só
   15 m aprende o mapa inteiro; 10 m fica em 88% das células e 5 m em 16%. Aprender o mapa inteiro exige experiência
   em cada célula e, ao mesmo tempo, que a recompensa do destino chegue até as células mais distantes. As duas coisas
   pioram com células menores (mais células e mais passos até o destino).
2. **Com 10 m, faltam episódios, não é um limite do método.** A curva de células que chegam ao destino ainda sobe no fim
   do treino (de cerca de 80% no episódio 2500 para 88% no 3000), e o treino já acerta 100% dos episódios. Mais
   episódios provavelmente levariam 10 m a 100%, mas isso não foi testado.
3. **O resultado de 5 m mistura dois efeitos, e não deve ser lido só como "célula pequena demais".** O limite de 200
   passos por episódio é o mesmo para os três tamanhos, mas equivale a percursos diferentes: 1000 m com 5 m e 3000 m com
   15 m. Com 5 m, a distância média até o destino já é de 74,5 passos, e a máxima de 157. Enquanto o agente ainda
   explora, a maioria dos episódios acaba no limite sem chegar ao destino (65% nos últimos 100 episódios), e sem chegar
   não há recompensa para aprender. Para isolar o efeito do tamanho da célula, o limite deveria acompanhar o tamanho da
   célula (por exemplo, a mesma distância em metros: 600 passos com 5 m, 300 com 10 m e 200 com 15 m). É o que as
   rodadas 3 e 4 testam (seção 5.6).
4. **Aprender o mapa custa muito mais que decorar uma rota.** Com 15 m, a política estabiliza a partir da origem em
   cerca de 20 episódios (rodada 1) e a partir de todas as células em cerca de 2575 (rodada 2): cerca de 130 vezes mais.
   O BFS, por sua vez, resolve o mapa inteiro com uma única busca a partir do destino (186 nós com 15 m), cerca de 710
   vezes menos operações que o Q-Learning.
5. **Os 2,8% de células de 15 m fora do caminho ótimo são o mesmo fenômeno da seção 4.2** (item 4): valores ainda
   incompletos nas células mais distantes do destino.
6. **Confere com a execução 2 do treino.** A semente 0 com 15 m é exatamente o mesmo treino da execução 2 (mesmo
   número de interações, 139.746, e o mesmo resultado: 100% das células chegam e 95,1% pelo caminho ótimo).

### 5.6 Rodadas 3 e 4: limite de passos proporcional ao tamanho da célula

Mesmas condições das rodadas 1 e 2, mas com o limite de cada episódio valendo a mesma distância em metros para todos os
tamanhos: 3000 m, ou seja, 600 passos com 5 m, 300 com 10 m e 200 com 15 m (antes eram 200 para todos). Como o limite
de 15 m não mudou, os números de 15 m são idênticos aos das rodadas anteriores; a tabela mostra só 5 m e 10 m.

**Origem aleatória (rodada 2 → rodada 3), média das 10 sementes:**

| | 5 m | 10 m |
|---|---|---|
| Sementes em que todas as células chegaram ao destino | 0/10 → 0/10 | 0/10 → 0/10 |
| No fim: células que chegam ao destino | 16,2% → **48,2%** (47,3 a 48,9) | 88,2% → **92,5%** (89,7 a 95,5) |
| No fim: células pelo caminho ótimo | 16,1% → 48,0% | 87,6% → 91,8% |
| Sucesso nos últimos 100 episódios de treino | 35% → 99% | 100% → 100% |
| Interações em 3000 episódios | ≈ 524 mil → ≈ 975 mil | ≈ 250 mil → ≈ 273 mil |

**Origem fixa (rodada 1 → rodada 4), mediana das 10 sementes:**

| | 5 m | 10 m | 15 m (igual nas duas) |
|---|---|---|---|
| Sementes que convergiram para o ótimo | 10/10 → 10/10 | 10/10 → 10/10 | 10/10 |
| Episódios até ficar estável | 250 → **120** (70 a 140) | 60 → **35** (20 a 60) | 20 |
| Interações até ficar estável | ≈ 44 mil → **≈ 58 mil** | ≈ 10,7 mil → ≈ 9,2 mil | ≈ 3,4 mil |
| Interações do Q-Learning ÷ nós do BFS da rota | ≈ 530× → ≈ 700× | ≈ 260× → ≈ 225× | ≈ 120× |
| Estados visitados no treino (média) | 28% → 53% | 44% → 52% | 64% |
| No fim: células de todo o mapa que chegam ao destino (média, só na rodada 4) | 5,8% | 8,3% | 12,9% |

![Resumo da rodada 3, origem aleatória](logs/qlearning/discretizacao/discretizacao_3_aleatoria/grafico_discretizacao_resumo.png)

![Curvas de aprendizado da rodada 3, origem aleatória](logs/qlearning/discretizacao/discretizacao_3_aleatoria/grafico_discretizacao_aprendizado.png)

![Resumo da rodada 4, origem fixa](logs/qlearning/discretizacao/discretizacao_4_fixa/grafico_discretizacao_resumo.png)

![Curvas de aprendizado da rodada 4, origem fixa](logs/qlearning/discretizacao/discretizacao_4_fixa/grafico_discretizacao_aprendizado.png)

**Conclusões:**

1. **O limite de 200 passos escondia parte do resultado de 5 m, mas não muda a conclusão.** Com a mesma distância em
   metros, as células de 5 m que chegam ao destino triplicaram (16% → 48%) e 10 m subiu de 88% para 92,5%. Mesmo
   assim, só 15 m aprende o mapa inteiro em 3000 episódios, e a ordem 15 m > 10 m > 5 m se mantém: o efeito do tamanho
   da célula é real, não um efeito do limite.
2. **Com o limite resolvido, o que falta a 5 m e 10 m são episódios.** No gráfico de aprendizado da rodada 3, as curvas
   de células que chegam ao destino de 5 m e 10 m ainda sobem em linha reta no episódio 3000. A rodada 5 (seção 5.7)
   mede quantos episódios eles precisam.
3. **Acertar quase todos os episódios no treino não quer dizer ter aprendido a política.** Com 5 m, o treino chega ao
   destino em 99% dos episódios, mas a política gulosa só funciona a partir de 48% das células. No treino, a tabela é
   atualizada a cada passo: quando o agente anda em círculo, o −1 de cada passo derruba o valor daquelas ações e a
   próxima ação ainda não testada (que vale 0) passa a ser a melhor, o que o tira do círculo. Na avaliação, a tabela
   está congelada e o mesmo círculo vira falha (motivo "ciclo"). Por isso, a medida certa de aprendizado é a avaliação
   a partir de todas as células, e não a taxa de sucesso do treino.
4. **Com origem fixa, contar episódios engana quando a duração dos episódios muda.** Com o limite maior, 5 m estabiliza
   em menos da metade dos episódios (250 → 120), mas com cerca de 30% mais interações (44 mil → 58 mil), porque cada
   episódio do começo dura mais. Interações são a medida justa de custo. Com elas, 5 m custa cerca de 17 vezes mais
   que 15 m para estabilizar (antes, 13 vezes). Com 10 m quase nada mudou (cerca de 9 a 11 mil interações).
5. **No gráfico de aprendizado da rodada 4, as curvas de passos/ótimo dos três tamanhos ficam quase sobrepostas.** Com o
   mesmo limite em metros, a fração do caminho ótimo que o agente percorre por episódio cai quase no mesmo ritmo nos
   três tamanhos; a diferença está no início (5 m demora mais para começar a chegar ao destino).
6. **A origem fixa decora a rota em todos os tamanhos, e mais ainda com células menores.** No fim do treino, a política
   só funciona a partir de 5,8% das células com 5 m, 8,3% com 10 m e 12,9% com 15 m. Com 15 m, a semente 0 é o mesmo
   treino da execução 1 (52.437 interações) e dá os mesmos 11,4% da avaliação da seção 3.

### 5.7 Rodada 5: 10000 episódios (origem aleatória, limite proporcional)

Igual à rodada 3, só que com 10000 episódios em vez de 3000. Como as sementes são as mesmas, os primeiros 3000
episódios são idênticos aos da rodada 3 (com 15 m, a convergência de todas as sementes deu exatamente igual).

| | 5 m | 10 m | 15 m |
|---|---|---|---|
| Sementes em que todas as células chegaram ao destino | **0/10** | **10/10** | **10/10** |
| Episódios até ficar estável (mediana) | — | **5200** (4650 a 6000) | 2575 (2100 a 2800) |
| Primeira vez com todas as células chegando (mediana) | — | 4700 (4100 a 5950) | 1875 (1600 a 2150) |
| Interações até ficar estável (mediana) | — | ≈ 353 mil | ≈ 133 mil |
| No fim: células que chegam ao destino (média) | 95,0% (93,8 a 95,7) | 100% | 100% |
| No fim: células pelo caminho ótimo (média) | 93,9% (92,3 a 95,1) | 98,9% (97,6 a 99,7) | 97,2% (95,1 a 99,5) |
| ... com 3000 episódios (rodada 3) | 48,0% | 91,8% | 97,2% |
| Tempo de treino por semente | ≈ 8 s | ≈ 3 s | ≈ 2 s |

![Resumo da rodada 5](logs/qlearning/discretizacao/discretizacao_5_aleatoria/grafico_discretizacao_resumo.png)

![Curvas de aprendizado da rodada 5](logs/qlearning/discretizacao/discretizacao_5_aleatoria/grafico_discretizacao_aprendizado.png)

**Conclusões:**

1. **10 m aprende o mapa inteiro, mas precisa de cerca de 2 vezes mais episódios que 15 m** (mediana de 5200 contra
   2575) e de cerca de 2,7 vezes mais interações (353 mil contra 133 mil). Todas as sementes estabilizaram até o
   episódio 6000.
2. **5 m não aprende o mapa inteiro nem com 10000 episódios.** Chega a 95% das células, ainda subindo devagar (cerca de
   2,5 pontos a cada 1000 episódios no fim). As células que faltam são as mais difíceis (as mais distantes do destino e
   as menos sorteadas), então o ritmo tende a cair ainda mais. Quantos episódios seriam necessários não foi medido.
3. **A ordem dos custos confirma a conclusão do experimento:** com origem aleatória, aprender o mapa inteiro custa cerca
   de 2.600 episódios com 15 m, 5.200 com 10 m e mais de 10.000 com 5 m. Quanto mais fina a célula, mais estados e mais
   passos até o destino, e o custo cresce mais rápido que o número de estados.
4. **Mais episódios não melhoram 15 m.** Com 15 m, a porcentagem de células pelo caminho ótimo ficou praticamente igual
   entre 3000 e 10000 episódios: 8 das 10 sementes não mudaram, uma subiu e outra caiu cerca de 0,5 ponto. É o
   congelamento dos valores descrito na seção 4.2 (item 4), agora confirmado no CARLA.
5. **10 m chegou mais perto do caminho ótimo que 15 m** (98,9% contra 97,2% das células). A diferença é pequena e vem
   de treinos de duração diferente: 10 m estabilizou perto do episódio 5200, e 15 m, perto do 2575. Não indica que
   10 m seja melhor que 15 m para aprender a rota ótima.

**Episódios recomendados para as próximas rodadas do experimento: 10000.** É o que está no arquivo. Esse número basta
para 10 m e 15 m aprenderem o mapa inteiro em todas as sementes, com margem (o pior caso foi 6000). Ele não altera os
resultados de 15 m nem os da origem fixa, que estabilizam antes do episódio 3000. Também custa pouco: a rodada inteira
levou poucos minutos. Para o 5 m, não vale a pena perseguir os 100%: o resultado "mais de 10000 episódios" já basta para
a conclusão. O treino (`treino_agente_qlearning.py`, com células de 15 m) continua com 3000 episódios. Com a semente 0,
ele estabiliza no episódio 2150; nas outras sementes, o pior caso foi 2800, perto do limite.

---

## 6. Próximos passos possíveis

1. **Fechar as células fora do caminho ótimo na origem aleatória:** mais episódios, mais exploração e um decaimento de
   ε mais lento não resolveram na simulação; α = 1 com a tabela iniciada em 500 resolveu (seção 4.2, item 4). Não foi
   implementado, porque o ganho é pequeno (as células já chegam ao destino, só com alguns passos a mais).
2. **Grid com sentido de via:** hoje o agente pode andar na contramão, porque o grid só considera se a célula vizinha é
   rua. Seguir o sentido das faixas deixaria o grid mais realista, mas muda o grid e invalida as tabelas já treinadas.

---

## 7. Como rodar

Com o servidor aberto (`./carla_0.9.13/CarlaUE4.sh -RenderOffScreen -quality-level=Low`, na raiz do repositório),
de dentro de `carla_gym/casos_teste/Q-Learning/` e com o ambiente `ic_carla_rl` ativo:

```bash
python treino_agente_qlearning.py --origem aleatoria   # nova execução N, com origem sorteada a cada episódio
python treino_agente_qlearning.py --origem fixa        # nova execução N, sempre da origem do PPO
python treino_agente_qlearning.py                      # sem --origem: vale o ORIGEM_ALEATORIA do arquivo
python avaliar_agente_qlearning.py                     # avalia a tabela mais recente: CSV, mapa e 5 episódios animados
python experimento_discretizacao_qlearning.py --origem aleatoria   # nova rodada N do experimento (ou --origem fixa)
```

No experimento, o limite de passos por episódio é escolhido pela constante `LIMITE_PROPORCIONAL` no topo do arquivo
(`True`: 3000 m para todos os tamanhos; `False`: 200 passos para todos, como nas rodadas 1 e 2). O experimento roda
10000 episódios (`EPISODIOS`), e o treino, 3000.

A numeração é automática e única para os dois modos, e o modo vai no nome dos arquivos
(`q_table_carla_2_aleatoria.npz`, `qlearning_2_aleatoria.csv`, `mapa_avaliacao_q_table_carla_2_aleatoria.png`...).
Para escolher uma tabela específica, como as de `treinos_antigos/`, use a opção 2 no `main()` do script de avaliação.
