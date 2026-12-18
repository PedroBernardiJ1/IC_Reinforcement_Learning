# PPO no CARLA: mudanças no código e execução 1

Referência de comparação: o código do commit `be441f7` (com ele foram treinadas as execuções antigas 6, 7 e 8,
hoje em `treinos_antigos/`). O código novo é o do commit `e5ca6b4`.
Todos os resultados abaixo foram obtidos no CARLA 0.9.13 real (Town01), em dezembro de 2026.

---

## 1. O problema

O PPO resolve um problema de **controle do carro a partir da câmera**, ao contrário do Q-Learning, que planeja a
rota num grid:

- **Rota:** a mesma do Q-Learning. Sai do ponto de spawn 0 e segue 120 m pela pista, passando pela curva de 90° do
  cruzamento em "T". Há 7 checkpoints intermediários, um a cada 15 m.
- **Observação:** as 4 últimas imagens da câmera frontal, empilhadas, para a rede perceber movimento.
- **Ação:** só o volante, contínuo entre −1 e 1. A velocidade é mantida em 20 km/h por um controlador P do próprio
  ambiente.
- **Decisão:** a cada 0,1 s (2 ticks do CARLA), com 50 s simulados no máximo por episódio.
- **Recompensa:**
  - +1 por metro de progresso na rota, +15 por checkpoint e +500 ao chegar ao destino;
  - custos por tempo, por afastamento do eixo da faixa e por variação brusca do volante;
  - −20 ao sair da faixa e −30 ao colidir.

  Tudo é multiplicado por 0,1, para o critic não ser dominado pelo bônus de chegada.
- **Fim de episódio por saída de faixa:** o carro sai da faixa quando passa de 2,0 m do eixo na reta ou de 3,5 m dentro
  do cruzamento.
- **Hiperparâmetros:** `CnnPolicy`, learning rate 2e-4, `n_steps` 2048, `batch_size` 256, 10 épocas, γ = 0,99,
  `ent_coef` = 0 e `log_std_init` = −1. O desvio-padrão inicial da exploração é, portanto, de cerca de 0,37 no volante.
  Depois da execução 1, o `ent_coef` passou para 0,005 (seção 5).

**Nada disso foi alterado** em relação ao `be441f7`. Recompensas, limites, rota e hiperparâmetros são os mesmos,
então a execução 1 é diretamente comparável com as antigas.

---

## 2. O que mudou no código

### 2.1 Organização

| Antes | Agora |
|---|---|
| Parâmetros do ambiente repetidos no treino e na avaliação | `config_ppo.py` guarda os parâmetros num lugar só, e treino e avaliação leem dali |
| Avaliação: um script só, que repetia o mesmo episódio | `avaliar_agente_PPO.py` (demonstração visual) e `avaliar_checkpoints_PPO.py` (avaliação em lote), com as funções comuns em `avaliacao_ppo.py` |
| Treinos antigos misturados com os novos | Treinos antigos em `checkpoints/ppo/treinos_antigos/` e `logs/ppo/treinos_antigos/`. A numeração recomeçou do 1 |

### 2.2 Treino (`treino_agente_PPO.py`)

1. **Semente (`SEMENTE = 0`).** Fixa os pesos iniciais da rede e o sorteio das ações. O CARLA não é 100%
   determinístico, então a semente não reproduz um treino bit a bit, mas remove a maior fonte de variação.
2. **Metadados por execução (`logs/ppo/ppo_N.json`).** Cada execução guarda:
   - os parâmetros do ambiente e os hiperparâmetros;
   - um "segmento" por trecho de treino, com início, fim, status, modelo salvo, commit do git, arquivos alterados e
     não commitados, e versões de Python, SB3, torch, Gymnasium e numpy.

   A avaliação usa esse JSON para recriar o ambiente exatamente como foi treinado.
3. **Retomada (`RETOMAR_DE`).** Se o CARLA cair, o treino continua a mesma execução: mesmo número, mesmo CSV e mesmo
   JSON. Os episódios jogados depois do checkpoint usado na retomada (e antes da queda) são de uma política descartada.
   Eles ficam no CSV, mas saem dos gráficos.
4. **Saída limpa.** Com Ctrl+C ou qualquer erro, o script:
   - salva o modelo (`_interrompido`);
   - fecha o segmento no JSON com o status;
   - fecha o ambiente;
   - gera os gráficos.
5. **`APENAS_PLOTAR_EXECUCAO`** refaz os gráficos a partir do CSV, sem abrir o CARLA.
6. **Gráficos:** foi incluído o painel do erro lateral médio, e o eixo x passou a ser passos de treino (não episódios).

### 2.3 Ambiente (`carla_env.py`)

1. **Métricas de qualidade da direção** no CSV do Monitor, que só medem e não entram na recompensa:
   - erro lateral médio e máximo;
   - variação média do volante;
   - tempo simulado;
   - `passo_global`, que permite emendar a curva de um treino retomado.
2. **Largada perturbada e clima** via `options` do `reset`: deslocamento lateral, giro do carro e preset de clima. Só
   a avaliação usa isso. Sem `options`, o episódio é idêntico ao do treino.
3. **Sincronia da câmera.** Antes, o ambiente pegava a próxima imagem da fila, que podia ser de um frame atrasado. Agora
   ele espera a imagem do frame que acabou de ser simulado, descartando as atrasadas, com um timeout de 10 s. Sem o
   timeout, um servidor travado congelava o treino.
4. O clima original é restaurado no `close()`.

### 2.4 Avaliação

`avaliar_checkpoints_PPO.py` avalia **todos os checkpoints** de uma execução com a política determinística, em 7
condições de largada (`CENARIOS_AVALIACAO`):

| Condição | O que muda |
|---|---|
| nominal | nada: é o episódio do treino |
| lateral_esq/dir_0.5m | largada 0,5 m para o lado |
| yaw_esq/dir_5graus | carro girado 5° na largada |
| chuva / por_do_sol | clima `WetCloudyNoon` / `ClearSunset` |

O CARLA síncrono é praticamente determinístico: repetir o episódio nominal 5 vezes dá 5 vezes o mesmo resultado.
Variar a largada e o clima é o que separa uma política que **segue a pista** de uma que **decorou o caminho**. A
avaliação é retomável: os pares (checkpoint, condição) que já estão no CSV são pulados. Rodar o script de novo com
todos os pares já avaliados só refaz o resumo e o gráfico, sem abrir o CARLA.

O gráfico tem 4 painéis:
1. taxa de sucesso;
2. **distância percorrida**: média das condições, pior condição e nominal, com a linha do objetivo;
3. erro lateral;
4. variação do volante.

A distância foi acrescentada depois da execução 1, porque é a métrica que separa checkpoints que têm 0% de sucesso. O
melhor checkpoint é escolhido por: maior sucesso, depois maior distância média, depois menor erro lateral.

---

## 3. Execução 1: resultado

Treino de 350.000 passos, semente 0, de 00:04 a 08:25 de 18/12/2026 (8,3 h, cerca de 42 mil passos por hora, 2.723
episódios). O treino terminou normalmente (status `concluido`, commit `e5ca6b4` sem alterações pendentes).

**O agente não aprendeu a rota: 0 sucessos em 2.723 episódios.**

![Evolução do treino da execução 1](logs/ppo/grafico_ppo_1.png)

| Passos de treino | Episódios | Distância média | Checkpoints | Erro lateral médio | Sucesso |
|---|---|---|---|---|---|
| 0–25k | 237 | 47,0 m | 2,6 | 0,70 m | 0% |
| 25–50k | 197 | 57,4 m | 3,5 | 0,48 m | 0% |
| 50–75k | 191 | 59,1 m | 4,0 | 0,47 m | 0% |
| 100–125k | 191 | 59,3 m | 4,0 | 0,42 m | 0% |
| 200–225k | 192 | 59,0 m | 3,9 | 0,46 m | 0% |
| 325–350k | 191 | 59,5 m | 3,9 | 0,43 m | 0% |

### 3.1 O que aconteceu

1. **O agente aprendeu bem a reta e parou na curva.** Em 50 mil passos, quase todos os episódios já chegavam ao 4º
   checkpoint (60 m) e saíam da faixa logo depois, a 59–60 m, com erro lateral máximo de cerca de 3,6 m. Isso é logo
   acima do limite de 3,5 m do cruzamento: **o carro sai pela curva do "T"**.
2. **Daí em diante, 300 mil passos não mudaram nada.** A distância ficou parada em 59–60 m, e 98% dos episódios
   terminaram por `fora_da_faixa`. A única melhora foi na reta: o erro lateral caiu de 0,70 m para cerca de 0,40 m, e
   a variação do volante caiu de 0,066 para 0,048.
3. **A recompensa se estabilizou num ótimo local.** Andar 59 m e sair da faixa rende cerca de +7,8 (escalado):
   progresso e 4 checkpoints, menos o −2 da saída. O bônus de +50 da chegada **nunca foi visto**, porque nenhum
   episódio chegou ao destino. Para o PPO, não existe gradiente apontando para "fazer a curva".

### 3.2 A exploração colapsou

O desvio-padrão do volante (`log_std` da política) foi lido direto de cada checkpoint salvo:

| Passos | ppo_1 (atual) | ppo_6 (antigo, deu certo) |
|---|---|---|
| 25k | 0,34 | 0,34 |
| 50k | 0,31 | 0,33 |
| 75k | 0,28 | 0,32 |
| 100k | 0,25 | 0,32 |
| 200k | 0,17 | — |
| 350k | **0,09** | — |

Com `ent_coef = 0`, nada impede o desvio-padrão de encolher. Enquanto o agente está preso num ótimo local, o PPO
fica cada vez mais "confiante" nele, e o ruído que poderia levar o carro a contornar a curva por acaso diminui a cada
atualização. **Depois de uns 100 mil passos, a chance de sair desse platô era praticamente nula**, e o resto do treino
só refinou a reta.

### 3.3 Comparação com a execução antiga 6

A execução 6 (código `be441f7`, sem semente, mesmos hiperparâmetros e recompensas) partiu do zero e deu certo:

| | ppo_6 (antigo) | ppo_1 (atual) |
|---|---|---|
| Distância média, 0–10k passos | 39,1 m | 38,8 m |
| Distância média, 20–30k passos | 56,5 m | 55,1 m |
| Primeiro sucesso | 32.778 passos | nunca |
| Média móvel de 20 ep. ≥ 90% | 75.156 passos | nunca |
| Sucesso, 75–100k passos | 95% | 0% |

Até uns 30 mil passos, **as duas curvas são praticamente iguais**: a mesma barreira em cerca de 57 m. A diferença é
que a execução 6 conseguiu contornar a curva por acaso aos 32 mil passos, quando a exploração ainda era alta. Depois
disso o +50 da chegada entrou no aprendizado e, em 40 mil passos, ela foi para 95%. A execução 1 nunca teve esse
primeiro sucesso.

**Conclusão:** a configuração atual depende de sorte para aprender a curva. Ela funciona se o primeiro sucesso
aparecer antes de a exploração encolher, e falha se não aparecer. Uma execução só, em qualquer dos dois sentidos, não
diz se a configuração é boa. O código já recomenda treinar a configuração final com 3 sementes.

Há uma diferença de código entre as duas execuções que mexe no treino: a sincronia da câmera (seção 2.3, item 3).
Antes, a rede podia receber uma imagem de um frame atrasado. Não há indício de que isso explique a diferença, porque as
curvas são iguais até os 30 mil passos. Ainda assim, ela fica registrada.

---

## 4. Avaliação por checkpoints

Foram avaliados os 15 modelos salvos (14 checkpoints e o final) nas 7 condições, com a política determinística (sem
o ruído de exploração), num total de 105 episódios. Os resultados estão em `logs/ppo/avaliacao_ppo_1.csv`.

![Avaliação dos checkpoints da execução 1](logs/ppo/grafico_avaliacao_ppo_1.png)

**Nenhum episódio chegou ao destino.** Foram 103 saídas de faixa e 2 colisões, ambas no pôr do sol. Sem o ruído de
exploração, a política faz exatamente o que fazia no treino: sai na curva do "T", com erro lateral máximo de
3,6–3,8 m.

Os episódios de sucesso valem 0% em todas as condições, mas a **distância percorrida** separa as condições:

| Condição | Distância média (15 modelos) | Comportamento |
|---|---|---|
| nominal | 59,7 m | sempre até a curva |
| lateral ±0,5 m | 59,8 m | corrige o deslocamento e chega à curva, igual à nominal |
| yaw direita 5° | 59,6 m | igual à nominal |
| yaw esquerda 5° | 56,2 m | igual à nominal, exceto o checkpoint de 200k (6 m) |
| chuva | 37,3 m | instável: 55–60 m em alguns checkpoints, 10–20 m em outros (nos 4 últimos, 11–15 m) |
| pôr do sol | 31,6 m | 10–31 m até 250k, cerca de 60 m de 275k a 325k e depois cai de novo (39–47 m, com colisão) |

**Conclusões:**

1. **Na reta, a rede segue a pista e não só decora o caminho.** Largar 0,5 m para o lado ou girado 5° não muda o
   resultado: ela corrige e volta ao mesmo trajeto. Esse é o teste de "aprendeu × decorou" que a avaliação por
   condições foi feita para responder.
2. **A rede não generaliza para outro visual.** Com chuva ou pôr do sol, ela sai da faixa ainda na reta, muitas vezes
   antes dos 20 m. Ela treinou só com o clima padrão, então a CNN aprendeu a reagir àquela aparência da pista. Isso
   piora no fim do treino: com chuva, os 4 últimos checkpoints não passam de 15 m. É sinal de que a rede fica mais
   especializada no visual de treino à medida que o desvio de exploração encolhe.
3. **Com 0% em todos, o "melhor checkpoint" depende do critério de desempate.** Na primeira versão do script, o
   desempate era pelo menor erro lateral médio, e o escolhido foi o de 100k por diferenças de centímetros. Agora o
   desempate é primeiro pela distância média percorrida (painel 2 do gráfico), e o escolhido é o de 250k (55,0 m).
   Isso também diz pouco: a condição nominal fica em 59–61 m em todos, e o que muda a média é o quanto cada
   checkpoint aguenta o clima diferente.

Antes de olhar para o clima, o primeiro problema a resolver é a curva. Generalizar para outro clima é um passo
posterior, por exemplo treinando com climas variados.

---

## 5. Próximos passos

Em ordem de custo e benefício:

1. **Exploração que não colapsa: `ent_coef` = 0,005 (já aplicado no `HIPERPARAMETROS_PPO`).** As execuções antigas
   mostram o efeito de cada valor no desvio-padrão do volante:

   | Execução | `ent_coef` | Desvio do volante: início → ~100k passos |
   |---|---|---|
   | antigas 1 e 2 | 0 | 0,95 → 0,41 |
   | antigas 3 e 4 | 0,01 | 1,0 → 0,9–1,1 (não encolhe; em uma delas cresce) |
   | antiga 5 | 0,005 | 1,0 → 0,87 |
   | nova 1 | 0 | 0,37 → 0,25 (0,09 em 350k) |

   Com 0,01 o volante continua tão aleatório quanto no começo, que é o "ruído demais" do comentário antigo. Com 0
   a exploração colapsa (seção 3.2). Com 0,005 o desvio cai devagar.

   O termo de entropia empurra o `log_std` com a mesma força em qualquer valor do desvio. Começando de 0,37 (e não
   mais de 1,0), o esperado é que ele fique perto de 0,3 por muito mais tempo.

   Para comparar com a execução 1, a próxima execução usa **a mesma semente 0**, então a única diferença é o
   `ent_coef`.
2. **Parar cedo um treino preso.** Se não houver nenhum sucesso até 100 mil passos, a execução dificilmente sai do
   platô. Basta interromper (Ctrl+C) e trocar a semente ou a configuração. Nesta execução, isso teria economizado
   cerca de 6 horas.
3. **3 sementes por configuração** (0, 1 e 2), com 150 mil passos cada. A execução 6 chegou a 95% em 75 mil, e 150
   mil passos levam cerca de 3,6 h no ritmo atual. Com isso, o relatório pode dizer "aprende em X de 3 sementes" em
   vez de depender de uma execução.
4. **Se ainda assim travar na curva:** fazer a largada mais perto do cruzamento em parte dos episódios (currículo).
   Assim a curva aparece desde o começo do treino, e não só depois de a reta estar dominada.

---

## 6. Como rodar

Com o servidor aberto (`./carla_0.9.13/CarlaUE4.sh -RenderOffScreen -quality-level=Low`, na raiz do repositório),
a partir de `carla_gym/` e com o ambiente `ic_carla_rl` ativo:

```bash
python casos_teste/PPO/treino_agente_PPO.py          # nova execução N (ou retoma, se RETOMAR_DE estiver definido)
python casos_teste/PPO/avaliar_checkpoints_PPO.py    # avalia todos os checkpoints da execução mais recente (CSV + gráfico)
python casos_teste/PPO/avaliar_agente_PPO.py         # demonstração visual do modelo mais recente nas 7 condições
```

As opções ficam no topo de cada script, não no terminal:
- **Treino:** `SEMENTE`, `TOTAL_STEPS`, `FREQ_CHECKPOINT` e `HIPERPARAMETROS_PPO`; `RETOMAR_DE` para continuar uma
  execução; `APENAS_PLOTAR_EXECUCAO` para refazer gráficos.
- **Avaliação:** `RUN_ID` e `CENARIOS`.
- **Ambiente:** os parâmetros compartilhados ficam em `config_ppo.py`.
