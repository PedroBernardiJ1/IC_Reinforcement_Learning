import gymnasium as gym
import numpy as np
import random
import time

# O ambiente é ativado
env = gym.make("Taxi-v4", render_mode="human")

# Inicializa a Q-Table (zerada)
q_table = np.zeros([env.observation_space.n, env.action_space.n])

alpha = 0.1
gamma = 0.6
epsilon = 0.1

num_episodios = 15

print(f"Iniciando {num_episodios} episódios visuais de treinamento...")

for i in range(1, num_episodios + 1):

    state, info = env.reset()
    epochs, penalties = 0, 0
    terminated, truncated = False, False
    
    while not (terminated or truncated):

        # O táxi decide se explora uma rota nova ou usa o que já aprendeu
        if random.uniform(0, 1) < epsilon:

            action = env.action_space.sample()

        else:

            action = np.argmax(q_table[state])
            
        # A própria chamada do step() já redesenha a janela gráfica do Pygame
        next_state, reward, terminated, truncated, info = env.step(action)
        
        # Equação de Bellman
        old_value = q_table[state, action]
        next_max = np.max(q_table[next_state])
        new_value = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)
        q_table[state, action] = new_value
        
        if reward == -10:
            penalties += 1
            
        state = next_state
        epochs += 1

    # Imprime no terminal o progresso
    print(f"Episódio {i}/{num_episodios} concluído em {epochs} passos (Penalidades: {penalties})")
    
    # Pausa de 1 segundo entre os episódios
    time.sleep(1)

print("\nTreinamento visual finalizado!")
time.sleep(2)
env.close()
