import gymnasium as gym
import numpy as np
import random

# Instancia o ambiente
env = gym.make("Taxi-v4")

q_table = np.zeros([env.observation_space.n, env.action_space.n])

alpha = 0.1
gamma = 0.6
epsilon = 0.1

print("Treinando com Action Masking... O agente não perderá tempo tentando atravessar paredes!")

for i in range(1, 10001):
    state, info = env.reset()
    terminated, truncated = False, False

    while not (terminated or truncated):

        # Mascara de ações válidas fornecida pelo ambiente neste estado
        action_mask = info["action_mask"]

        if random.uniform(0, 1) < epsilon:

            # 2sample() recebe a máscara e sorteia APENAS ações válidas
            action = env.action_space.sample(action_mask)
        else:
            # Para explorar a Q-Table, bloqueamos as ações inválidas com -infinito.
            # Assim, o np.argmax nunca escolherá uma ação ilegal por engano.
            masked_q_values = np.where(action_mask == 1, q_table[state], -np.inf)
            action = np.argmax(masked_q_values)

        next_state, reward, terminated, truncated, info = env.step(action)

        # Equação de Bellman
        old_value = q_table[state, action]
        next_max = np.max(q_table[next_state])
        q_table[state, action] = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)

        state = next_state

print("Treinamento finalizado de forma extremamente otimizada!")
env.close()