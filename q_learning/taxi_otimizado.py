import gymnasium as gym
import numpy as np
import random
import time

# --- FASE 1: TREINO (Sem interface gráfica) ---
env_treino = gym.make("Taxi-v4")
q_table = np.zeros([env_treino.observation_space.n, env_treino.action_space.n])

alpha = 0.1
gamma = 0.6
epsilon = 0.1

print("Treinando 10.000 episódios em background...")

for i in range(10000):

    state, info = env_treino.reset()
    terminated, truncated = False, False
    
    while not (terminated or truncated):

        if random.uniform(0, 1) < epsilon:
            action = env_treino.action_space.sample()
        else:
            action = np.argmax(q_table[state])
            
        next_state, reward, terminated, truncated, info = env_treino.step(action)
        
        old_value = q_table[state, action]
        next_max = np.max(q_table[next_state])
        q_table[state, action] = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)
        
        state = next_state

env_treino.close()
print("Treino concluído! Abrindo a interface para 10 simulações consecutivas.\n")

# --- FASE 2: TESTE (10 simulações com interface gráfica) ---
env_teste = gym.make("Taxi-v4", render_mode="human")

for simulacao in range(1, 11):

    # Reseta o ambiente
    state, info = env_teste.reset()
    terminated, truncated = False, False
    passos = 0
    
    while not (terminated or truncated):

        action = np.argmax(q_table[state]) 
        state, reward, terminated, truncated, info = env_teste.step(action)
        passos += 1
        
        time.sleep(0.3) 
        
    print(f"Simulação {simulacao}/10 concluída: Passageiro entregue em {passos} passos.")
    
    time.sleep(1.5) 

env_teste.close()
print("\nTodas as 10 simulações foram concluídas com sucesso!")