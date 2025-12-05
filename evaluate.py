# evaluate.py
import time
import os
from stable_baselines3 import PPO
from envs.robot_env import RobotArmEnv

MODEL_PATH = "./models_saved/ppo_robot.zip"

def run_eval(episodes=5, max_steps=500):
    env = RobotArmEnv(render=True)
    model = PPO.load(MODEL_PATH)

    for ep in range(episodes):
        obs, info = env.reset()
        total_reward = 0.0
        for t in range(max_steps):
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            time.sleep(1.0 / 60.0)  # slow down for visualization
            if done:
                print(f"Episode {ep} finished at step {t}, total_reward={total_reward:.3f}, info={info}")
                break
        else:
            print(f"Episode {ep} reached max steps, total_reward={total_reward:.3f}")
    env.close()

if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print("Model not found, train first.")
    else:
        run_eval()
