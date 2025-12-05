import os
import csv
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from envs.robot_env import RobotArmEnv

# ----------------------------
# Папки и файлы
# ----------------------------
LOG_DIR = "./tensorboard/"
MODEL_DIR = "./models_saved/"
MODEL_FILE = os.path.join(MODEL_DIR, "ppo_robot.zip")
CSV_FILE = os.path.join(MODEL_DIR, "training_log.csv")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ----------------------------
# CSV логирование
# ----------------------------
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "dist_to_target"])  # заголовок

class CSVLoggerCallback(BaseCallback):
    def __init__(self, csv_file, verbose=0):
        super().__init__(verbose)
        self.csv_file = csv_file
        self.episode_num = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        if infos and rewards:
            info = infos[0]
            reward = rewards[0]
            # фиксируем эпизод, если закончился
            if info.get("terminated") or info.get("truncated"):
                self.episode_num += 1
                dist = info.get("dist", 0.0)
                with open(self.csv_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([self.episode_num, reward, dist])
        return True

# ----------------------------
# Создание среды
# ----------------------------
def make_env():
    return RobotArmEnv(render=False)

if __name__ == "__main__":
    env = make_vec_env(make_env, n_envs=1)

    # ----------------------------
    # Загрузка или создание модели
    # ----------------------------
    if os.path.exists(MODEL_FILE):
        print("Loading existing model:", MODEL_FILE)
        model = PPO.load(MODEL_FILE, env=env, learning_rate=5e-5, tensorboard_log=LOG_DIR)
    else:
        print("No model found – creating new model.")
        model = PPO(
            "CnnPolicy",
            env,
            verbose=1,
            tensorboard_log=LOG_DIR
        )

    # ----------------------------
    # Обучение с callback
    # ----------------------------
    csv_callback = CSVLoggerCallback(CSV_FILE)
    try:
        model.learn(total_timesteps=300_000, reset_num_timesteps=False, callback=csv_callback)
    except KeyboardInterrupt:
        print("Training interrupted.")

    # ----------------------------
    # Сохранение модели
    # ----------------------------
    model.save(MODEL_FILE)
    print("Model saved:", MODEL_FILE)
    env.close()
