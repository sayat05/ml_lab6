import matplotlib.pyplot as plt
import csv

CSV_FILE = "./models_saved/training_log.csv"

episodes = []
rewards = []
distances = []

with open(CSV_FILE, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        episodes.append(int(row["episode"]))
        rewards.append(float(row["reward"]))
        distances.append(float(row["dist_to_target"]))

# --- График награды ---
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(episodes, rewards, label="Reward")
plt.xlabel("Эпизод")
plt.ylabel("Награда")
plt.title("Обучение агента: награда")
plt.grid(True)
plt.legend()

# --- График дистанции до цели ---
plt.subplot(1, 2, 2)
plt.plot(episodes, distances, color="orange", label="Dist to Target")
plt.xlabel("Эпизод")
plt.ylabel("Дистанция")
plt.title("Обучение агента: дистанция до цели")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
