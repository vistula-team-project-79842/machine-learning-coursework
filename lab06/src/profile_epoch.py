import csv
import sys

from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function

from model import CNN
from train import load_config, make_loaders, make_optimizer, set_seed

config_path = sys.argv[1] if len(sys.argv) > 1 else "lab06/config.yaml"
config = load_config(config_path)
set_seed(config["seed"])

train_loader, _, _, shuffle_generator = make_loaders(config)
shuffle_generator.manual_seed(config["seed"] + 1)

model = CNN()
optimizer = make_optimizer(config, model)
loss_function = nn.CrossEntropyLoss()
model.train()

phases = ["data_loading", "forward", "backward", "optimizer_step"]

with profile(activities=[ProfilerActivity.CPU]) as profiler:
    batches = iter(train_loader)
    while True:
        with record_function("data_loading"):
            try:
                images, labels = next(batches)
            except StopIteration:
                break

        with record_function("forward"):
            outputs = model(images)
            loss = loss_function(outputs, labels)

        with record_function("backward"):
            loss.backward()

        with record_function("optimizer_step"):
            optimizer.step()
            optimizer.zero_grad()

averages = profiler.key_averages()
events = {event.key: event for event in averages}
times_ms = {phase: events[phase].cpu_time_total / 1000 for phase in phases}
total_ms = sum(times_ms.values())

rows = []
for phase in phases:
    share = 100 * times_ms[phase] / total_ms
    rows.append([phase, f"{times_ms[phase]:.1f}", f"{share:.1f}"])
    print(f"{phase}: {times_ms[phase]:.1f} ms ({share:.1f}%)")
print(f"Total: {total_ms:.1f} ms")

with open("lab06/results/profile_breakdown.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["phase", "cpu_time_ms", "share_percent"])
    writer.writerows(rows)

with open("lab06/results/profile_top_operations.txt", "w", encoding="utf-8") as file:
    file.write(averages.table(sort_by="cpu_time_total", row_limit=20))