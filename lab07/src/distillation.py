import csv
from statistics import median

import torch
import torch.nn.functional as F

from common import (
    CNN, accuracy, count_parameters, latency_ms, load_data, make_baseline, set_seed, size_kb
)

T = 4
ALPHA = 0.5
EPOCHS = 5


def distillation_loss(student_logits, teacher_logits, labels):
    student_log = F.log_softmax(student_logits / T, dim=1)
    teacher_log = F.log_softmax(teacher_logits / T, dim=1)
    kl = (student_log.exp() * (student_log - teacher_log)).sum(dim=1).mean()
    return ALPHA * F.cross_entropy(student_logits, labels) + (1 - ALPHA) * T ** 2 * kl


def train_student(train, validation, teacher=None):
    set_seed()
    student = CNN(16, 32, 64)
    images, labels = train
    optimizer = torch.optim.Adam(student.parameters(), lr=0.001)

    for epoch in range(1, EPOCHS + 1):
        student.train()
        order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(42 + epoch))
        for batch in order.split(128):
            logits = student(images[batch])
            if teacher is None:
                loss = F.cross_entropy(logits, labels[batch])
            else:
                with torch.no_grad():
                    teacher_logits = teacher(images[batch])
                loss = distillation_loss(logits, teacher_logits, labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch}/{EPOCHS}: val_acc={accuracy(student, validation):.4f}", flush=True)
    return student


train, validation, test = load_data()
teacher = make_baseline()
teacher.load_state_dict(torch.load("lab07/checkpoints/baseline.pt"))
teacher.eval()

print("=== Student without teacher ===")
plain = train_student(train, validation)
print("\n=== Student with teacher ===")
distilled = train_student(train, validation, teacher)

torch.save(plain.state_dict(), "lab07/checkpoints/student_plain.pt")
torch.save(distilled.state_dict(), "lab07/checkpoints/student_distilled.pt")

models = {"teacher": teacher, "student_plain": plain, "student_distilled": distilled}
latency_ms(teacher)
rounds = [{name: latency_ms(model) for name, model in models.items()} for _ in range(5)]

print()
with open("lab07/results/distillation.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["model", "test_accuracy", "parameters", "size_kb", "latency_ms"])
    for name, model in models.items():
        row = [
            name, f"{accuracy(model, test):.4f}", count_parameters(model),
            f"{size_kb(model):.1f}", f"{median(result[name] for result in rounds):.4f}",
        ]
        writer.writerow(row)
        print(f"{name}: accuracy={row[1]}, parameters={row[2]}, size={row[3]} KB, latency={row[4]} ms")