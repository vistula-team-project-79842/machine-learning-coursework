MAXIMUM_DROP = -0.08


def test_accuracy_on_fixed_images(client, info, test_set):
    images, labels = test_set
    assert len(labels) == 1000
    correct = 0
    for image, label in zip(images, labels):
        response = client.post("/predict", json={"image": image.tolist()})
        correct += response.json()["prediction"] == label
    accuracy = correct / len(labels)
    threshold = info["lab8_test_accuracy"] - MAXIMUM_DROP
    print(f"accuracy={accuracy:.4f}, threshold={threshold:.4f}")
    assert accuracy >= threshold