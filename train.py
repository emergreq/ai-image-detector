import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

# Импортируем наш собственный класс из файла dataset.py
from dataset import RealVsAiDataset

# --- НАСТРОЙКИ (ГИПЕРПАРАМЕТРЫ) ---
BATCH_SIZE = 16
EPOCHS = 2
LR = 0.0001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "unpacked_images"

def main():
    print(f"[*] Вычислительное устройство: {DEVICE}")

    # 1. Трансформации
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # 2. Подготовка данных
    print("[*] Индексация датасета...")
    dataset = RealVsAiDataset(root_dir=DATA_DIR, transform=train_transform, balance=True)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 3. Настройка архитектуры (Transfer Learning)
    print("[*] Загрузка архитектуры ResNet18...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # Меняем последний слой на 2 класса
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)
    model.to(DEVICE)

    # 4. Функция потерь и оптимизатор
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 5. Цикл обучения
    print("\n>>> НАЧИНАЕМ ОБУЧЕНИЕ 🚀")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc=f"Эпоха {epoch+1}/{EPOCHS}")
        
        for images, labels in progress_bar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            # Обнуляем градиенты
            optimizer.zero_grad()
            
            # Прямой проход
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Обратный проход и шаг оптимизатора
            loss.backward()
            optimizer.step()
            
            # Статистика
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Обновление прогресс-бара
            cur_loss = running_loss / (total / BATCH_SIZE)
            cur_acc = (correct / total) * 100
            progress_bar.set_postfix(loss=f"{cur_loss:.4f}", accuracy=f"{cur_acc:.2f}%")

    # 6. Сохранение весов
    print("\n[+] Обучение завершено!")
    torch.save(model.state_dict(), "real_vs_ai_model.pth")
    print("[+] Модель успешно сохранена в 'real_vs_ai_model.pth'")

if __name__ == '__main__':
    main()