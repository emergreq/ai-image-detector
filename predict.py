import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F
import argparse

def predict_image(image_path, model_path="real_vs_ai_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Загружаем пустую архитектуру
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 2)
    
    # 2. Подгружаем твои обученные веса
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except FileNotFoundError:
        print(f"[-] Ошибка: Файл с весами '{model_path}' не найден! Сначала запусти train.py")
        return

    model = model.to(device)
    model.eval() # Перевод в режим предсказания

    # 3. Трансформации
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # 4. Обработка картинки
    try:
        img = Image.open(image_path).convert('RGB')
    except FileNotFoundError:
        print(f"[-] Ошибка: Картинка '{image_path}' не найдена!")
        return

    img_tensor = transform(img).unsqueeze(0).to(device)

    # 5. Вердикт нейросети
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)[0]
        predicted_class = torch.argmax(probabilities).item()
        
    classes = ["Реальное фото", "AI-сгенерировано"]
    confidence = probabilities[predicted_class].item() * 100
    
    print("\n" + "="*40)
    print(f"Файл: {image_path}")
    print(f"Вердикт: {classes[predicted_class]}")
    print(f"Уверенность сети: {confidence:.2f}%")
    print("="*40 + "\n")

if __name__ == '__main__':
    # Настраиваем чтение аргументов из консоли
    parser = argparse.ArgumentParser(description="Проверка картинки на AI (Real vs Fake)")
    parser.add_argument("image", type=str, help="Путь к картинке для проверки")
    args = parser.parse_args()
    
    predict_image(args.image)