import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
import random

class RealVsAiDataset(Dataset):
    """
    Класс для загрузки датасета классификации реальных и сгенерированных изображений.
    """
    def __init__(self, root_dir, transform=None, balance=True):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # Папки, в которых лежат сгенерированные изображения
        ai_folders = ['fake', 'ai', 'aiartdata']
        
        real_paths = []
        fake_paths = []
        
        # Собираем пути ко всем изображениям
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']:
            for img_path in self.root_dir.rglob(ext):
                parent_folder = img_path.parent.name.lower()
                if parent_folder in ai_folders:
                    fake_paths.append(img_path)
                else:
                    real_paths.append(img_path)
        
        # Балансировка классов (чтобы сеть не переобучалась на бОльший класс)
        if balance:
            min_count = min(len(real_paths), len(fake_paths))
            random.seed(42) # Фиксируем сид для воспроизводимости
            real_paths = random.sample(real_paths, min_count)
            fake_paths = random.sample(fake_paths, min_count)
            
        # Формируем итоговые списки
        for p in real_paths:
            self.image_paths.append(p)
            self.labels.append(0) # 0 = Реальное фото
            
        for p in fake_paths:
            self.image_paths.append(p)
            self.labels.append(1) # 1 = AI генерация

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            # Обязательная конвертация в RGB на случай ЧБ или RGBA картинок
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # Если файл битый, просим загрузчик взять случайную другую картинку
            new_idx = random.randint(0, len(self.image_paths) - 1)
            return self.__getitem__(new_idx)
            
        if self.transform:
            image = self.transform(image)
            
        return image, label