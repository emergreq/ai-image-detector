[🇬🇧 English](#english) | [🇷🇺 Русский](#русский)

---

# <a id="english"></a>Real vs AI Image Classifier

This project features a Convolutional Neural Network (CNN) built on **PyTorch**, trained to classify images into two categories: real photographs and AI-generated artwork.

## Project Overview

- **Architecture:** Transfer Learning using a pre-trained `ResNet18` backbone.
- **Dataset:** 120,000 images in total. The model automatically balances the classes (50/50) during initialization to prevent bias toward the larger class.
- **Development Environment:** Yandex DataSphere / Local PC with CUDA support.

## Project Structure

- `prepare_data.py` — Handles automated dataset download and extraction via Yandex Disk API.
- `dataset.py` — Contains the `RealVsAiDataset` class (inherits from `torch.utils.data.Dataset`) for image loading, class balancing, and preprocessing.
- `train.py` — The core training pipeline utilizing the Adam optimizer and CrossEntropy loss.
- `predict.py` — A CLI script for inference (testing user-provided images directly from the terminal).

## Installation & Usage

**1. Clone the repository and install dependencies:**

```bash
git clone <your-repository-link>
cd <project-folder-name>
pip install -r requirements.txt
```

**2. Download and prepare the dataset:**
The script will automatically fetch the 1.18 GB dataset archive via the API and extract it into the correct directory structure:

```bash
python prepare_data.py
```

**3. Run the training pipeline (Optional):**
It is highly recommended to use a GPU (CUDA) for training. The trained model weights will be automatically saved as `real_vs_ai_model.pth`:

```bash
python train.py
```

** Fast Track: Use the Pre-trained Model**
If you want to skip the training process and see the model in action immediately, you can download the ready-to-use weights:

1. Download `real_vs_ai_model.pth` directly from [Yandex Disk](https://disk.yandex.ru/d/NqtbqYHHL9QC4g).
2. Place the downloaded `.pth` file in the root directory of this project.
3. Proceed directly to Step 4.

**4. Test an image (Inference):**
Place any test image in the project root folder and run the following command in your terminal:

```bash
python predict.py test_image.jpg
```

## Notes

Dataset folders (`unpacked_images/`, `dataset_download/`) and heavy model weight files (`.pth`) are excluded from this repository via `.gitignore` following industry best practices.

---

# <a id="русский"></a>Real vs AI Image Classifier

Этот проект представляет собой сверточную нейросеть на базе **PyTorch**, обученную классифицировать изображения на два класса: настоящие фотографии и изображения, сгенерированные искусственным интеллектом.

## О проекте

- **Архитектура:** Transfer Learning на базе предобученной `ResNet18`.
- **Датасет:** 120 000 изображений. Модель автоматически балансирует классы (50/50), чтобы избежать переобучения на доминирующий класс.
- **Среда разработки:** Yandex DataSphere / локальный ПК с поддержкой CUDA.

## Структура проекта

- `prepare_data.py` — автоматическое скачивание и распаковка датасетов через API Yandex Disk.
- `dataset.py` — класс `RealVsAiDataset` (наследуется от `torch.utils.data.Dataset`) для загрузки, балансировки и трансформации изображений.
- `train.py` — полный цикл обучения модели с использованием оптимизатора Adam и функции потерь CrossEntropy.
- `predict.py` — скрипт для инференса (проверки пользовательских изображений через консоль).

## Установка и запуск

**1. Клонируйте репозиторий и установите зависимости:**

```bash
git clone <ссылка-на-ваш-репозиторий>
cd <название-папки>
pip install -r requirements.txt
```

**2. Загрузите данные:**
Скрипт автоматически скачает 1.18 ГБ данных и распакует их в нужную структуру.

```bash
python prepare_data.py
```

**3. Запустите обучение (по желанию):**
Для обучения настоятельно рекомендуется использовать GPU (CUDA). Веса обученной модели автоматически сохранятся в файл `real_vs_ai_model.pth`.

```bash
python train.py
```

** Быстрый старт: Готовая модель**
Если вы не хотите тратить время на обучение и хотите сразу проверить нейросеть в деле, вы можете использовать готовые веса:

1. Скачайте файл `real_vs_ai_model.pth` напрямую с [Яндекс.Диска](https://disk.yandex.ru/d/NqtbqYHHL9QC4g).
2. Положите скачанный файл `.pth` в главную папку этого проекта.
3. Переходите сразу к Шагу 4.

**4. Проверьте любую картинку (Инференс):**
Положите тестовую картинку в папку с проектом и выполните команду в терминале:

```bash
python predict.py test_image.jpg
```

## Заметки

Файлы с датасетами (`unpacked_images/`) и тяжелые веса модели (`.pth`) не загружаются в этот репозиторий, так как добавлены в `.gitignore` согласно лучшим практикам разработки.
