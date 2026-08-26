[English](#english) | [Русский](#русский)

---

# <a id="english"></a>Real vs AI Image Detector

A PyTorch image classifier for detecting AI-generated images, with an emphasis on generalization to previously unseen data sources.

## Why source-aware evaluation matters

A random image-level split produced excellent test metrics but did not reflect real-world performance: images from different datasets have distinct compression, resolution, and preprocessing artifacts. To measure this domain shift, the current pipeline keeps complete data sources in separate train, validation, and test splits.

The dataset contains approximately 146,000 images collected from multiple sources. The primary cross-source validation set is the fully unseen `AI-face-detection-Dataset`; the `test` source is used only for the final evaluation.

## Training pipeline

- ImageNet-pretrained ResNet18 with a two-class classification head.
- Two-stage transfer learning: classifier-head training followed by full fine-tuning.
- Source/class-balanced sampling to prevent the largest dataset from dominating batches.
- Domain-randomization with crop, color, blur, noise, JPEG compression, and rescaling augmentations.
- ImageNet normalization and mixed-precision CUDA training.
- Perceptual-hash audit for duplicate and cross-split leakage detection.
- Early stopping and checkpoint selection by cross-source validation ROC-AUC.
- Validation-only decision-threshold calibration using Youden's J statistic.
- Per-source diagnostics, probability distributions, confident-error visualization, and optional leave-one-source-out evaluation.

## Results

The metrics below are from the source-aware experiment with seed `42`. The decision threshold (`0.1737`) was selected only on validation.

| Split | Images | Accuracy | Balanced accuracy | ROC-AUC | PR-AUC | AI F1 |
|---|---:|---:|---:|---:|---:|---:|
| Unseen-source validation | 3,203 | 0.7790 | 0.7834 | 0.8583 | 0.7480 | 0.6922 |
| Final test | 20,000 | 0.9311 | 0.9311 | 0.9916 | 0.9914 | 0.9349 |

On cross-source validation, ROC-AUC improved from `0.1991` in the original baseline to `0.8583`. The remaining gap between validation and test demonstrates that source-domain generalization is still the harder problem.

## Repository structure

- `notebooks/train.ipynb` - recommended source-aware training, evaluation, diagnostics, and inference pipeline.
- `prepare_data.py` - dataset download and extraction through the Yandex Disk API.
- `dataset.py`, `train.py`, `predict.py` - lightweight original baseline scripts kept for comparison.
- `datasphere-project.yaml` - Yandex DataSphere project configuration.

## Running the experiment

The notebook is designed for Kaggle, Yandex DataSphere, or a local CUDA environment. Kaggle already provides the main scientific Python dependencies.

```bash
git clone https://github.com/emergreq/ai-image-detector.git
cd ai-image-detector
pip install -r requirements.txt
jupyter notebook notebooks/train.ipynb
```

Run all notebook cells in order. The default configuration performs the main source-aware experiment. Leave-one-source-out training is implemented but disabled by default because it trains several additional models; enable it with `RUN_LOSO = True`.

Generated datasets, model weights, pHash caches, and training outputs are excluded from Git.

---

# <a id="русский"></a>Детектор AI-изображений

Классификатор изображений на PyTorch для распознавания AI-генерации с акцентом на обобщение на ранее невидимые источники данных.

## Зачем нужна проверка по источникам

Случайное разделение отдельных изображений давало отличные метрики на test, но плохо отражало реальную работу модели: разные датасеты отличаются сжатием, разрешением и preprocessing-артефактами. Поэтому текущий pipeline целиком разделяет источники между train, validation и test.

Датасет содержит около 146 000 изображений из нескольких источников. Основной cross-source validation полностью состоит из невиданного `AI-face-detection-Dataset`, а источник `test` используется только для финальной оценки.

## Pipeline обучения

- Предобученный на ImageNet ResNet18 с классификационной головой на два класса.
- Двухэтапный transfer learning: обучение classifier head, затем fine-tuning всей сети.
- Балансировка sampler одновременно по источнику и классу.
- Domain-randomization: crop, изменение цвета, blur, noise, JPEG-сжатие и масштабирование.
- ImageNet-нормализация и mixed-precision обучение на CUDA.
- Проверка perceptual hash для поиска дубликатов и пересечений между split.
- Early stopping и выбор checkpoint по ROC-AUC на cross-source validation.
- Калибровка decision threshold только на validation методом Youden J.
- Метрики по каждому источнику, распределения вероятностей, визуализация уверенных ошибок и опциональный leave-one-source-out эксперимент.

## Результаты

Метрики получены в source-aware эксперименте с seed `42`. Порог (`0.1737`) был выбран только на validation.

| Split | Изображения | Accuracy | Balanced accuracy | ROC-AUC | PR-AUC | AI F1 |
|---|---:|---:|---:|---:|---:|---:|
| Validation на невиданном источнике | 3 203 | 0.7790 | 0.7834 | 0.8583 | 0.7480 | 0.6922 |
| Финальный test | 20 000 | 0.9311 | 0.9311 | 0.9916 | 0.9914 | 0.9349 |

На cross-source validation ROC-AUC вырос с `0.1991` у исходного baseline до `0.8583`. Сохраняющийся разрыв между validation и test показывает, что обобщение между источниками остаётся более сложной задачей.

## Структура репозитория

- `notebooks/train.ipynb` - основной source-aware pipeline обучения, оценки, диагностики и инференса.
- `prepare_data.py` - скачивание и распаковка данных через API Яндекс.Диска.
- `dataset.py`, `train.py`, `predict.py` - облегчённые исходные baseline-скрипты, сохранённые для сравнения.
- `datasphere-project.yaml` - конфигурация проекта Yandex DataSphere.

## Запуск эксперимента

Ноутбук рассчитан на Kaggle, Yandex DataSphere или локальную CUDA-среду. В Kaggle основные библиотеки для анализа данных уже установлены.

```bash
git clone https://github.com/emergreq/ai-image-detector.git
cd ai-image-detector
pip install -r requirements.txt
jupyter notebook notebooks/train.ipynb
```

Запускайте ячейки ноутбука последовательно. Конфигурация по умолчанию выполняет основной source-aware эксперимент. Leave-one-source-out реализован, но выключен по умолчанию, поскольку обучает несколько дополнительных моделей; для запуска установите `RUN_LOSO = True`.

Датасеты, веса модели, pHash-кэш и результаты обучения исключены из Git.
