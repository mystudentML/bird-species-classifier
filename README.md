# 🐦 Bird Species Classifier (ResNet-50)

> ⚠️ **Disclaimer:**  
> The outputs of this project — including the trained model, source code and web interface are provided **strictly for educational and research purposes only**. They are not final product or service, have not undergone any testing.

> ⚠️ **Отказ от ответственности:**  
> Результаты проекта, включая обученную модель, программынй код и веб-интерфейс, предназначены **исключительно для образовательных и исследовательских целей**. Они не являются  конечным продуктом или услугой и не проходили различные испытания.


**Учебный проект: исследуется применение метода обучения ***Transfer Learning*** для классификации по изображению (525 видов птиц) на базе модели ***ResNet-50*** в условиях локального ПК.**


## ✅ Протестировать проект
Можно [в Google Colab](https://colab.research.google.com/drive/10OcNWJgg5UfcSxX903sW8qa14uBcxNsj).


## 🌐 Интерактивная документация (Jupyter Book)
Полное описание проекта, анализ этапов и графики доступны [в книге](https://mystudentml.github.io/bird-species-classifier/book/00_intro.html).


## 🌍 Актуальность и проблематика
Птицы являются чувствительными **биоиндикаторами** состояния экосистемы. Внедрение моделей машинного обучения в качестве системы **«второго мнения»** (second opinion) позволяет:
- **Снизить когнитивную нагрузку** на специалистов;
- **Оперативно обрабатывать большие объемы данных** с фотоловушек и полевых наблюдений.


## 🚀 Обзор проекта   
**Используемые метрики:** 
1. **Top-1 Accuracy** 
2. **Top-5 Accuracy** 
3. **Macro F1-Score** 

**Этапы проекта:**
1. **EDA:** Подготовка и разведка данных.  
2. **Linear Probing:** Заморозка backbone и обучение только классификатора.  
3. **Fine-tuning:** Разморозка блока `layer4` для адаптации признаков.  
4. **Pseudo-labeling:** Использование неразмеченных данных для стабилизации обучения.  
5. **Финальный анализ результатов:** Сравнительная таблица, Кривые обучения, Grad-CAM.  


## 🤖 Модель  
Архитектура `ResNet-50` PyTorch:  
https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html


## 📦 Данные
Дата сет `bird-species-dataset` (Hugging Face)  
🔗 https://huggingface.co/datasets/yashikota/birds-525-species-image-classification  

**Размер дата сета:**  
- Исходные Parquet-файлы: **~1.88 ГБ**;  
- Извлечённые изображения на диске: **~1.9 ГБ**;  
- Общий размер папки `data/`: **~3.8 ГБ**.  

**Состав:**  
89 885 изображений, 526 классов (525 уникальных названий + 1 дубликат `ID 381`).


## 📂 Структура проекта
```text
bird-species-classifier/
├── book/                  # Исходники Jupyter Book (ноутбуки с этапами)
│   ├── _static/           # Скриншоты для книги
│   ├── figures/           # Графики проекта
│   ├── 00_intro.ipynb
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_finetuning.ipynb
│   ├── 04_pseudo_labeling.ipynb
│   ├── 05_analysis.ipynb
│   └── 06_gradio.ipynb
├── src/                   # Исходный код (модули)
│   ├── data/
│   ├── models/
│   ├── training/
│   └── metrics/
├── logs/                  # История обучения (JSON)
├── data/                  # Дата сет (исключены из Git)
├── checkpoints/           # Веса моделей (исключены из Git)
├── _config.yml            # Конфигурация Jupyter Book
├── _toc.yml               # Оглавление книги
├── requirements.txt       # Зависимости (CPU)
├── requirements-cuda.txt  # Зависимости (CUDA)
├── PROJECT_STATUS.md      # Прогресс и результаты этапов
└── README.md              # Этот файл
```

## 🎯 Результаты этапов  
[PROJECT_STATUS.md](PROJECT_STATUS.md)


## ⚖️ Веса проекта
[Google Диск, 216.5 МБ](https://drive.google.com/file/d/1qH_DlO9uGPDdsGxOw58bGOFB6WDSWp2p/)


## 🛠️ Используемая локальная конфигурация для проекта
1. OS: MS Windows 11
2. IDE: MS Visual Studio Code
3. GPU: RTX 5070 Ti (16 GB)
4. CPU: AMD Ryzen7 9800x3d
5. NVMe: PCI5


## 🛠️ Локальный запуск
1. Клонируйте репозиторий: `git clone [URL]`
2. Установите зависимости: `pip install -r requirements.txt`  
   * Проект на локальном ПК с NVIDIA RTX использует PyTorch 2.11, который официально поддерживает Python 3.10–3.14.
   * Поскольку на Python 3.14.7 стандартная установка через pip может не подхватить CUDA-сборку, для GPU NVIDIA RTX используйте `requirements-cuda.xt`
3. Следуйте инструкциям "01_eda.ipynb" - дата сет скачается и распакуется в соответствующие папки проекта. 


## ⚖️ Лицензия
* **Проекта:** [MIT License](LICENSE).