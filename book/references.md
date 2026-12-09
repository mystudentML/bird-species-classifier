# References

If you use this project for your own purposes, please cite the following works:

## 📚 Библиография

Если вы используете этот проект в своих целях, пожалуйста, цитируйте следующие работы:

## 🔗 Источники данных и кода

1. Датасет Bird Species (Hugging Face)  
🔗 https://huggingface.co/datasets/yashikota/birds-525-species-image-classification  
Именно отсюда были скачаны Parquet-файлы (89 885 изображений).  

```bibtex
@misc{yashikota_birds525,
  author       = {yashikota and Piosenka, Gerald},
  title        = {birds-525-species-image-classification (Mirror of Kaggle BIRDS 525 SPECIES)},
  year         = {2024},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/yashikota/birds-525-species-image-classification}},
  note         = {Original dataset by Gerald Piosenka on Kaggle (removed in 2025). Accessed: 2026-12-07}
}
```
Оригинальный Датасет Bird Species (kaggle) удален в 2025 году. 
```bibtex
@misc{piosenka_birds525,
  author       = {Piosenka, Gerald},
  title        = {BIRDS 525 SPECIES - IMAGE CLASSIFICATION},
  year         = {2023},
  publisher    = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/datasets/gpiosenka/100-bird-species}},
  note         = {Dataset removed from Kaggle; archived mirror available at \url{https://huggingface.co/datasets/yashikota/birds-525-species-image-classification}}
}
```
⚖️ CC0 1.0 Universal (Public Domain)


2. **Архитектура ResNet-50 (PyTorch)**  
   Модель взята из официальной библиотеки `torchvision` (класс `models.resnet50`).  
   🔗 [https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)

```bibtex
@inproceedings{he2016deep,
  title={Deep residual learning for image recognition},
  author={He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle={Proceedings of the IEEE conference on computer vision and pattern recognition},
  pages={770--778},
  year={2016}
}
```

## ⚖️ Лицензия проекта
[MIT License](../LICENSE).