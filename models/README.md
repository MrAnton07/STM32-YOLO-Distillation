# Веса обученных сетей

Оба файла содержат только `state_dict` одной архитектуры [network()](../ml/student.py) после 2 600 шагов с зерном 743. В них нет фотографий и состояния оптимизатора.

| Файл | Цели для обучения | Порог детекции |
|---|---|---:|
| [student.pt](student.pt) | Рамки YOLOv8l-face с весом по уверенности | 0,40 |
| [control.pt](control.pt) | Ручная разметка FDDB, вес 1 | 0,35 |

Для повторного экспорта установите зависимости и выполните `ml/fddb.py` по [инструкции обучения](../ml/README.md). Для калибровки активаций требуются первые 128 изображений из `run/train.npy`. Команды ниже выполняются в PowerShell из корня проекта и копируют веса в каталог эксперимента. Если вы уже обучили собственные версии, предварительно сохраните их отдельно.

```powershell
$py = '.\.venv\Scripts\python.exe'
Copy-Item models/student.pt,models/control.pt run/
& $py ml/export_student.py
& $py ml/export_student.py --control
& $py ml/build_host.py --student-only
& $py ml/benchmark.py --student-only
& $py ml/build_host.py --control
& $py ml/control.py
& $py ml/per_image.py
```

Сопоставьте `run/per_image.csv` с [опубликованными счётчиками](../results/per_image.csv). Сравнение использует порядок изображений из `ml/fddb.py`. Для сборки на STM32 в [firmware/Core/Inc](../firmware/Core/Inc) уже есть объединённые с BatchNorm коэффициенты FP32 и INT8 основной сети.
