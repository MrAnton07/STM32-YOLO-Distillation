# Обучение и оценка

Команды выполняются из корня проекта в PowerShell, кроме указанного ниже примера для Linux. Для запуска готовой прошивки эти шаги можно пропустить.

Готовые веса и порядок повторной оценки без обучения приведены в [описании моделей](../models/README.md).

## Окружение

Установите [Python 3.10 x64](https://www.python.org/downloads/), [MSYS2](https://www.msys2.org/) и в терминале UCRT64 выполните `pacman -S mingw-w64-ucrt-x86_64-gcc`. В PowerShell добавьте `C:\msys64\ucrt64\bin` в PATH или используйте уже установленный 64-битный MinGW-w64. Мы использовали CPU, OpenCV 4.11, NumPy 1.26.4 и PyTorch 2.9.1.

```powershell
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"
gcc --version
py -3.10 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r ml/requirements.txt
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $py ml/download.py
```

`download.py` сверяет SHA-256 всех файлов в `data/`. При обрыве повторите запуск. При ошибке контрольной суммы проверьте источник и имеющийся файл. Данные и модели сторонних авторов используются на их условиях.

- [YOLOv8l-face, релиз 1.0.1](https://github.com/lindevs/yolov8-face/releases/tag/1.0.1) размечает фотографии.
- [FDDB в формате прямоугольников](https://github.com/tomasz-lewicki/fddb-boxes/tree/be2f162ec9d0e9cf7e660cd41c26e06a1429df56) даёт изображения и эталонные рамки, полученные из аннотаций лиц. Мы считаем метрики прямоугольников, без официального протокола эллипсов FDDB.
- [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) и [Penn-Fudan](https://www.cis.upenn.edu/`jshi/ped_html/) нужны для сравнения с первым вариантом проекта. См. [лицензию YuNet](LICENSE-YuNet).

## Собственная CNN

```powershell
& $py ml/fddb.py
& $py ml/student.py
& $py ml/export_student.py
```

`fddb.py` удаляет точные дубликаты по SHA-256. Первые четыре байта хеша в big-endian по модулю 10 задают dev (0), test (1) и train (2–9). В каждом разделе YOLO получает мозаики до 9 фото, по 212×212 в полотне 640×640. Порог 0,35, NMS 0,45. Центр рамки определяет фотографию. Координаты пересчитываются на вход 120×160 с сохранением пропорций. Мозаика ускоряет разметку и ограничивает разрешение учителя. Оценка YOLO относится к этому режиму.

`student.py` инициализирует все слои случайно, seed 743. В обычном режиме читает только `train.npy` и `train_teacher.json`. Из 2 300 фото получено 4 440 псевдорамок до аугментации. Сеть получает один канал серого, нормированный как x/128 − 1. Шесть блоков Conv 3×3 + BatchNorm + ReLU дают 8, 12, 16, 24, 32, 32 канала с шагами 2, 2, 2, 1, 1, 1. Свёртка 1×1 возвращает сетку 15×20×5. После слияния BatchNorm остаётся 22 537 весов и смещений.

Ячейка с шагом 8 кодирует вероятность лица, два смещения центра и логарифмы ширины и высоты относительно 24 пикселей. При конфликте берём более уверенный ответ учителя. После преобразований отбрасываем рамки высотой менее 8 пикселей и центры вне кадра.

Для вероятности p и уверенности учителя q положительная ячейка даёт −q(1−p)² ln p, фон даёт −p² ln(1−p). К сумме добавляем 2q × Smooth L1 по четырём координатам при β=0,25 для каждой положительной ячейки. Делитель — максимум из 1 и суммы q. Это дистилляция по выходным рамкам и уверенности. Внутренние признаки учителя не используются.

Обучение занимает 2 600 шагов по 24 фото с возвращением. AdamW и OneCycleLR с максимумом 0,003, горизонтальное отражение, масштаб 0,55–1,65, сдвиги, яркость и контраст. Результат — `run/student.pt`. Экспорт объединяет BatchNorm со свёрткой. Симметричное INT8-квантование весов использует максимум модуля для каждого выходного канала, для активаций — перцентиль 99,995 по первым 128 обучающим фото. Сумматор INT32, пересчёт масштаба и выходные значения FP32.

## Проверка ученика без YuNet

Если нужен только эксперимент с собственной сетью, при установке используйте `ml/download.py --student-only`. После подготовки FDDB, обучения и экспорта выполните из корня проекта следующие команды.

```powershell
& $py ml/build_host.py --student-only
& $py ml/benchmark.py --student-only
```

Получится `run/student_metrics.json`. Ключ `--bundled` у сборщика позволяет оценить опубликованные коэффициенты сразу после `ml/fddb.py` без обучения и экспорта. Для воспроизведения полного сравнения ниже сначала выполните `ml/download.py` без дополнительных ключей.

## Сравнение с YuNet и проверка C-кода

```powershell
& $py ml/distill.py data/teacher.onnx data/yunet.onnx data/PennFudanPed.zip run
New-Item -ItemType Directory -Force run/base | Out-Null
& $py ml/export_int8.py data/yunet.onnx run run/base/face_model.inc --baseline
& $py ml/export_int8.py data/yunet.onnx run run/face_model.inc
& $py ml/build_host.py
& $py ml/evaluate.py run/base.dll run
& $py ml/evaluate.py run/detector.dll run
& $py ml/benchmark.py
```

В YuNet меняются только конечные фильтры координат для шагов 8 и 16. Для них найдено 1 367 и 322 совпадения с YOLO при IoU ≥ 0,5. На шаге 32 нашлось одно совпадение при минимуме 12, поэтому фильтр сохранил исходные параметры. Взвешенная гребневая регрессия штрафует отклонение от исходных весов. `evaluate.py` оценивает совпадение с учителем на Penn-Fudan, `benchmark.py` сверяет все варианты с ручной разметкой FDDB.

`build_host.py --bundled` берёт собственную CNN из `firmware/Core/Inc` вместо свежего экспорта. Для обеих YuNet всё равно нужны файлы из `run`. Проверка DSP на ПК эмулирует парные операции в C. Скрипт проверяет точное совпадение всех рамок и оценок трёх вариантов INT8. См. `run/metrics.json` и [протокол](../results/README.md).

## Контрольное обучение по ручной разметке

```powershell
& $py ml/student.py --control
& $py ml/export_student.py --control
& $py ml/build_host.py --control
& $py ml/control.py
```

Этот опыт использует те же фото train и случайное зерно, ручные рамки с q=1 и собственный порог по dev. Результаты лежат в `run/control.json`, веса — в `run/control.pt` и `run/control/`. Контрольные веса отделены от основной сети.

## Перенос после переобучения

Сравните результаты, скопируйте `run/student_int8.inc` и `run/student_fp32.inc` в `firmware/Core/Inc/` и проверьте `STUDENT_THRESHOLD` в `detector_config.h` по `run/metrics.json` или `run/student_metrics.json`. Выполните Clean и Release в CubeIDE. Для повторной сборки точной версии из эксперимента оставьте включённые в репозиторий веса. Даже при фиксированном seed вычисления могут зависеть от CPU и версий библиотек.

## Исследование B+ на ПК

[Результаты и ограничения](../results/bplus/README.md). Потребуются Python 3.10, пакеты из раздела об окружении и GCC. Команды для Linux из корня проекта в подготовленном окружении. Для Windows используйте соответствующий интерпретатор PowerShell. Если FDDB уже подготовлен, начните с `bplus_train.py`. Для этого сравнения достаточно встроенной YuNet после подгонки.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python ml/download.py --student-only
.venv/bin/python ml/fddb.py
.venv/bin/python ml/bplus_train.py --threads 1
.venv/bin/python ml/bplus_eval.py
.venv/bin/python ml/bplus_report.py
PYTHONPATH=ml .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python results/check.py
```

- Обучение создаёт 27 пар `.pt` и `.csv` в `run/bplus/`. Допустим параллельный запуск с непересекающимися комбинациями `--names` и `--seeds`. Готовые веса пропускаются. Для нового опыта используйте пустой `run/bplus/`. Один поток PyTorch на процесс может дать другие результаты, чем пять потоков исходного обучения.
- Оценка проверяет журналы до шага 2600 и фиксирует пороги, выбор и SHA-256 в `run/bplus/selection.json` перед test. Изменение зафиксированного выбора останавливает запуск. Предсказания пишутся в `run/bplus/predictions.json`, экспорт для проверки C — в `run/bplus/export/`. Для повторной оценки с сохранёнными весами и журналами всех запусков пропустите обучение.
- `bplus_eval.py` и `bplus_report.py` обновляют `results/bplus/`, отчёт также копирует выбранный `state_dict` в [models/bplus.pt](../models/bplus.pt). Он загружается в `student.network()`. Порог берите из `selection.json` по ключу `runs["<winner>-743"]["threshold"]`. Исходные веса и прошивка сохраняются.
- Для пересчёта таблиц и графиков без данных FDDB, обучения и сборки C выполните только `.venv/bin/python ml/bplus_report.py --from-counts`. Команда проверяет соответствие архива `matched.json.gz` файлу `selection.json` перед перезаписью производных CSV и SVG. После новой оценки сначала создайте актуальный архив командой `.venv/bin/python ml/bplus_report.py`.

## Повторная проверка H1

[Результаты H1 и протокол](../results/h1/README.md). Для пересчёта по готовым архивам выполните из корня проекта только `.venv/bin/python ml/h1_report.py`. Нужны пакеты ML. Скрипт проверяет контрольные суммы архивов, выбор и счётчики, затем обновляет `summary.csv`, `contrasts.csv`, `groups.csv` и `contrasts.svg` в обеих сериях. Данные FDDB, веса и GCC для этого шага не нужны.

Для нового опыта в Linux подготовьте FDDB командами `download.py --student-only` и `fddb.py` из раздела B+. Используйте отдельную копию проекта с пустыми каталогами `run/h1/`, `results/h1/main/` и `results/h1/holdout/`. Сохраните исходные результаты B+ в `results/bplus/`. Мы использовали Python 3.10.12, PyTorch 2.9.1+cpu, NumPy 1.26.4, OpenCV 4.11 и GCC 11.4.0.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python ml/h1_train.py
.venv/bin/python ml/h1_eval.py
.venv/bin/python ml/h1_report.py
```

`h1_train.py` проверяет до 15 пар весов и журналов из `run/bplus/`. Без них он обучит все 111 моделей с нуля. Готовые модели H1 с проверенными файлами пропускаются. Состав повторно использованных моделей и разбиение фиксируются в `run/h1/manifest.json`. Перед оценкой `h1_eval.py` сохраняет выбор по dev в `selection.json` каждой серии. При расхождении с зафиксированным выбором запуск останавливается.
