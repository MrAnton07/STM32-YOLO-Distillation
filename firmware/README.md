# Прошивка STM32H743 и схема подключения

Камера OV7670 снимает кадр 320×240 в RGB565. STM32H743VIT6 поворачивает его, уменьшает до 120×160, запускает собственную свёрточную сеть и рисует зелёные рамки на ST7789. Сеть обучена с нуля на предсказаниях YOLOv8l-face. Во время работы плата автономна. Определение личности в эту версию не входит.

![Стенд](images/preview.jpg)

В сборке по умолчанию используются INT8, повторное использование буферов и DSP-инструкции Cortex-M7. На нашем стенде поиск лиц вместе с подготовкой входа занял 56 мс, полный цикл обновления экрана — 192 мс. На 285 фотографиях FDDB сеть нашла 340 из 542 лиц. Для маленьких лиц лучше показала себя доступная в проекте YuNet.

- [Обучение с нуля, контрольный опыт и экспорт весов](../ml/README.md)
- [Установка инструментов для замеров и проверка через ST-Link](../tools/README.md)
- [Качество, профилирование, ограничения и исходные замеры](../results/README.md)

## Сборка и прошивка

Проверено в Windows x64 со STM32CubeIDE 2.1.1 и GNU Tools for STM32 14.3.rel1. Установите [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) с драйвером ST-Link и [Git](https://git-scm.com/download/win). Веса обеих сетей уже находятся в `Core/Inc`. Для сборки достаточно IDE.

```powershell
git clone https://github.com/MrAnton07/STM32-YOLO-Distillation.git
cd STM32-YOLO-Distillation/firmware
```

1. В CubeIDE выберите File → Import → General → Existing Projects into Workspace. Укажите папку `firmware` с файлом `.project` и выберите `H743_Vision`. Используйте отдельную папку workspace. Сохраните имеющиеся настройки и исходники без перегенерации из `.ioc`.
2. Выберите Project → Build Configurations → Set Active → Release, затем Build Project. Результат — `Release/H743_Vision.elf`. Внешняя память не нужна.
3. Подключите SWDIO, SWCLK, GND, опорное напряжение и NRST адаптера ST-Link. Предварительно сохраните текущую прошивку. Пример PowerShell использует утилиту из CubeIDE. При отдельной установке [STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html) задайте путь к его CLI.

```powershell
$ide = 'C:\ST\STM32CubeIDE_2.1.1\STM32CubeIDE'
$cli = (Get-ChildItem "$ide/plugins/*/tools/bin/STM32_Programmer_CLI.exe").FullName
$backup = "backup-$(Get-Date -Format yyyyMMdd-HHmmss).bin"
& $cli -c port=SWD mode=HOTPLUG -u 0x08000000 0x200000 $backup
if ($LASTEXITCODE -ne 0 -or (Get-Item $backup).Length -ne 2097152) { throw 'Backup failed' }
& $cli -c port=SWD mode=UR -d Release/H743_Vision.elf -v -rst
```

Последняя команда заменяет прошивку. После сброса на экране должен появиться видеопоток. Для отката используйте `& $cli -c port=SWD mode=UR -d $backup 0x08000000 -v -rst` с путём к сохранённому файлу.

## Подключение стенда

STM32H743VIT6 с HSE 25 МГц, общая земля, логические уровни 3,3 В. [Схема выводов](images/H743_config.png).

| Узел | Линии модуля | Выводы STM32 в том же порядке |
|---|---|---|
| OV7670 | SCL, SDA | PB6, PB9 с подтяжкой каждой линии к 3,3 В через 1 кОм |
| OV7670 | VSYNC, HSYNC, PCLK, MCLK | PB7, PA4, PA6, PA8 |
| OV7670 | D0…D7 | PC6, PC7, PC8, PC9, PE4, PD3, PE5, PE6 |
| OV7670 | RST, PWDN | PD7, PB5 |
| ST7789V 2,4″ | SCK, MOSI, DC, RST | PA5, PA7, PD13, PD12 |
| ST7789V | CS | На стенде PB12 с подтяжкой вниз, дисплей выбран постоянно |
| ST7789V | BLK | PA15 для управления подсветкой через логический вход или драйвер |

Проверьте питание конкретных модулей. При пустом экране проверьте CS и подсветку, при отсутствии кадров — синхронизацию камеры и подтяжки I²C. Счётчик ошибок доступен в `face_stats`.

## Выбор детектора

В [detector_config.h](Core/Inc/detector_config.h) установите `USE_STUDENT=0` для YuNet с подгонкой рамок. Для собственной сети используйте `USE_STUDENT=1`. После смены варианта выполните Clean и Build. Для воспроизведения экспериментов с памятью и скоростью удобнее [скрипт вариантов](../tools/README.md).
