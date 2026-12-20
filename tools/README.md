# Измерения на STM32H743

Используйте [установку CubeIDE и Release из инструкции к плате](../firmware/README.md) и Python 3.10. Для графической проверки кадров понадобятся также [зависимости ML](../ml/README.md). Закройте отладочные сессии, освободите ST-Link. Все команды запускаются из корня проекта в PowerShell.

```powershell
$ide = 'C:\ST\STM32CubeIDE_2.1.1\STM32CubeIDE'
$cli = (Get-ChildItem "$ide/plugins/*/tools/bin/STM32_Programmer_CLI.exe").FullName
$py = '.\.venv\Scripts\python.exe'
& $cli -l st-link
& $py tools/variants.py --ide $ide
```

`variants.py` использует объектные файлы после чистой сборки Release и отдельно компилирует детектор. Для каждого варианта он создаёт ELF и BIN в `run/` и выводит секции ELF. `.face_arena` показывает рабочую память детектора. Размер BIN учитывает всю прошивку.

| Имя | Конфигурация |
|---|---|
| fp32 | FP32, общие буферы |
| separate | INT8, отдельные буферы |
| int8 | INT8, общие буферы |
| dsp | INT8, общие буферы, упаковка окна и парные умножения |
| yunet | YuNet INT8 после подгонки рамок |

## Запись и измерение

Сначала сохраните резервную копию по инструкции к плате. Команда с `-d` заменяет текущую прошивку. Укажите нужное имя и повторите для каждого варианта. ELF должен точно соответствовать содержимому Flash.

```powershell
$name = 'dsp'
& $cli -c port=SWD mode=UR -d "run/$name.elf" -v -rst
if ($LASTEXITCODE -ne 0) { throw 'Programming failed' }
Start-Sleep 3
& $py tools/measure.py --ide $ide --elf "run/$name.elf" --samples 20 --output "run/$name-stats.json"
```

Скрипт находит адреса по ELF и читает счётчики через SWD на работающей плате. В каждой строке JSON идут номер кадра, количество рамок, миллисекунды детекции, вывода, полного периода, число ошибок захвата, частота в Гц и повтор номера. Для собственной CNN следуют 9 значений DWT в тактах, от подготовки через 7 свёрток до декодирования. Делите такты на частоту и умножайте на 1 000 для перевода в мс. Пропуски номеров допустимы. Измерения проводите без точек останова.

## Повтор кадра через GDB

Для проверки нужен сохранённый буфер камеры до поворота, ровно 153 600 байт RGB565 little-endian. При остановке на входе `face_detect` его можно считать командой GDB `dump binary memory run/frame.bin &frame_buffer ((char*)&frame_buffer+153600)`. Завершите текущую отладку. Используйте собранные DLL из инструкции ML.

```powershell
& $py tools/replay.py --ide $ide --elf run/dsp.elf run/frame.bin
& $py tools/check_replay.py run/dsp.dll 1
& $py ml/compare.py run/frame.bin --library run/dsp.dll --lcd run/target-0.bin
```

`replay.py` временно останавливает ядро, подменяет только кадр в SRAM и считывает готовый буфер дисплея. Он принимает несколько файлов. В `check_replay.py` укажите их число. В выводе идут индекс, число рамок и количество отличающихся пикселей. `compare.py` создаёт teacher.png, student.png и display.png в `run/`. При неудачном подключении проверьте свободный порт 61238, наличие GDB-сервера в CubeIDE и соответствие ELF прошивке. Сброс вернёт камеру в обычный режим.
