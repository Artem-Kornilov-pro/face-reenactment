# face-reenactment

Оживление портретов двумя методами face reenactment из DF40 (TPSMM, SadTalker)
и проверка полученных роликов детекторами дипфейков AltFreezing и GenConViT.

Полное описание — в разделе «Запуск» ниже и в отчёте `report/`.

Репозиторий: https://git.miem.hse.ru/blank3724743/face-reenactment, зеркало — https://github.com/Artem-Kornilov-pro/face-reenactment.

100 сгенерированных видео: https://drive.google.com/drive/folders/1szIwSeg9j3nDitDlHJ74t6lisaNnug6e?usp=sharing

## Структура

| Путь | Что лежит |
|---|---|
| `configs/experiment.yaml` | все настройки эксперимента (генераторы, детекторы, интервал) |
| `data/` | 50 портретов, референсное видео и звук, исходный шаблон таблицы |
| `scripts/` | установка стороннего кода, окружений, ссылки на веса |
| `patches/` | минимальные правки стороннего кода для запуска без CUDA |
| `envs/` | зафиксированные версии пакетов для каждого окружения |
| `src/` | генерация, проверка видео, запуск детекторов, сборка результатов |

## Установка

```bash
scripts/setup_third_party.sh   # клонирует 4 репозитория на зафиксированных коммитах + патчи
scripts/setup_envs.sh          # 4 окружения Python 3.10 (uv)
# веса кладутся в weights/ (см. ниже), затем:
scripts/link_weights.sh
```

### Веса (в git не входят)

| Файл | Откуда |
|---|---|
| `weights/tpsmm/vox.pth.tar` | архив чекпойнтов из README TPSMM (Google Drive / Yandex Disk авторов) |
| `weights/sadtalker/SadTalker_V0.0.2_256.safetensors`, `mapping_00109-model.pth.tar`, `mapping_00229-model.pth.tar` | релиз v0.0.2-rc в github.com/OpenTalker/SadTalker |
| `weights/sadtalker/alignment_WFLW_4HG.pth`, `detection_Resnet50_Final.pth` | релиз v0.1.0 в github.com/xinntao/facexlib |
| `weights/altfreezing/model.pth` | ссылка из README AltFreezing (RecDrive USTC, пароль `altf`) |
| `weights/genconvit/genconvit_ed_inference.pth`, `genconvit_vae_inference.pth` | huggingface.co/Deressa/GenConViT |

## Запуск

Все настройки берутся из `configs/experiment.yaml`. Каждый скрипт пропускает уже готовые
файлы, так что прерванный прогон можно просто запустить заново.

```bash
# 1. генерация 100 роликов -> outputs/videos/G{1,2}_Pxxx.mp4
.venvs/tpsmm/bin/python     src/gen_tpsmm.py        # G1, CPU, ~1 мин/ролик
.venvs/sadtalker/bin/python src/gen_sadtalker.py    # G2, Apple GPU (MPS), ~2 мин/ролик

# 2. проверка роликов -> results/video_check.csv, outputs/contact_sheets/
.venvs/tpsmm/bin/python src/check_videos.py

# 3. детекция -> results/raw/{altfreezing,genconvit}/*.json
.venvs/altfreezing/bin/python src/detect_altfreezing.py   # ~25 с/ролик на CPU
.venvs/genconvit/bin/python   src/detect_genconvit.py     # ~12 с/ролик на CPU

# 4. таблицы и рисунки -> results/
.venvs/tpsmm/bin/python src/build_results.py
.venvs/tpsmm/bin/python src/make_figures.py --examples P001 P002
```

Прогресс длинных прогонов: `scripts/progress.sh`.

## Результаты

| Файл | Содержимое |
|---|---|
| `results/results.csv` | заполненный шаблон: 100 строк, оценка, решение и статус каждого детектора |
| `results/summary_by_pair.csv` | 4 строки генератор × детектор: покрытие и доля обнаружения |
| `results/agreement.csv` | согласие детекторов по генераторам |
| `results/extra_*.csv` | разрезы по актёрам и источникам, альтернативные правила решения |
| `results/raw/` | JSON на каждый ролик: оценки по клипам/кадрам, ветвям, версия кода и весов |
| `results/figures/` | рисунки для отчёта |
| `report/` | отчёт (md, docx, pdf) |

## Демонстрация на защите

```bash
scripts/demo.sh P001 P030     # оба генератора + оба детектора на выбранных портретах
```

Ролики и JSON пишутся в `outputs/demo/`, в конце печатается таблица решений.
