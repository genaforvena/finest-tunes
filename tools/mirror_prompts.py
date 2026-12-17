#!/usr/bin/env python3
"""Synthetic prompt pool for the mirror probe (acceptance row 3.8).

The pool is the evaluator's: general, public-register prompts with no chat text and no personal
detail, so the owner can answer them (or skip) in the bot and the clone's replies can be compared
with the owner's on counts and distances only. Mixed English and Russian, short and long, questions,
small talk, tasks and open-ended turns, because a pool of one shape measures one shape.

Usage:
  python tools/mirror_prompts.py                     write PROMPTS to $FT_HOME/probe/prompts.json (mode 600)
  python tools/mirror_prompts.py --out FILE           write there instead
  python tools/mirror_prompts.py --print              print the JSON list to stdout (no file)

The file is a JSON list of strings, the shape `finest_tunes.bot --probe-prompts` reads.
"""
import argparse
import json
import os
import sys
from pathlib import Path

# General prompts only: everyday topics, no names, places, dates or anything about a person.
PROMPTS: list[str] = [
    "How do I boil an egg so the yolk stays soft?",
    "What's a good way to start running if I'm out of shape?",
    "My phone battery drains fast overnight. What should I check first?",
    "Explain what a mortgage is in two sentences.",
    "Which is better for a beginner, a road bike or a mountain bike?",
    "I have a lot of old photos on my laptop. What's a simple way to organise them?",
    "How long can cooked rice sit in the fridge?",
    "What's the difference between a cold and the flu?",
    "Give me a quick dinner idea with eggs and spinach.",
    "Why is the sky orange at sunset?",
    "What does a load balancer actually do?",
    "How do I stop procrastinating on boring paperwork?",
    "Is it worth learning to touch type?",
    "What's a reasonable amount of sleep for an adult?",
    "How do credit card interest rates work?",
    "Suggest a book I could read in a weekend.",
    "My laptop fan is loud all the time. What might be causing it?",
    "What's the deal with intermittent fasting?",
    "How do I remove a wine stain from a cotton shirt?",
    "Explain recursion like I'm twelve.",
    "What should go in a basic first aid kit?",
    "Why do some people get hiccups when they eat fast?",
    "How do I split a bill fairly when everyone ordered differently?",
    "What's a simple strength routine I can do at home?",
    "How do noise cancelling headphones work?",
    "My houseplant's leaves are turning yellow. Too much water?",
    "What's the difference between weather and climate?",
    "Give me three ways to make a long commute less tiring.",
    "How do I back up my phone without paying for cloud storage?",
    "What's a good question to ask in a job interview?",
    "Why does bread go stale faster in the fridge?",
    "How can I remember people's names better?",
    "Explain what inflation does to savings.",
    "What's the fastest way to cool a room without air conditioning?",
    "Is a standing desk actually better for you?",
    "How do I get a stuck jar lid off?",
    "What's the etiquette for replying to a group chat?",
    "Привет! Как лучше начать день, когда совсем не выспался?",
    "Сколько воды реально нужно пить в день?",
    "Как быстро выучить дорогу в новый район?",
    "Объясни простыми словами, что такое инфляция.",
    "Что приготовить на ужин из картошки и лука?",
    "Почему утром так тяжело вставать зимой?",
    "Посоветуй простую зарядку на десять минут.",
    "Как перестать откладывать неприятные звонки?",
    "Чем отличается простуда от аллергии?",
    "Как ухаживать за кактусом дома?",
    "Что лучше: поезд или самолёт на среднее расстояние?",
    "Как объяснить ребёнку, откуда берётся дождь?",
    "Мой телефон быстро садится. С чего начать проверку?",
    "Дай идею подарка на день рождения, если бюджет небольшой.",
    "Почему хочется сладкого после обеда?",
    "Как правильно хранить хлеб, чтобы он не плесневел?",
    "Что значит «кэш» простыми словами?",
    "Как выбрать хорошие кроссовки для долгих прогулок?",
    "Стоит ли заводить кота в небольшой квартире?",
    "Как помириться после глупой ссоры?",
    "Что почитать на ночь, чтобы мозг отключился?",
    "Как быстро убрать запах из холодильника?",
    "Почему старые песни кажутся лучше новых?",
    "Расскажи короткую историю про маяк и бурю.",
    "Как организовать ремонт, чтобы не сойти с ума?",
    "Что спросить у врача на обычном приёме?",
    "Как научиться говорить «нет» без чувства вины?",
    "Придумай название для маленькой кофейни.",
]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, help="where to write the pool (default $FT_HOME/probe/prompts.json)")
    p.add_argument("--print", dest="to_stdout", action="store_true", help="print the JSON list instead of writing a file")
    a = p.parse_args(argv)
    if len(PROMPTS) < 60:
        print(f"UNKNOWN: the pool has {len(PROMPTS)} prompts, row 3.8 asks for at least 60", file=sys.stderr)
        return 3
    text = json.dumps(PROMPTS, ensure_ascii=False, indent=1)
    if a.to_stdout:
        print(text)
        return 0
    out = a.out or Path(os.environ.get("FT_HOME", "~/finest-tunes-private")).expanduser() / "probe" / "prompts.json"
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    os.chmod(out, 0o600)
    print(f"wrote {len(PROMPTS)} prompts to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
