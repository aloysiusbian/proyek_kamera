#!/usr/bin/env python3
"""Uji HC-SR04: tampilkan 3 bacaan dan median. Ctrl+C untuk berhenti."""
import statistics
import time

from main import GPIO, baca_sekali, setup_gpio

setup_gpio()
try:
    while True:
        data = []
        for _ in range(3):
            data.append(baca_sekali())
            time.sleep(0.06)
        print([round(d, 1) for d in data],
              "median:", round(statistics.median(data), 1), "cm")
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    GPIO.cleanup()
