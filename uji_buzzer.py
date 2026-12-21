#!/usr/bin/env python3
"""Uji buzzer: harus terdengar 3 bip pendek."""
from main import GPIO, bunyikan_buzzer, setup_gpio

setup_gpio()
try:
    bunyikan_buzzer().join()
finally:
    GPIO.cleanup()
