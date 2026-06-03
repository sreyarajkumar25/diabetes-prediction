# -*- coding: utf-8 -*-
"""
Run this file in Spyder (F5 or green Run button).

Fixes the two most common Spyder issues:
  1. Wrong working directory (cannot find data/ or src/)
  2. Imports failing because project root is not on the path
"""

import os
import sys

# Project folder = where this file lives
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

print("Working directory:", os.getcwd())
print("Python:", sys.executable)
print("-" * 60)

from main import main

if __name__ == "__main__":
    main()
