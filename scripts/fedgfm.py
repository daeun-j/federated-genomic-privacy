#!/usr/bin/env python3
"""Run the public workflow directly from an uninstalled GitHub checkout."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fedgfm_privacy.public.cli import main
if __name__ == '__main__':
    main()
