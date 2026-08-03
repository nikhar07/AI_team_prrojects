#!/usr/bin/env python3
"""Convenience launcher:  ./run_team.py "your task here"  (or)  python run_team.py ..."""
import sys
from team.cli import main

if __name__ == "__main__":
    sys.exit(main())
