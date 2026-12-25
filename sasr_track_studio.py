"""SASR Track Studio launcher:  python sasr_track_studio.py [track.sif | track.zif]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sasr.trackstudio_gui import main

if __name__ == "__main__":
    main()
