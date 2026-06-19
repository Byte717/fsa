import argparse
import os
import torch
from argparse import Namespace


def handleArguments(argc: int, *argv: str) -> Namespace:
    assert argc > 0, "no args"
    parser = argparse.ArgumentParser()
    parser.add_argument("-tm", "--transcriberModel", type=str, default="small.pt")
    parser.add_argument("-f", "--file", type=str, default="test.mp4")
    args = parser.parse_args(argv[1:])
    return args


def main(argc: int, *argv: str) -> int:
    args = handleArguments(argc, *argv)
    return 0

if __name__ == '__main__':
    argv = __import__("sys").argv
    exit(main(len(argv), *argv))