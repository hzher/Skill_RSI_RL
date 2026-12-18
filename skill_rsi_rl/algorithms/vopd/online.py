"""Distill memory actions using group-level teacher and verifier agreement."""

from ..opd.runtime import launch
from .projection import project


def main():
    launch("vopd", __doc__, project)


if __name__ == "__main__":
    main()
