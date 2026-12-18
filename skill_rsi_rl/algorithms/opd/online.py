"""Train the memory action LoRA by online reverse-KL distillation."""

from .runtime import launch


def main():
    launch("opd", __doc__)


if __name__ == "__main__":
    main()
