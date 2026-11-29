import os
import platform
import sys

import humanize


def main() -> None:
    print("Hello from Google Colab!")
    print(f"Python:   {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"CPUs:     {os.cpu_count()}")
    print(f"CWD:      {os.getcwd()}")
    print(f"Example:  {humanize.naturalsize(1024 * 1024 * 42)}")


if __name__ == "__main__":
    main()
