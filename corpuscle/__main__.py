import argparse

from . import KERNELS, available


def main():
    parser = argparse.ArgumentParser(prog="corpuscle", description="List or test the prebuilt kernels.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show each kernel and its GPU targets, without a GPU")
    test = commands.add_parser("test", help="check and time the kernels this GPU supports")
    test.add_argument("names", nargs="*", help="kernels to test, all by default")
    opts = parser.parse_args()
    if opts.command == "list":
        for name, targets in available().items():
            print(f"{name:24}", *targets)
        return
    from . import gpu_test

    try:
        gpu_test.driver()
    except OSError:
        raise SystemExit("No NVIDIA driver found. The kernels need an NVIDIA GPU on Linux or Windows.")
    raise SystemExit(gpu_test.failed(gpu_test.run(KERNELS, opts.names)))


if __name__ == "__main__":
    main()
