"""The humboldt command."""
import sys

USAGE = """Humboldt routes AI inference requests to the server that will answer soonest.

  humboldt demo                       try it now: a live console with real traffic on simulated GPUs
  humboldt check URL[=SITE] ...       check your own servers, and write a config with --write fleet.yaml
  humboldt serve --config FILE        run the gateway and console
  humboldt examples list | run NAME   re-run a published example and compare it with the figures shown
  humboldt mock --port PORT           one simulated GPU server

Add --help after any command for its options."""


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd, rest = (argv[0], argv[1:]) if argv else ("--help", [])
    if cmd == "demo":
        from .demo import main as run
    elif cmd == "check":
        from .check import main as run
    elif cmd == "serve":
        from .config import ConfigError
        from .gateway import main as serve

        def run(args):
            try:
                return serve(args)
            except ConfigError as e:
                print(e)
                return 2
    elif cmd == "examples":
        from .examples import main as run
    elif cmd == "mock":
        from .mock import main as run
    elif cmd in ("--version", "version"):
        from importlib.metadata import version
        print(version("humboldt"))
        return 0
    else:
        print(USAGE)
        return 0 if cmd in ("--help", "-h", "help") else 2
    return run(rest) or 0


if __name__ == "__main__":
    sys.exit(main())
