from __future__ import annotations

import sys


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] == "--worker":
        from app.web_worker import main as worker_main

        return worker_main(args[1:])

    if not args:
        sys.argv.append("web-ui")
    from app.control_cli import main as control_main

    return control_main()


if __name__ == "__main__":
    raise SystemExit(main())
