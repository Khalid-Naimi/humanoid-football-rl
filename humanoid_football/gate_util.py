"""Shared gate helper: a crash in a check is an error (exit 2), not a failure."""
import sys
import traceback


def exit_2_on_error(main):
    """Run a gate's main(). Exit codes 0/1 pass through; any crash exits 2.

    The chain retries a gate that exits 2 and only adds training for exit 1.
    """
    try:
        return main()
    except SystemExit:
        raise
    except Exception:                    # noqa: BLE001 - report, do not hide
        traceback.print_exc()
        raise SystemExit(2)
