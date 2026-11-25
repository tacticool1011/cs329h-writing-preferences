"""Console logging and progress bars for the command line tools.

Log lines are written through tqdm so they appear above the progress bar
instead of breaking it. Both go to stderr; results stay on stdout.
"""

import logging
import sys

from tqdm import tqdm

log = logging.getLogger("writing_preferences")


class _TqdmHandler(logging.Handler):
    def emit(self, record):
        try:
            tqdm.write(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


def setup_logging(level=logging.INFO):
    handler = _TqdmHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))
    log.handlers[:] = [handler]
    log.setLevel(level)
    log.propagate = False


def bar(total, description):
    """A progress bar counting study evaluations, with rate and time remaining.

    It is hidden when stderr is not a terminal, such as when output goes to a
    log file; the log lines still report each finished study.
    """
    return tqdm(total=total, desc=description, unit="eval", file=sys.stderr, dynamic_ncols=True,
                smoothing=0.05, disable=None)


def format_seconds(seconds):
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s" if hours else f"{minutes}m{seconds:02d}s"
