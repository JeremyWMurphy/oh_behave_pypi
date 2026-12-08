import sys
import os; os.environ.setdefault("NO_AT_BRIDGE", "1")
from PySide6.QtWidgets import QApplication

from oh_behave_pypi.config import ExperimentConfig, TeensyParams
from oh_behave_pypi.teensy_io import TeensyController
from oh_behave_pypi.ui_window import OhBehaveWindow

import warnings

warnings.filterwarnings(
    "ignore",
    message="All-NaN slice encountered",
    category=RuntimeWarning,
)

def main() -> None:
          
    cfg = ExperimentConfig()

    app = QApplication(sys.argv)
    teensy = TeensyController(cfg)
    win = OhBehaveWindow(cfg, teensy)
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()