"""Run one original trainer with the pinned chat data loaded before task imports."""
import os
from pathlib import Path
import runpy
import sys


def main():
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    from prepare_inputs import pin_datasets
    pin_datasets(Path(os.environ["NANOCHAT_BASE_DIR"]))
    from smoke import check_device
    check_device()
    trainer = {"chat": "scripts.chat_sft", "real": "qa_sft", "mixed": "qa_sft"}[sys.argv.pop(1)]
    runpy.run_module(trainer, run_name="__main__")


if __name__ == "__main__":
    main()
