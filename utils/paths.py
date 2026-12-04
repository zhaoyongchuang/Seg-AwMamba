"""Dataset locations shared by training and sliding-window evaluation."""
import os


def data_path(relative_path):
    return os.path.join(os.environ.get("SEG_AWMAMBA_DATA", "../data"), relative_path)
