import logging
import os.path


def setup_logging(dir, filename='gradients_log.txt'):
    full_path = os.path.join(dir, filename)
    logging.basicConfig(filename=full_path, level=logging.INFO, format='%(message)s')


def log_grads(module, grad_input, grad_output):
    logging.info(f"Module: {module}")
    logging.info(f"grad_input: {grad_input}")
    logging.info(f"grad_output: {grad_output}")
