import logging
import os
from os.path import join, dirname, exists, abspath

def init_logger(config):
    """
    A logger that can show a message on standard output and write it into the
    file named `filename` simultaneously.
    All the message that you want to log MUST be str.

    Args:
        config (config.configuration.Config): An instance object of Config, used to record parameter information.
    """
    

    logfilepath =config['log_file'] if config['log_file'] else config['log_path']
    filefmt = "%(asctime)-15s %(levelname)s %(message)s"
    filedatefmt = "%a %d %b %Y %H:%M:%S"
    fileformatter = logging.Formatter(filefmt, filedatefmt)

    sfmt = "%(asctime)-15s %(levelname)s %(message)s"
    sdatefmt = "%d %b %H:%M"
    sformatter = logging.Formatter(sfmt, sdatefmt)
    
    level_map = {
        None: logging.INFO,
        'info': logging.INFO,
        'debug': logging.DEBUG,
        'error': logging.ERROR,
        'warning': logging.WARNING,
        'critical': logging.CRITICAL,
    }
    state = (config['state'] or 'info').lower()
    level = level_map.get(state, logging.INFO)
    logger_name = config['logger_name'] or 'train_logger'
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False 
    if logger.handlers:
        for h in list(logger.handlers):
            try:
                h.flush()
                h.close()
            except Exception:
                pass
            logger.removeHandler(h)
    
    sh = logging.StreamHandler()
    sh.setLevel(level)
    sh.setFormatter(sformatter)
    logger.addHandler(sh)

    if config['save_train'] == True:
        if logfilepath:
            logfilepath = abspath(logfilepath)
            logdir = dirname(logfilepath)
            if logdir and not exists(logdir):
                os.makedirs(logdir, exist_ok=True)
        fh = logging.FileHandler(logfilepath, mode='a', encoding='utf-8', delay=True)
        fh.setLevel(level)
        fh.setFormatter(fileformatter)
        logger.addHandler(fh)


    logger.debug(f"[logger_init] name={logger_name}, level={logging.getLevelName(level)}, file={logfilepath}")

    return logger