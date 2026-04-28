import os
import sys
from logging import getLogger

from src.data.processor.medical_data.prepare_data import prepare_data, processed_dir
from src.data.processor.medical_data.split_data  import split_data
from src.data.dataload import BnetDataLoader
from src.data.dataset import BnetData, set_cached_data_to_empty
from src.config.configuration import Config
from src.model.model import Model
from src.utils.logger import init_logger
from src.utils.utils import init_seed
from src.train.trainer import Trainer
from src.utils.interpret_model_copy import interpret

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), ".")))


def run(model_name, dataset_name):

    config = Config(model_name, dataset_name)

    init_seed(config['random_seed'], config['reproducibility'])

    init_logger(config)
    logger = getLogger('train_logger')
    logger.info(config)

    dataset = BnetData(config)

    dataloader = BnetDataLoader(config, dataset)

    model = Model(config, dataset)

    trainer = Trainer(config, dataloader, model)
    trainer.fix()

    result = trainer.test()
    logger.info(f'test of {config["model"]} end, result is {result}')
    y_tr = dataloader.y_train
    if isinstance(y_tr, np.ndarray) and y_tr.ndim > 1:
        y_cls = y_tr[:, 0]
    else:
        y_cls = y_tr
    y_cls = np.asarray(y_cls).astype(int).reshape(-1)
    y_cls = np.clip(y_cls, 0, None)
    result['train_distribution'] = np.bincount(y_cls)
    result['dataset_name'] = dataset_name
    interpret(config, model, dataloader)

    del config
    del dataset
    del dataloader
    del model
    del trainer
    

    return result
    

if __name__ == '__main__':


    
    
    study_name = ['pnet']
    prepare_data(study_name)
    split_data()
    results = pd.DataFrame()
    res = run(
        
        
        
        model_name='prostate-extensive-network_reactome-layer_5-tf_yes-add_trrust_yes-use_dynamic_connection_yes-gcn_no-know_no-cnt_2',
        dataset_name='prostate'
        
        
        
    )
    results = results.append(res, ignore_index=True)
    print(results)
