# %%
import logging
import os
import shutil
import sys

import hydra
from omegaconf import OmegaConf
import torch

# %%
# Make local modules (dataset.py, model.py) importable regardless of the
# working directory this script/cell is run from, and prefer this repo's own
# hideandseek source over whatever may be pip-installed.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
REPO_DIR = os.path.dirname(os.path.dirname(PROJECT_DIR))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, REPO_DIR)

import hideandseek as hs

# %%
# to enable logging from hideandseek
# When using command line interface, there's no need to set the log level (feature from hydra)
log = logging.getLogger()
log.setLevel(logging.INFO)

# %%
hydra.core.global_hydra.GlobalHydra.instance().clear()
hydra.initialize_config_dir(config_dir=os.path.join(PROJECT_DIR, 'conf'))
overrides = [
    f'path.project={PROJECT_DIR}',
    'data=MNIST',
    'model=Resnet',
    'train.batch_size=128',
    'train.epoch=10',
]
cfg = hydra.compose(config_name='train_cfg', overrides=overrides)
print(OmegaConf.to_yaml(cfg))

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
network_dir = os.path.join(PROJECT_DIR, 'exp', 'network')

# %%
# Settings for training
data = hydra.utils.instantiate(cfg.data.dataset)
train_dataset, test_dataset = data['dataset']['train'], data['dataset']['test']
log.info(data['info'])

criterion = hydra.utils.instantiate(cfg.train.loss, dataset=train_dataset)

network = hydra.utils.instantiate(cfg.model, info=data['info'])
log.info(network)

kwargs = {'network': network, 'train_dataset': train_dataset, 'cfg_train': cfg.train,
        'criterion': criterion, 'network_dir': network_dir, 'verbose': True, 'amp': False}

trainer = hs.Trainer(**kwargs)

# %%
# train
trainer.network.to(device)
trainer.train() # train for the number of epochs specified in cfg_train

# %%
trainer.train(epoch=2) # train for an explicit number of epochs
trainer.train(step=10) # train for an explicit number of updates
trainer.network.cpu()

# %%
# Save/load the trained network
# (no val_dataset was given, so there's no early stopping: "best" just saves the current network)
trainer.save(best=True)
trainer.load()

# %%
# Evaluation
trainer.network.to(device)
result = hs.E.forward_model(trainer.model, test_dataset, batch_size=256, targets_type='categorical')
log.info(result.keys())

score = hs.E.classification_score(result)
log.info(score)

# %%
if cfg.save_model:
    trainer.save('network')
else:
    shutil.rmtree('network')  

if os.path.exists('network_temp'): shutil.rmtree('network_temp')

if cfg.save_result:
    T.save_pickle(result, 'result.p')
# %%
