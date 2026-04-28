import os
from os.path import join, exists, dirname, abspath
from typing import Union, List, Mapping
from logging import getLogger


from src.utils.animator import Animator
from src.config.configuration import Config
from src.data.dataload import BnetDataLoader
from src.model.model import Model
from src.train.abstrat_trainer import AbstractTrainer
from src.utils.general import Accumulator, Timer
from src.utils.metrics import Metrics

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from sklearn.utils import class_weight
from sklearn import metrics
from matplotlib import pyplot as plt

from sklearn.metrics import f1_score
import copy




def get_loss(
    output: torch.Tensor,
    y: torch.Tensor,
    loss: Union[nn.Module, str, List[nn.Module], List[str]],
    loss_weights: Union[torch.Tensor, np.ndarray, List] = None,
    class_weights: Mapping[int, float] = None,
    device=None,
) -> torch.Tensor:
    """Return loss value and predicted value in multi output or single output.

    Args:
        output: N*M matrix that N represent batch size and M represent
          number of model's output.
        y: true label in N*1 matrix
        loss: list or single element, if a list, an element in list will word
          in an output of model.
        loss_weights: Optional list or dictionary specifying scalar coefficients
          (Python floats) to weight the loss contributions of different model
          outputs. The loss value that will be minimized by the model will then
          be the weighted sum of all individual losses, weighted by the
          loss_weights coefficients. If a list, it is expected to have a 1:1
          mapping to the model's outputs. If a dict, it is expected to map
          output names (strings) to scalar coefficients.
        class_weights: Optional dictionary mapping class indices (integers) to
          a weight (float) value, used for weighting the loss function (during
          training only). This can be useful to tell the model to "pay more
          attention" to samples from an under-represented class.
        device: GPU or CPU
    Returns:
        return loss value
    """

    if len(output.shape) > 1 and output.shape[1] > 1:
        if type(loss) is not list:
            loss = [loss]
        if len(loss) is not output.shape[1] and len(loss) == 1:
            loss = loss * output.shape[1]
        assert len(loss) == output.shape[1], f'number of gave loss function' \
                                             f'{len(loss)} is not equal number of' \
                                             f'model {output.shape[1]}.'
        if loss_weights is not None and len(loss_weights) is not output.shape[1]:
            raise RuntimeError(f'loss wight len {len(loss)} is not equal number of'
                               f'model {output.shape[1]}.')
        if class_weights is not None:
            cw = [[class_weights[real_label.item()]] for real_label in y]
            for i in range(len(loss)):
                loss[i] = nn.BCELoss(weight=torch.tensor(cw)).to(device)
        l = 0.
        for i, loss_fc in enumerate(loss):
            loss_weight = loss_weights[i] if loss_weights is not None else 1.
            l += loss_weight * loss_fc(output[:, i: i + 1], y)
        return l
    else:
        return loss(output, y)

def get_loss_func(num_output: int = 1) -> list:
    """Return loss function for single or multiple output.

    Args:
        num_output: number of output
    Returns:
        return list include loss function
    """
    return [nn.BCELoss()] * num_output

def get_probability(output: torch.Tensor) -> torch.Tensor:
    """Return predict value by gave multi or single output.

    Args:
        output: model's output whose shape should is N*M. N represent
          batch size, M represent number of output.

    Returns:
        return predict value.
    """
    if len(output.shape) > 1 and output.shape[1] > 1:
        if output is None:
            raise ValueError('The output must not be empty.')
        if not isinstance(output, torch.Tensor):
            raise TypeError(f'expect tensor, but get {type(output)}')
        return torch.sum(output, dim=1, keepdim=True) / output.shape[1]
    else:
        return output

def model_evaluate(net, data_iter: DataLoader,
                   device=None) -> float:
    """Compute the accuracy for a model on a dataset.

    Args:
        net: model.
        data_iter: data_access set.
        device: cpu or gpu.

    Returns:
        Float
    """
    if isinstance(net, nn.Module):
        net.eval()
        if not device:
            device = next(iter(net.parameters())).device
    metric = Accumulator(2)

    with torch.no_grad():
        for X, y in data_iter:
            X = X.to(device)
            y = y.to(device)
            output = net(X)
            y_prob = get_probability(output)
            metric.add(Metrics.accuracy(y_prob, y), y.numel())
    return metric[0] / metric[1]

def model_predict(net, X_test, device):
    """get predict score only by test set.

    Args:
        net: model.
        X_test: test set.
        device: GPU or CPU.

    Returns:
        model's directed output that usually represent probability.
    """
    if isinstance(net, nn.Module):
        net.eval()
        if not device:
            device = next(iter(net.parameters())).device
    with torch.no_grad():
        if isinstance(X_test, torch.Tensor):
            X_test = X_test.to(device)
        output = net(X_test)
        y_prob = get_probability(output)
    return y_prob


class Trainer(AbstractTrainer):
    """
    own trainer class for training model.
    """

    def __init__(self, config: Config, dataloader: BnetDataLoader, model: Model):
        
        
        self.train_iter = dataloader.train_iter
        self.valid_iter = dataloader.valid_iter
        self.x_test_ = dataloader.x_test_
        self.y_test_ = dataloader.y_test_
        self.model = model
                
        

        self._best_model_state = None
        self.use_early_stop = config['use_early_stop'] if config['use_early_stop'] else False
        self.early_stop_patience = config['early_stop_patience'] if config['early_stop_patience'] else 20
        self.early_stop_min_delta = config['early_stop_min_delta'] if config['early_stop_min_delta'] else 1e-5


        self.ema_main = None
        self.ema_aux = None
        self.ema_beta = 0.98
        self.alpha_min, self.alpha_max = 0.0, 10.0
        self.target_ratio = config["target_ratio"] if config["target_ratio"] else 0.02
        
        
        
        
        self.logger = getLogger('train_logger')
        self.losses = []
        self.train_accuracies = []
        self.test_accuracies = []
        if config["save_res"] == True:
            self.output_dir = join(os.getcwd(), config["output_dir"])
            os.makedirs(self.output_dir, exist_ok=True)
        else:
            self.output_dir = None
        if config['class_weight'] == 'auto':
            classes = np.unique(dataloader.y_train)
            class_weights = class_weight.compute_class_weight(
                class_weight='balanced', 
                classes=classes, 
                y=dataloader.y_train.ravel()
            )
            class_weights = dict(zip(classes, class_weights))
        else:
            class_weights = {0: 1, 1: 1}
        self.logger.info(f"class_weights is {class_weights}")
        self.class_weights = class_weights

        output_num = 0
        if config['network'] == "reactome_protein":
            output_num = config['n_hidden_layers'] * 2
        else:
            output_num = config['n_hidden_layers'] + 1
        self.loss_fn = get_loss_func(output_num)
        
        
        self.gate_temperature = config['gate_temperature']
        
        
        base_params, tfmask_params, pathmask_params = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name == 'tf_mask_logits':
                tfmask_params.append(p)
            elif name.endswith('trainable_mask'):
                pathmask_params.append(p)
            else:
                base_params.append(p)
        
        
        
        if config['trainable_mask'] == True:
            if (config['trainable_tf_mask'] == True and config['know_loss'] == True):

                self.optimizer = optim.Adam(
                    [
                        {'params': base_params,    'lr': config['lr'], 'weight_decay': config['penalty']},
                        {'params': tfmask_params,  'lr': config['lr'] * 0.5, 'weight_decay': 0.0},
                        {'params': pathmask_params,'lr': config['lr'] * 0.5, 'weight_decay': 0.0}
                    ])
            else:
                self.optimizer = optim.Adam(
                    [
                        {'params': base_params,    'lr': config['lr'], 'weight_decay': config['penalty']},
                        {'params': pathmask_params,  'lr': config['lr'] * 0.3, 'weight_decay': 0.0}
                    ])
        else:
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=config['lr'],
                weight_decay=config['penalty']
            )
            
            
            
        

        
        
        
        
        
        self.scheduler = lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=10,
            verbose=True,
            min_lr=1e-6
        )
        
        
        
        
        

        self.num_epochs = config['epoch'] if config['epoch'] else 50
        self.device = config['device']
        self.loss_weights = config['loss_weights'][0:output_num]
        self.max_f1 = config['max_f1']
        self.model_name = config['model']
        self.trainable_mask = config['trainable_mask']
        self.know_loss = config['know_loss']

        self.train_iter = dataloader.train_iter
        self.valid_iter = dataloader.valid_iter
        self.x_test_ = dataloader.x_test_
        self.y_test_ = dataloader.y_test_
        self.model = model
        
        self.lambda_close = config['lambda_close'] if config['lambda_close'] is not None else 0
        self.lambda_new   = config['lambda_new']   if config['lambda_new']   is not None else 0
        self.lambda_close_path = config['lambda_close_path'] if config['lambda_close_path'] is not None else 0
        self.lambda_new_path   = config['lambda_new_path']   if config['lambda_new_path']   is not None else 0
        


        self.use_tf_layer =  config['use_tf_layer']
        self.trainable_tf_mask = config['trainable_tf_mask']
        
        self.warmup = False

        self.best_threshold = 0.5
        self.best_val_f1 = -1.0

    
    def _compute_validation_probs(self):
        self.model.eval()
        probs = []
        trues = []
        with torch.no_grad():
            for Xv, yv in self.valid_iter:
                Xv = Xv.to(self.device)
                yv = yv.to(self.device)
                outv = self.model(Xv)
                pv = get_probability(outv)
                probs.append(pv.detach().cpu().numpy().ravel())
                trues.append(yv.detach().cpu().numpy().ravel())
        if len(probs) == 0:
            return np.array([]), np.array([])
        y_prob = np.concatenate(probs, axis=0)
        y_true = np.concatenate(trues, axis=0)
        return y_prob, y_true


    def log_gate_stats(self, epoch):
        """Log gate activation and sparsity statistics."""
        if not getattr(self.model, "use_dynamic_conn", False):
            return

        print(f"\n[GateStats] Epoch {epoch}")
        for i, layer in enumerate(self.model.hidden_layers):
            if not hasattr(layer, "last_gate"):
                continue

            g = layer.last_gate()
            if g is None:
                continue

            g_detach = g.detach()
            mean_gate = g_detach.mean().item()
            prop_small = (g_detach < 0.1).float().mean().item()
            prop_big   = (g_detach > 0.9).float().mean().item()

            self.logger.info(
                f"  Layer {i:02d}: "
                f"mean={mean_gate:.4f}, "
                f"gate reg={self.model.get_aux_loss():.4f}, "
                f"<0.1={prop_small:.4f}, "
                f">0.9={prop_big:.4f}"
            )
    
    def update_gate_temperature(self, epoch):
        """Linearly anneal gate_temperature by epoch."""
        if not getattr(self.model, "use_dynamic_conn", False):
            return

        T_start = 1.5
        T_end   = 0.6
        T_total = 150

        t = min(max(epoch, 0), T_total - 1)
        ratio = t / max(T_total - 1, 1)
        T_cur = T_start + (T_end - T_start) * ratio

        self.model.gate_temperature = T_cur
        for layer in self.model.hidden_layers:
            if hasattr(layer, "gate_temperature"):
                layer.gate_temperature = T_cur

        self.logger.info(f"[TempSchedule] Epoch {epoch}: gate_temperature = {T_cur:.4f}")

    
    def fix(self):
        self.logger.info(f'training on {self.device}')
        self.model.to(self.device)
        if self.model.gene_adj_matrix is not None:
            self.model.gene_adj_matrix = self.model.gene_adj_matrix.to(self.device)
        if isinstance(self.loss_fn, list):
            for loss in self.loss_fn:
                loss.to(self.device)

        animator_tr_acc_and_te_acc = Animator(
            x_label='epoch',
            x_lim=[1, self.num_epochs],
            y_lim=[0.3, 1.],
            legend=['train acc', 'test acc']
        )
        animator_tr_loss = Animator(
            x_label='epoch',
            x_lim=[1, self.num_epochs],
            y_lim=[20, 650],
            legend=['train loss']
        )
        timer, num_batches = Timer(), len(self.train_iter)
        
        
        
        
        epochs_no_improve = 0
        self._best_model_state = None
        self._best_threshold_state = getattr(self, "best_threshold", 0.5)
        best_aupr = -1.0
        
        
        early_stop_min_epochs = int(getattr(self, "early_stop_min_epochs", 180))
        
        
        self._best_model_state_cpu = None
        
        
        
        
        for epoch in range(self.num_epochs):
            
            
            
            metric = Accumulator(3)
            self.model.train()
            
            λc_tf = self.lambda_close 
            λn_tf = self.lambda_new  
            λc_p  = self.lambda_close_path
            λn_p  = self.lambda_new_path  
            
            
            l_c_p = torch.zeros((), device=self.device)
            l_n_p   = torch.zeros((), device=self.device)
            l_c_t = torch.zeros((), device=self.device)
            l_n_t   = torch.zeros((), device=self.device)
            
            for i, (X, y) in enumerate(self.train_iter):
                timer.start()
                self.optimizer.zero_grad()
                X, y = X.to(self.device), y.to(self.device)
                output = self.model(X)
                l = get_loss(
                    output, 
                    y, 
                    self.loss_fn, 
                    self.loss_weights, 
                    self.class_weights, 
                    self.device
                )
                
                
                if hasattr(self.model, "get_aux_loss"):
                    
                    
                    aux_loss = self.model.get_aux_loss()
                    main_loss_val = float(l.detach())
                    
                    
                    with torch.no_grad():
                        aux_val = float(aux_loss.detach())

                        if self.ema_main is None:
                            self.ema_main = main_loss_val
                            self.ema_aux = max(aux_val, 1e-6)
                        else:
                            self.ema_main = self.ema_beta * self.ema_main + (1 - self.ema_beta) * main_loss_val
                            self.ema_aux  = self.ema_beta * self.ema_aux  + (1 - self.ema_beta) * max(aux_val, 1e-6)

                        target_ratio = self.target_ratio

                        alpha = (self.ema_main * target_ratio) / (self.ema_aux + 1e-12)
                        alpha = float(np.clip(alpha, self.alpha_min, self.alpha_max))
                    


                    if i % 100 == 0:
                        self.logger.info(f"Dynamic Balancing: main_loss={main_loss_val:.4f}, aux_loss={aux_loss.item():.4f}, alpha={alpha:.4f}")

                    l = l + alpha * aux_loss
                    
                    

                
                if self.warmup:
                    ratio = min(1.0, max(0.0, (epoch - 20) / 40))
                    λc_tf = self.lambda_close * ratio
                    λn_tf = self.lambda_new   * ratio
                    λc_p  = self.lambda_close_path  * ratio
                    λn_p  = self.lambda_new_path        * ratio
                
                base = l
                
                if self.use_tf_layer and self.trainable_tf_mask and hasattr(self.model, 'get_regularization_losses'):
                    loss_close = torch.zeros((), device=self.device)
                    loss_new   = torch.zeros((), device=self.device)
                    loss_close, loss_new, _ = self.model.get_regularization_losses()
                    self.logger.info(
                        f'Epoch {epoch + 1}/{self.num_epochs}, '
                        f'λc_tf {λc_tf:.6f}, '
                        f'λn_tf {λn_tf:.6f}, '
                        f'tf_loss_close {loss_close:.3f}, tf_loss_new {loss_new:.3f}, '
                    )
                    if torch.is_tensor(loss_close):
                        l = l + λc_tf * loss_close
                    if torch.is_tensor(loss_new):
                        l = l + λn_tf * loss_new
                        
                    l_c_t = loss_close
                    l_n_t = loss_new
                 
                if self.trainable_mask == True and self.know_loss == True:
                    loss_close_path = torch.zeros((), device=self.device)
                    loss_new_path   = torch.zeros((), device=self.device)
                    layer_count     = 0
                    eps = 1e-8
                    for hidden_layer in self.model.hidden_layers:
                        tm = getattr(hidden_layer, 'trainable_mask', None)
                        mk = getattr(hidden_layer, 'mask', None)

                        if tm is None or mk is None:
                            continue

                        M = tm.detach() if not tm.requires_grad else tm
                        M = tm.tanh().mul(0.5).add(0.5)

                        if isinstance(mk, torch.Tensor):
                            L = (mk != 0).float().to(self.device)
                        else:
                            L = torch.tensor(mk, dtype=torch.float32, device=self.device)
                            L = (L != 0).float()

                        num_prior = L.sum()
                        if num_prior > 0:
                            loss_close_path = loss_close_path + (torch.abs(M - 1.0) * L).sum() / (num_prior + eps)

                        invL = (1.0 - L)
                        num_new = invL.sum()
                        if num_new > 0:
                            loss_new_path = loss_new_path + (M * invL).sum() / (num_new + eps)

                        layer_count += 1

                    if layer_count > 0:
                        loss_close_path = loss_close_path / layer_count
                        loss_new_path   = loss_new_path   / layer_count
                        
                    self.logger.info(
                        f'Epoch {epoch + 1}/{self.num_epochs}, '
                        f'λc_p {λc_p:.6f}, '
                        f'λn_p {λn_p:.6f}, '
                        f'path_loss_close {loss_close_path:.3f}, path_loss_new {loss_new_path:.3f}, '
                    )
                      
                    l = l + λc_p * loss_close_path + λn_p * loss_new_path
                    
                    l_c_p = loss_close_path
                    l_n_p = loss_new_path

                        
                        
                        
                y_prob = get_probability(output)
                l.backward()
                self.optimizer.step()
                with torch.no_grad():
                    metric.add(l * X.shape[0], Metrics.accuracy(y_prob, y), X.shape[0])
                timer.stop()
                if i % 10 == 0 or i == num_batches - 1:
                    train_l = metric[0] / metric[2]
                    train_acc = metric[1] / metric[2]
                    animator_tr_loss.add(epoch + (i + 1) / num_batches, train_l)
                    animator_tr_acc_and_te_acc.add(epoch + (i + 1) / num_batches,
                                                (train_acc, None))
                    
                    
                    
                    
            

            test_acc = model_evaluate(self.model, self.valid_iter, self.device)

            animator_tr_acc_and_te_acc.add(epoch + 1, (None, test_acc))
            self.logger.info(
                f'Epoch {epoch + 1}/{self.num_epochs}, '
                f'lr {self.optimizer.param_groups[0]["lr"]:.6f}, '
                f'loss {train_l:.3f}, train acc {train_acc:.3f}, '
                f'test acc {test_acc:.3f}'
            )
            
            
            
            
    
                
            y_prob_val, y_true_val = self._compute_validation_probs()
            
            
            val_ok = (hasattr(y_prob_val, "size") and y_prob_val.size > 0)
            if not val_ok:
                raise RuntimeError(f"Validation output empty at epoch {epoch+1}. Check valid_iter/drop_last/split.")

            
            
            
            
            
            
            
            
            best_th = 0.5
            f1_b = 0.0
            aupr = 0.0
            
            if y_prob_val.size > 0:
                
                aupr = metrics.average_precision_score(y_true_val, y_prob_val)
                
                
                
                best = Metrics.evaluate_classification_binary(
                    y_prob_val, y_true_val, max_f1=self.max_f1, saving_dir=None, model_name=None
                )
                best_th = best.get('best_threshold', 0.5)
                y_pred_05 = (y_prob_val > 0.5).astype(int)
                prec_05 = metrics.precision_score(y_true_val, y_pred_05, zero_division=0)
                rec_05  = metrics.recall_score(y_true_val, y_pred_05, zero_division=0)
                f1_05   = metrics.f1_score(y_true_val, y_pred_05, zero_division=0)
                y_pred_best = (y_prob_val > best_th).astype(int)
                prec_b = metrics.precision_score(y_true_val, y_pred_best, zero_division=0)
                rec_b  = metrics.recall_score(y_true_val, y_pred_best, zero_division=0)
                f1_b   = metrics.f1_score(y_true_val, y_pred_best, zero_division=0)
                self.logger.info(
                    f'Val metrics: AUPR={aupr:.4f} | th*={best_th:.4f} | '
                    f'F1 0.5->{f1_b:.4f}/{f1_05:.4f}, '
                    f'P 0.5->{prec_b:.4f}/{prec_05:.4f}, '
                    f'R 0.5->{rec_b:.4f}/{rec_05:.4f}'
                )

            if y_prob_val.size > 0:
                val_metric_to_monitor = float(aupr)
                self.scheduler.step(val_metric_to_monitor)
             
                
            if y_prob_val.size > 0:
                
                improved = aupr > (best_aupr + self.early_stop_min_delta)
                
                if improved:

                    best_aupr = aupr
                    epochs_no_improve = 0

                    self._best_model_state = copy.deepcopy(self.model.state_dict())
                    
                    
                    

                    self.logger.info(f"[BestUpdate] epoch {epoch+1}: best AUPR={best_aupr:.4f}")
                    
                else:
                    if (epoch + 1) >= early_stop_min_epochs:
                        epochs_no_improve += 1
                        self.logger.info(
                            f"[EarlyStop] epoch {epoch+1}: no AUPR improvement "
                            f"{epochs_no_improve}/{self.early_stop_patience} (best={best_aupr:.4f})"
                        )

                        if self.use_early_stop and epochs_no_improve >= self.early_stop_patience:
                            self.logger.info(
                                f"[EarlyStop] Triggered at epoch {epoch+1}. Best AUPR={best_aupr:.4f}"
                            )
                            if self._best_model_state is not None:
                                self.model.load_state_dict(self._best_model_state)

                                self.logger.info("[EarlyStop] model weights restored to best epoch.")
                            break
                            
                            
                
            else:
                self.logger.error(
                    f"[ValError] epoch {epoch+1}: y_prob_val is empty. "
                    f"Skip scheduler and count as no-improve."
                )
                epochs_no_improve += 1
                if self.use_early_stop and epochs_no_improve >= self.early_stop_patience:
                    if self._best_model_state is not None:
                        self.model.load_state_dict(self._best_model_state)
                    break
            
            if (epoch + 1) % 5 == 0:
                self.log_gate_stats(epoch)   
                    
            if self.use_tf_layer and self.trainable_tf_mask and hasattr(self.model, 'get_regularization_losses'):
                self.logger.info(
                        f'Epoch {epoch + 1}/{self.num_epochs}, '
                        f'λc_tf {λc_tf:.6f}, '
                        f'λn_tf {λn_tf:.6f}, '
                        f'tf_loss_close {l_c_t:.3f}, tf_loss_new {l_n_t:.3f}, '
            )
                
            if self.trainable_mask == True and self.know_loss == True:
                self.logger.info(
                        f'Epoch {epoch + 1}/{self.num_epochs}, '
                        f'λc_p {λc_p:.6f}, '
                        f'λn_p {λn_p:.6f}, '
                        f'path_loss_close {l_c_p:.3f}, path_loss_new {l_n_p:.3f}, '
            )
                
            self.losses.append(train_l)
            self.train_accuracies.append(train_acc)
            self.test_accuracies.append(test_acc)


        if self.output_dir is not None:

            ckpt = {
                'model_state_dict': self._best_model_state,
                'best_aupr': float(best_aupr),
                'epoch': int(epoch + 1)
            }
            self._save_checkpoint_atomic(ckpt, join(self.output_dir, 'best_model.pth'))
            self.logger.info(f"[FinalSave] best_model.pth saved once at end (epoch={epoch+1}, AUPR={best_aupr:.4f})")

        self.logger.info(
            f'loss {train_l:.3f}, train acc {train_acc:.3f}, '
            f'test acc {test_acc:.3f}.'
        )
        self.logger.info(
            f'training in {metric[2]} samples, '
            f'{metric[2] * self.num_epochs / timer.sum():.1f} samples/sec'
        )
        self.logger.info(
            f'total time spent {timer.sum_human_read()}, on {str(self.device)}.'
        )
        

        animator_tr_loss.show()
        animator_tr_acc_and_te_acc.show()
        plt.show()

        if self.output_dir is not None:
            results = {
                'Epoch': range(1, len(self.losses) + 1),
                'Loss': self.losses,
                'Train Accuracy': self.train_accuracies,
                'Test Accuracy': self.test_accuracies
            }
            df = pd.DataFrame(results)
            if not os.path.exists(self.output_dir): 
                os.makedirs(self.output_dir, exist_ok=True)
            file_name = os.path.join(self.output_dir, f"{self.model_name}_loss_accuracy.csv")
            df.to_csv(file_name, index=False)
    
    
    
    
    
    
    def _state_dict_to_cpu(self):
        return {k: v.detach().cpu() for k, v in self.model.state_dict().items()}

    def _save_checkpoint_atomic(self, ckpt, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        torch.save(ckpt, tmp)
        os.replace(tmp, path)
        
    
    def _resolve_best_threshold(self, checkpoint=None):
        """Load best_threshold from checkpoint or recompute it."""
        if checkpoint is not None and 'best_threshold' in checkpoint:
            best_th = float(checkpoint['best_threshold'])
            self.best_threshold = best_th
            return best_th

        self.logger.warning(
            "[Threshold] best_threshold not found in checkpoint. "
            "Recomputing from validation set..."
        )

        y_prob_val, y_true_val = self._compute_validation_probs()
        if y_prob_val.size == 0:
            self.logger.warning("[Threshold] validation probs empty, fallback to 0.5")
            self.best_threshold = 0.5
            return 0.5

        best = Metrics.evaluate_classification_binary(
            y_prob_val,
            y_true_val,
            max_f1=self.max_f1,
            saving_dir=None,
            model_name=None
        )
        best_th = float(best.get('best_threshold', 0.5))
        self.best_threshold = best_th
        self.logger.info(f"[Threshold] recomputed best_threshold = {best_th:.4f}")
        return best_th

    def _build_prediction_df(self, y_true, y_prob, threshold, sample_ids=None):
        y_true = np.asarray(y_true).ravel().astype(int)
        y_prob = np.asarray(y_prob).ravel().astype(float)

        if sample_ids is None or len(sample_ids) != len(y_true):
            sample_ids = [f"sample_{i}" for i in range(len(y_true))]

        y_pred_best = (y_prob > threshold).astype(int)
        y_pred_05 = (y_prob > 0.5).astype(int)
        y_pred_03 = (y_prob > 0.3).astype(int)

        df = pd.DataFrame({
            'sample_id': sample_ids,
            'y_true': y_true,
            'y_prob': y_prob,
            'y_pred_best': y_pred_best,
            'y_pred_05': y_pred_05,
            'y_pred_03': y_pred_03,
            'best_threshold': [float(threshold)] * len(y_true),
            'model_name': [self.model_name] * len(y_true),
            'row_index': np.arange(len(y_true))
        })
        return df

    def save_test_predictions_csv(self, y_true, y_prob, threshold, csv_path=None, sample_ids=None):
        if csv_path is None:
            if self.output_dir is None:
                raise ValueError("output_dir is None and csv_path is not provided.")
            csv_path = join(self.output_dir, f"{self.model_name}_test_predictions.csv")

        os.makedirs(dirname(csv_path), exist_ok=True)

        df = self._build_prediction_df(
            y_true=y_true,
            y_prob=y_prob,
            threshold=threshold,
            sample_ids=sample_ids
        )
        df.to_csv(csv_path, index=False)
        self.logger.info(f"[SavePred] test predictions saved to: {csv_path}")
        return df, csv_path
    
     
    def _calibrate_threshold_once(self):
        best_model_path = join(self.output_dir, 'best_model.pth')
        if not os.path.exists(best_model_path):
            self.logger.warning("[Calibrate] best_model.pth not found, skip threshold calibration.")
            return

        checkpoint = torch.load(best_model_path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        y_prob_val, y_true_val = self._compute_validation_probs()
        if y_prob_val.size == 0:
            self.logger.error("[Calibrate] validation probs empty, cannot calibrate threshold.")
            checkpoint['best_threshold'] = 0.5
            torch.save(checkpoint, best_model_path)
            self.best_threshold = 0.5
            return

        best = Metrics.evaluate_classification_binary(
            y_prob_val, y_true_val, max_f1=self.max_f1, saving_dir=None, model_name=None
        )
        best_th = float(best.get('best_threshold', 0.5))

        checkpoint['best_threshold'] = best_th
        torch.save(checkpoint, best_model_path)

        self.best_threshold = best_th
        self.logger.info(f"[Calibrate] best_threshold (val, once) = {best_th:.4f} saved to best_model.pth")



    
    def test_ex(self):
        best_model_path = join(self.output_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            self.logger.info(f"Loading best model from {best_model_path} for testing...")
            checkpoint = torch.load(best_model_path, map_location=self.device)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            saved_th = checkpoint.get('best_threshold', getattr(self, 'best_threshold', 0.5))
            self.logger.info(f"Using loaded best threshold: {saved_th:.4f}")
        else:
            self.logger.warning("No best model found! Testing with current model state (Last Epoch).")
            saved_th = 0.5

        self.model.eval()
        
        
            
        X_test = torch.tensor(self.x_test_, dtype=torch.float32).to(self.device)
        
        
        with torch.no_grad():
            y_prob_t = model_predict(self.model, X_test, self.device)
            
            if y_prob_t.min() < 0 or y_prob_t.max() > 1:
                y_prob_t = torch.sigmoid(y_prob_t)
            
        y_prob = y_prob_t.cpu().numpy().ravel()
        y_true = np.array(self.y_test_).ravel()

        fpr, tpr, _ = metrics.roc_curve(y_true, y_prob, pos_label=1)
        auc_val = metrics.auc(fpr, tpr)
        aupr_val = metrics.average_precision_score(y_true, y_prob)

        
        
        y_pred = (y_prob > saved_th).astype(int)
        
        
        acc = metrics.accuracy_score(y_true, y_pred)
        prec = metrics.precision_score(y_true, y_pred, zero_division=0)
        rec = metrics.recall_score(y_true, y_pred, zero_division=0)
        f1 = metrics.f1_score(y_true, y_pred, zero_division=0)
        
        
        
        y_pred_05 = (y_prob > 0.5).astype(int)
        f1_05  = metrics.f1_score(y_true, y_pred_05, zero_division=0)
        rec_05 = metrics.recall_score(y_true, y_pred_05, zero_division=0)
        prec_05= metrics.precision_score(y_true, y_pred_05, zero_division=0)

        self.logger.info(
            f"[Test] th=0.5: P={prec_05:.4f}, R={rec_05:.4f}, F1={f1_05:.4f} | "
            f"th*= {saved_th:.4f}")
        
        y_pred_05 = (y_prob > 0.3).astype(int)
        f1_05  = metrics.f1_score(y_true, y_pred_05, zero_division=0)
        rec_05 = metrics.recall_score(y_true, y_pred_05, zero_division=0)
        prec_05= metrics.precision_score(y_true, y_pred_05, zero_division=0)

        self.logger.info(
            f"[Test] th=0.3: P={prec_05:.4f}, R={rec_05:.4f}, F1={f1_05:.4f} | "
            f"th*= {saved_th:.4f}")
        

        result = {
            'model_name': self.model_name,
            'aupr': aupr_val,
            'auc': auc_val,
            'accuracy': acc,
            'precision': prec,
            'f1': f1,
            'recall': rec,
            'best_threshold': saved_th,
        }

        cnf_matrix = metrics.confusion_matrix(y_true, y_pred)
        Animator.get_confusion_matrix(cnf_matrix, self.output_dir, self.model_name)
        Animator.get_metrics(result, self.output_dir, self.model_name)
        Animator.get_auc(y_prob, y_true, self.output_dir, self.model_name)
        Animator.get_auprc(y_prob, y_true, self.output_dir, self.model_name)

        return result
    
    
    
    def test(self, checkpoint_path=None, save_predictions_csv=True, prediction_csv_path=None, sample_ids=None):
        if checkpoint_path is None:
            if self.output_dir is None:
                raise ValueError("output_dir is None, please provide checkpoint_path explicitly.")
            checkpoint_path = join(self.output_dir, 'best_model.pth')

        checkpoint = None

        if os.path.exists(checkpoint_path):
            self.logger.info(f"Loading best model from {checkpoint_path} for testing...")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        saved_th = 0.5
        self.logger.info(f"Using best threshold: {saved_th:.4f}")

        self.model.to(self.device)
        self.model.eval()

        X_test = torch.tensor(self.x_test_, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            y_prob_t = model_predict(self.model, X_test, self.device)

            if y_prob_t.min() < 0 or y_prob_t.max() > 1:
                y_prob_t = torch.sigmoid(y_prob_t)

        y_prob = y_prob_t.detach().cpu().numpy().ravel()
        y_true = np.asarray(self.y_test_).ravel()

        fpr, tpr, _ = metrics.roc_curve(y_true, y_prob, pos_label=1)
        auc_val = metrics.auc(fpr, tpr)
        aupr_val = metrics.average_precision_score(y_true, y_prob)

        y_pred = (y_prob > saved_th).astype(int)

        acc = metrics.accuracy_score(y_true, y_pred)
        prec = metrics.precision_score(y_true, y_pred, zero_division=0)
        rec = metrics.recall_score(y_true, y_pred, zero_division=0)
        f1 = metrics.f1_score(y_true, y_pred, zero_division=0)

        y_pred_05 = (y_prob > 0.5).astype(int)
        f1_05 = metrics.f1_score(y_true, y_pred_05, zero_division=0)
        rec_05 = metrics.recall_score(y_true, y_pred_05, zero_division=0)
        prec_05 = metrics.precision_score(y_true, y_pred_05, zero_division=0)

        self.logger.info(
            f"[Test] th=0.5: P={prec_05:.4f}, R={rec_05:.4f}, F1={f1_05:.4f} | "
            f"th*= {saved_th:.4f}"
        )

        result = {
            'model_name': self.model_name,
            'aupr': aupr_val,
            'auc': auc_val,
            'accuracy': acc,
            'precision': prec,
            'f1': f1,
            'recall': rec,
            'best_threshold': saved_th,
        }

        if self.output_dir is not None:
            cnf_matrix = metrics.confusion_matrix(y_true, y_pred)
            Animator.get_confusion_matrix(cnf_matrix, self.output_dir, self.model_name)
            Animator.get_metrics(result, self.output_dir, self.model_name)
            Animator.get_auc(y_prob, y_true, self.output_dir, self.model_name)
            Animator.get_auprc(y_prob, y_true, self.output_dir, self.model_name)

        if save_predictions_csv:
            if sample_ids is None:
                sample_ids = getattr(self, 'test_sample_ids', None)

            pred_df, pred_csv_path = self.save_test_predictions_csv(
                y_true=y_true,
                y_prob=y_prob,
                threshold=saved_th,
                csv_path=prediction_csv_path,
                sample_ids=sample_ids
            )
            result['prediction_csv'] = pred_csv_path
            result['n_test_samples'] = len(pred_df)

        return result
    
    
