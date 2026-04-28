import pandas as pd
import torch
import numpy as np
from typing import Union
from sklearn import metrics
from src.utils.animator import Animator


class Metrics:
    """Evaluate performance of model."""

    @staticmethod
    def accuracy(y_prob: Union[torch.Tensor, np.ndarray, list],
                 y_true: Union[torch.Tensor, np.ndarray, list]) -> float:
        """compute the number of correct predictions.

        Args:
            y_prob: n*m matrix that represent n samples and m class, y_prob[i][j] is
              probability of class j in i-th sample.
            y_true: n*1 matrix that contain n real class.

        Returns:
            number of correct prediction
        """

        assert y_prob is not None or y_true is not None
        if not isinstance(y_prob, torch.Tensor):
            y_prob = torch.tensor(y_prob)
        if not isinstance(y_true, torch.Tensor):
            y_true = torch.tensor(y_true)
        if len(y_prob.shape) > 1 and y_prob.shape[1] > 1:
            y_pred = torch.argmax(y_prob, dim=1)
        elif torch.max(y_true) <= 1.:
            std_th = .5
            y_pred = y_prob > std_th
        cmp = (y_pred.type(y_true.dtype) == y_true)
        return float(cmp.type(y_true.dtype).sum())

    @staticmethod
    def evaluate_classification_binary(
        y_prob, 
        y_true, 
        max_f1: bool = False,
        saving_dir: str = None, 
        model_name: str = None, 
    ):
        """Evaluate classification binary model."""

        fpr, tpr, thresholds = metrics.roc_curve(y_true, y_prob, pos_label=1)
        auc = metrics.auc(fpr, tpr)
        aupr = metrics.average_precision_score(y_true, y_prob)
        best_effect = dict()
        if model_name is not None:
            best_effect['model_name'] = model_name
        if max_f1 == False:
            th = 0.5
            y_pred = y_prob > th
            f1 = metrics.f1_score(y_true, y_pred)
            precision = metrics.precision_score(y_true, y_pred, zero_division=0)
            recall = metrics.recall_score(y_true, y_pred, zero_division=0)
            accuracy = metrics.accuracy_score(y_true, y_pred)
            balanced_acc = metrics.balanced_accuracy_score(y_true, y_pred)
            
            best_effect['auc'] = auc
            best_effect['aupr'] = aupr
            best_effect['f1'] = f1
            best_effect['recall'] = recall
            best_effect['precision'] = precision
            best_effect['accuracy'] = accuracy
            best_effect['balanced_accuracy'] = balanced_acc
        else:
            scores = []
            for th in thresholds:
                y_pred = y_prob > th
                f1 = metrics.f1_score(y_true, y_pred)
                precision = metrics.precision_score(y_true, y_pred, zero_division=0)
                recall = metrics.recall_score(y_true, y_pred, zero_division=0)
                accuracy = metrics.accuracy_score(y_true, y_pred)
                balanced_acc = metrics.balanced_accuracy_score(y_true, y_pred)
                score = dict()
                score['accuracy'] = accuracy
                score['precision'] = precision
                score['f1'] = f1
                score['recall'] = recall
                score['balanced_accuracy'] = balanced_acc
                score['th'] = th
                scores.append(score)
            ret = pd.DataFrame(scores)
            
            
            best = ret[ret.f1 == max(ret.f1)]
            
            th = best.th.values[best.shape[0] - 1]
            best_effect['accuracy'] = best.accuracy.values[0]
            best_effect['precision'] = best.precision.values[0]
            best_effect['f1'] = best.f1.values[0]
            best_effect['recall'] = best.recall.values[0]
            best_effect['aupr'] = aupr
            best_effect['auc'] = auc
            best_effect['balanced_accuracy'] = best.balanced_accuracy.values[0]
            best_effect['best_threshold'] = th
            
            best_effect['model_name'] = model_name
            
            y_pred = y_prob > th
        cnf_matrix = metrics.confusion_matrix(y_true, y_pred)


        if saving_dir is not None and model_name is not None:
            Animator.get_confusion_matrix(cnf_matrix, saving_dir, model_name)
            Animator.get_metrics(best_effect, saving_dir, model_name)
            Animator.get_auc(y_prob, y_true, saving_dir, model_name)
            Animator.get_auprc(y_prob, y_true, saving_dir, model_name)

        return best_effect

    @staticmethod
    def evaluate_regression(y_pred, y_true):
        y_pred = np.asarray(y_pred).reshape(-1)
        y_true = np.asarray(y_true).reshape(-1)

        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        coverage = float(mask.sum()) / float(len(y_true)) if len(y_true) > 0 else 0.0

        if mask.sum() == 0:
            return {
                'mae': np.nan,
                'rmse': np.nan,
                'r2': np.nan,
                'pearson': np.nan,
                'coverage': coverage,
                'n_samples': int(mask.sum())
            }

        y_true_valid = y_true[mask]
        y_pred_valid = y_pred[mask]

        mae = metrics.mean_absolute_error(y_true_valid, y_pred_valid)
        rmse = np.sqrt(metrics.mean_squared_error(y_true_valid, y_pred_valid))
        r2 = metrics.r2_score(y_true_valid, y_pred_valid)
        if y_true_valid.size > 1 and y_pred_valid.size > 1:
            pearson = float(np.corrcoef(y_true_valid, y_pred_valid)[0, 1])
        else:
            pearson = np.nan

        return {
            'mae': float(mae),
            'rmse': float(rmse),
            'r2': float(r2),
            'pearson': pearson,
            'coverage': coverage,
            'n_samples': int(y_true_valid.size)
        }

