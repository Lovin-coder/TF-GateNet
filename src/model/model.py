from logging import getLogger
from copy import deepcopy
from os.path import join, realpath, dirname
from src.model.custom.builder_utils import get_layer_maps
from src.model.custom.layer_custom import CustomizedLinear, Diagonal, GraphConvolutionLayer

from src.model.custom.layer_custom import (
    CustomizedLinear, GatedCustomizedLinear, MaskedEdgeAttentionLinear
)

from src.config.configuration import Config
from src.data.dataset import BnetData
from src.data.processor.protein.ppi import Protein


import torch
import numpy as np
import pandas as pd
from torch import nn, tanh, sigmoid

base_path = dirname(dirname(dirname(realpath(__file__))))
data_path = join(base_path, 'data')
tf_data_path = join(data_path, 'tf_data')
TF_target_pairs = 'high_confidence_TF_target_pairs.csv'
trrust_file = 'trrust_rawdata.human.tsv'


class Model(nn.Module):

    def __init__(self, config:Config, dataset:BnetData):
        super(Model, self).__init__()

        self.use_bias = config['use_bias']
        self.trainable_mask = config['trainable_mask']
        self.full_train = config['full_train']
        self.n_hidden_layers = config['n_hidden_layers'] * 2 - 1 if config['network'] == 'reactome_protein' else config['n_hidden_layers']
        self.add_unk_genes = config['add_unk_genes']
        self.dropout = config['dropout']
        self.network_flag = config['network']
        
        self.add_trrust_data = config['add_trrust_data'] if config['add_trrust_data'] else False
        self.use_tf_layer =  config['use_tf_layer']
        self.trainable_tf_mask = config['trainable_tf_mask']
        
        self.use_protein_layer = config['use_protein_layer']
        self.use_ppi_gnn = config['use_ppi_gnn']
        
        self.use_dynamic_conn = config['use_dynamic_conn']
        self.dynamic_type = config['dynamic_type']
        self.gate_temperature = config['gate_temperature']
        self.gate_l1 = config['gate_l1']
        self.gate_entropy = config['gate_entropy']

        self.attn_dim = config['attn_dim']
        self.attn_drop = config['attn_drop']
        self.attn_temperature = config['attn_temperature']
        self.attn_l1 = config['attn_l1']
        self.attn_entropy = config['attn_entropy']


        self.gate_cond_dim    = 0
        self.gate_cond_dim    = config['gate_cond_dim']

        self.n_gated_layers = config['n_gated_layers']

        
        
        
        
        
        self.gcn = config['gcn']
        self.dense = config['dense'] if config['dense'] else False

        self.logger = getLogger('train_logger')
        self.get_model_data(dataset)
        self.logger.debug(f"input dim is {self.in_size}")
        
        
        self.dropout1 = nn.Dropout(p=self.dropout[0])
        self.dropout2 = nn.Dropout(p=self.dropout[1])

        self.h0 = Diagonal(self.in_size, self.maps[0].shape[0], self.use_bias, self.trainable_mask, self.full_train, self.gcn)
        
        self.tf_layer_gene = None
        self.genes = None
        self.is_two_level = False
        self.lambda_close = config['lambda_close'] if config['lambda_close'] is not None else 0.8
        self.lambda_new   = config['lambda_new']   if config['lambda_new']   is not None else 0.05
        self.prior_p1     = config['prior_p1']     if config['prior_p1']     is not None else 0.9
        self.prior_p2     = config['prior_p2']     if config['prior_p2']     is not None else 0.01

        
        if self.use_tf_layer == True:
            self.tf_layer_gene = self.get_tf_layer_data(dataset)
            
            self.weight_gene = nn.Parameter(torch.tensor(0.5))
            self.weight_tf = nn.Parameter(torch.tensor(0.5))    
            
            self.tf_layer = Diagonal(self.tf_map_gene_mask.shape[0], self.tf_map_gene_mask.shape[0], self.use_bias, self.trainable_mask, self.full_train, self.gcn) 
            if self.trainable_tf_mask:
                with torch.no_grad():
                    tf_prior_sign = torch.sign(self.tf_map_gene_mask)
                    tf_prior_bin  = (self.tf_map_gene_mask != 0).float()
                self.register_buffer('tf_prior_sign', tf_prior_sign)
                self.register_buffer('tf_prior_bin',  tf_prior_bin)

                init_p = self.prior_p1 * tf_prior_bin + self.prior_p2 * (1. - tf_prior_bin)
                init_p = init_p.clamp(1e-4, 1 - 1e-4)
                init_logit = torch.logit(init_p)
                self.tf_mask_logits = nn.Parameter(init_logit)
            else:
                self.register_buffer('tf_fixed_mask', self.tf_map_gene_mask) 
        
        
        if self.gcn == True:
            self.g0 = GraphConvolutionLayer(1, 16)
            self.g1 = GraphConvolutionLayer(16, 1)

        
        
        
        
        self.hidden_layers = nn.ModuleList([
            (
                GatedCustomizedLinear(
                    input_features=self.maps[i].shape[0],
                    output_features=self.maps[i].shape[1],
                    bias=self.use_bias,
                    mask=np.array(self.maps[i].values) if not self.dense else None,
                    trainable_mask=self.trainable_mask,
                    full_train=self.full_train,
                    gate_temperature=self.gate_temperature,
                )
                if (self.use_dynamic_conn and self.dynamic_type == 'gate')
                else
                MaskedEdgeAttentionLinear(
                    input_features=self.maps[i].shape[0],
                    output_features=self.maps[i].shape[1],
                    bias=self.use_bias,
                    mask=np.array(self.maps[i].values) if not self.dense else None,
                    trainable_mask=self.trainable_mask,
                    full_train=self.full_train,
                    attn_dim=self.attn_dim,
                    attn_drop=self.attn_drop,
                    temperature=self.attn_temperature,
                )
                if (self.use_dynamic_conn and self.dynamic_type == 'attn')
                else
                CustomizedLinear(
                    input_features=self.maps[i].shape[0],
                    output_features=self.maps[i].shape[1],
                    bias=self.use_bias,
                    mask=np.array(self.maps[i].values) if not self.dense else None,
                    trainable_mask=self.trainable_mask,
                    full_train=self.full_train,
                )
            )
            for i in range(self.n_hidden_layers)
        ])
        
        
        
        



        
        

        self._aux_reg = torch.tensor(0.0)

        
        
        
        self.linears = nn.ModuleList([nn.Linear(self.maps[0].shape[0], 1)])
        self.linears.extend([
            nn.Linear(self.maps[i].shape[1], 1)
            for i in range(self.n_hidden_layers)
        ])

    def forward(self, input):
        self.M = None
        self.L = None
        self.tf_to_gene_last = None
        self.tf_layer_out_last = None
        
        
        if self.use_tf_layer == True:
            tf_input = torch.matmul(input, self.tf_input_mask.t())
            tf_layer_out = tanh(self.tf_layer(tf_input))
            
            
            if self.trainable_tf_mask:
                
                M = torch.sigmoid(self.tf_mask_logits)
                L = self.tf_prior_bin
                S = self.tf_prior_sign
                S_eff = torch.where(L > 0, S, torch.ones_like(S))
                W = S_eff * M
                self.M = M
                self.L = L
                
                tf_to_gene = torch.matmul(tf_layer_out, W)
            else:
                tf_to_gene = torch.matmul(tf_layer_out, self.tf_map_gene_mask)
            
            
            
            
            input = self.weight_tf * tf_to_gene + input
        
        out = tanh(self.h0(input))
        
        if self.gcn == True:
            gnn_input = input.view(input.shape[0], -1, 1)
            out = self.g0(self.gene_adj_matrix, gnn_input)
            out = self.dropout1(out)
            out = self.g1(self.gene_adj_matrix, out)
            out = self.dropout1(out)
            out.view(out.shape[0], -1)

        o1 = sigmoid(self.linears[0](out))
        out = self.dropout1(out)


        outputs_per_layer = [o1]
        self._aux_reg = None
        for i in range(self.n_hidden_layers):
            out = tanh(self.hidden_layers[i](out))
            outputs_per_layer.append(
                sigmoid(self.linears[i + 1](out))
            )
            out = self.dropout2(out)
            
            
            layer = self.hidden_layers[i]
            if hasattr(layer, "regularization"):
                reg_i = None
                if self.dynamic_type == 'gate':
                    reg_i = layer.regularization(
                        l1=self.gate_l1,
                        entropy=self.gate_entropy
                    )
                elif self.dynamic_type == 'attn':
                    reg_i = layer.regularization(
                        l1=self.attn_l1,
                        entropy=self.attn_entropy
                    )

                if reg_i is not None:
                    if self._aux_reg is None:
                        self._aux_reg = reg_i
                    else:
                        self._aux_reg = self._aux_reg + reg_i
                
            
        
            
        return torch.concat(outputs_per_layer, dim=1)
            
    
    def get_aux_loss(self):
        if self._aux_reg is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return self._aux_reg


    def get_aux_loss_with_loss_weight(self, loss_weights=None):
        """Aggregate gate regularization across hidden layers."""
        reg_total = 0.0
        weight_sum = 0.0
        
        if self._aux_reg is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        
        
        num_layers = len(self.hidden_layers)
        for idx, layer in enumerate(self.hidden_layers):
            reg_i = layer.regularization(
                l1=self.gate_l1,
                entropy=self.gate_entropy
            )

            if loss_weights is not None and idx < len(loss_weights):
                w_i = float(loss_weights[idx])
            else:
                w_i = 1.0

            reg_total = reg_total + w_i * reg_i
            weight_sum = weight_sum + w_i


        return reg_total
    
    def get_regularization_losses(self) -> tuple:
        """
        Returns:
            loss_close: mean(|M - L|)
            loss_new: mean(M * (1 - L))
            dummy: reserved scalar
        """
        z = next(self.parameters()).new_tensor(0.0)
        if not self.use_tf_layer or not self.trainable_tf_mask:
            return z, z, z
        if self.M is None or self.L is None:
            return z, z, z
        
        
        M, L = self.M, self.L
        eps = 1e-8

        num_prior = L.sum()
        loss_close = (torch.abs(M - 1.0) * L).sum() / (num_prior + eps)

        invL = (1.0 - L)
        num_new = invL.sum()
        loss_new = (M * invL).sum() / (num_new + eps)

        return loss_close, loss_new, z       
    def forward2(self, input):
        
        out = None
        if self.gcn == True:
            gnn_input = input.view(input.shape[0], -1, 3)
            
            out = self.g0(self.gene_adj_matrix, gnn_input)
            out = self.dropout1(out)
            out = self.g1(self.gene_adj_matrix, out)
            out = self.dropout1(out)
            
            
            alpha = torch.sigmoid(self.gate(torch.concat([gnn_input, out], dim=2)))
            fused_out = out.mul(alpha) + gnn_input.mul(1 - alpha)
            
            
            
            out = torch.concat([gnn_input, fused_out], dim=2)
            
            
            
            out = out.view(out.shape[0], -1)
        
        
        out = tanh(self.h0(out))
        o1 = sigmoid(self.linears[0](out))
        out = self.dropout1(out)


        outputs_per_layer = [o1]
        for i in range(self.n_hidden_layers):
            out = tanh(self.hidden_layers[i](out))
            outputs_per_layer.append(
                sigmoid(self.linears[i + 1](out))
            )
            out = self.dropout2(out)
            
        return torch.concat(outputs_per_layer, dim=1)
        
        out = tanh(self.h1(out))
        o2 = sigmoid(self.l2(out))
        out = self.dropout2(out)

        out = tanh(self.h2(out))
        o3 = sigmoid(self.l3(out))
        out = self.dropout2(out)

        out = tanh(self.h3(out))
        o4 = sigmoid(self.l4(out))
        out = self.dropout2(out)

        out = tanh(self.h4(out))
        o5 = sigmoid(self.l5(out))
        out = self.dropout2(out)

        out = tanh(self.h5(out))
        o6 = sigmoid(self.l6(out))
        out = self.dropout2(out)

        return torch.concat([o1, o2, o3, o4, o5, o6], dim=1)

    def get_model_data(self, dataset):
        """get mask matrix that sparseNn have."""
        x, y, info, cols = dataset.get_data()
        self.in_size = cols.shape[0]
        self.logger.info('x shape {} , y shape {} info {} genes {}'.format(x.shape, y.shape, info.shape, cols.shape))

        if hasattr(cols, 'levels'):
            genes = cols.levels[0]
        else:
            genes = cols
        self.feature_names = {}
        self.feature_names['inputs'] = cols
        if self.n_hidden_layers > 0:
            maps = get_layer_maps(genes, self.n_hidden_layers, 'root_to_leaf', self.add_unk_genes, self.network_flag)
            
            self.maps = maps
        for i, _maps in enumerate(maps):
            self.feature_names[f'h{i}'] = _maps.index
        
        assert list(genes) == list(self.maps[0].index), 'some genes don\'t match!'
        if self.gcn == True:
            protein = Protein(genes)
            id_hier = protein.hierarchy.copy()
            genes_id = [protein.name2id[name] for name in genes if name in protein.name2id.keys()]
            id_hier = id_hier[
                (id_hier['child'].isin(genes_id)) &
                (id_hier['parent'].isin(genes_id))
            ]
            name_hier = id_hier.copy()
            name_hier['child'] = id_hier['child'].replace(protein.id2name)
            name_hier['parent'] = id_hier['parent'].replace(protein.id2name)
            df = pd.pivot_table(
                data=name_hier, 
                values='combined_score',
                index='child',
                columns='parent',
                aggfunc='count'
            )
            
            df = df.reindex(genes)
            df = df.reindex(columns=genes)
            df_symmetric = df.fillna(df.T)
            np.fill_diagonal(df_symmetric.values, 1)
            self.gene_adj_matrix = torch.Tensor(df_symmetric.fillna(0).values)
        else:
            self.gene_adj_matrix = None
            
    
        
    def get_tf_layer_data(self, dataset):
        
        tf_file = join(tf_data_path, TF_target_pairs)
        tf_data = pd.read_csv(tf_file, skiprows=1, names=['tf', 'dir', 'target', 'mor'])
        tf_data = tf_data[['tf', 'target', 'mor']]
        
        if self.add_trrust_data == True:
            trrust_columns = ['tf', 'target', 'mor', 'pmid']
            trrust_data = pd.read_csv(join(tf_data_path, trrust_file), sep='\t', header=None, names=trrust_columns)
            
            print(f"TRRUST 数据共 {len(trrust_data)} 条记录")
            print(f"调控类型分布:\n{trrust_data['mor'].value_counts()}")
            
            regulation_map = {
                'Activation': 1,
                'Repression': -1,
                'Unknown': 0
            }
            trrust_data['mor'] = trrust_data['mor'].map(regulation_map)
            trrust_data = trrust_data[['tf', 'target', 'mor']]
            
            tf_data = pd.concat([tf_data, trrust_data], ignore_index=True)
        
        tf_gene = set(tf_data['tf'])
        len(tf_gene)
        
        _, _, _, cols = dataset.get_data()
        if hasattr(cols, 'levels'):
            genes = cols.levels[0]
            self.is_two_level = True
        else:
            genes = cols

        self.genes = genes
        shared_genes = genes.intersection(tf_gene)
        len(genes)
        len(shared_genes)


        tf_data = tf_data[tf_data['tf'].isin(shared_genes) & tf_data['target'].isin(genes)]
        tf_data = tf_data.dropna(subset=['mor'])
        tf_data = tf_data.drop_duplicates(['tf','target'], keep='last')






        mask = pd.DataFrame(
            0, 
            index=shared_genes, 
            columns=genes,
            dtype=np.int8
        )

        for _, row in tf_data.iterrows():
            tf = row['tf']
            target = row['target']
            mor = row['mor']
            if tf in shared_genes and target in genes:
                mask.loc[tf, target] = mor
        
        
        tf_map_gene_mask = torch.tensor(mask.values, dtype=torch.float32)
        tf_map_gene_mask = torch.kron(tf_map_gene_mask, torch.eye(3))
        
            
        self.register_buffer('tf_map_gene_mask', tf_map_gene_mask)
        
        
        gene_list = list(genes)
        shared_indices = [gene_list.index(gene) for gene in shared_genes]
        tf_input_dim = len(shared_genes) * 3
        gene_dim = len(gene_list)
        
        tf_input_mask = torch.zeros(tf_input_dim, gene_dim * 3)
        for i, idx in enumerate(shared_indices):
            tf_input_mask[i * 3:(i + 1) * 3, idx * 3:(idx + 1) * 3] = 1

        self.register_buffer('tf_input_mask', tf_input_mask)
        return shared_genes
