import itertools

import numpy as np
import pandas as pd

from src.data.processor.pathways.reactome import ReactomeNetwork
from src.data.processor.pathways.lung_reactome import LungReactomeNetwork
from src.data.processor.protein.ppi import ProteinNetwork
from src.data.processor.pathway_protein.pathway_protein import ReactomeProteinNetwork


def get_map_from_layer(layer_dict):
    pathways = list(layer_dict.keys())
    print('pathways', len(pathways))
    genes = list(itertools.chain.from_iterable(layer_dict.values()))
    genes = list(np.unique(genes))
    print('genes', len(genes))

    n_pathways = len(pathways)
    n_genes = len(genes)

    mat = np.zeros((n_pathways, n_genes))
    for p, gs in layer_dict.items():
        g_inds = [genes.index(g) for g in gs]
        p_ind = pathways.index(p)
        mat[p_ind, g_inds] = 1

    df = pd.DataFrame(mat, index=pathways, columns=genes)
    return df.T


def get_layer_maps(genes, n_levels, direction, add_unk_genes, network_flag):
    if network_flag == 'reactome':
        reactome_layers = ReactomeNetwork().get_layers(n_levels, direction)
    elif network_flag == 'lung_reactome':
        reactome_layers = LungReactomeNetwork().get_layers(n_levels, direction)
    elif network_flag == 'protein':
        reactome_layers = ProteinNetwork(genes).get_layers(n_levels, direction)
    elif network_flag == 'reactome_protein':
        reactome_layers = ReactomeProteinNetwork(genes).get_layers(n_levels, direction)
    filtering_index = genes
    maps = []
    for i, layer in enumerate(reactome_layers[::-1]):
        print('layer #', i)
        mapp = get_map_from_layer(layer)
        filter_df = pd.DataFrame(index=filtering_index)
        print('filtered_map', filter_df.shape)
        filtered_map = filter_df.merge(mapp, right_index=True, left_index=True, how='left')
        print('filtered_map', filter_df.shape)

        if add_unk_genes:
            print('UNK ')
            filtered_map['UNK'] = 0
            ind = filtered_map.sum(axis=1) == 0
            filtered_map.loc[ind, 'UNK'] = 1

        filtered_map = filtered_map.fillna(0)
        print('filtered_map', filter_df.shape)
        filtering_index = filtered_map.columns
        print('layer {} , # of edges  {}'.format(i, filtered_map.sum().sum()))
        maps.append(filtered_map)
    return maps


def shuffle_genes_map(mapp):
    print('shuffling')
    ones_ratio = np.sum(mapp) / np.prod(mapp.shape)
    print('ones_ratio {}'.format(ones_ratio))
    mapp = np.random.choice([0, 1], size=mapp.shape, p=[1 - ones_ratio, ones_ratio])
    print('random map ones_ratio {}'.format(ones_ratio))
    return mapp
