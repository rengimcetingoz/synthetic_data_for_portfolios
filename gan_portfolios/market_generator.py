import tensorflow as tf
import numpy as np
import pandas as pd
from tensorflow.random import normal
from scipy.stats import t

def market_generator(generators, clusters, residual_params, len_syn, eigenvalues, eigenvectors, returns_df, random_state):

    if not random_state==None:
        tf.random.set_seed(random_state)
        np.random.seed(random_state)

    # create a dataframe of scaled PC returns
    pc_returns_df = pd.concat(clusters, axis=1)

    # get total number of PCs
    n_chosen_pc = pc_returns_df.shape[1]

    syn_scaled_pc_returns = np.array([])

    # generate synthetic scaled PC returns respecting the number of PCs (n_s) in the associated cluster
    for gen,cluster in zip(generators, clusters):
        n_s = cluster.shape[1]
        noise = normal([n_s, 1, len_syn + 63 - 1, 3])
        if n_s==1:
            syn_returns_pc = np.expand_dims(gen(noise).numpy().squeeze(), axis=1)
        else:
            syn_returns_pc = gen(noise).numpy().squeeze().T

        # center and scale the synthetic data to remove the sampling error, optional
        syn_returns_pc = (syn_returns_pc - np.mean(syn_returns_pc, axis=0))/np.std(syn_returns_pc, axis=0)

        # concatenate generated clusters/PC returns
        if len(syn_scaled_pc_returns)==0:
            syn_scaled_pc_returns = syn_returns_pc
        else:
            syn_scaled_pc_returns = np.concatenate((syn_scaled_pc_returns, syn_returns_pc), axis=1)

    # re-ordering
    syn_scaled_pc_returns = pd.DataFrame(syn_scaled_pc_returns, columns=pc_returns_df.columns)
    syn_scaled_pc_returns = syn_scaled_pc_returns.sort_index(axis=1, level=0)

    # re-scale scaled synthetic PC returns using stored eigenvalues
    syn_pc_returns = syn_scaled_pc_returns*eigenvalues[:n_chosen_pc]**.5

    # map/inverse transform to original space using stored eigenvectors
    syn_scaled_asset_returns = syn_pc_returns.values@eigenvectors[:,:n_chosen_pc].T
    syn_scaled_asset_returns = pd.DataFrame(syn_scaled_asset_returns, columns=returns_df.columns)

    # create empty DataFrame to store synthetic asset returns
    scaled_asset_returns = pd.DataFrame(index=syn_scaled_asset_returns.index, columns=returns_df.columns)

    # add synthetic residuals
    for i in syn_scaled_asset_returns.columns:
        syn_res = t.rvs(*residual_params[i], size=len_syn)
        scaled_asset_returns[i] = syn_scaled_asset_returns[i] + syn_res

    # correct the mean and the volatility
    scaled_asset_returns = (scaled_asset_returns - scaled_asset_returns.mean())/scaled_asset_returns.std()
    syn_asset_returns = scaled_asset_returns*returns_df.std()+returns_df.mean()

    return syn_asset_returns, syn_scaled_asset_returns, syn_pc_returns