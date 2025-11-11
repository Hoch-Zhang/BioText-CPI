import torch.utils.data as data
import torch
import numpy as np
from functools import partial
from dgllife.utils import (
    smiles_to_bigraph,
    CanonicalAtomFeaturizer,
    CanonicalBondFeaturizer,
)
import pdb


class DTIDataset(data.Dataset):

    def __init__(
        self, list_IDs, df, proteinToken, protein_encoder, max_drug_nodes=290,
    ):
        self.list_IDs = list_IDs
        self.df = df
        self.max_drug_nodes = max_drug_nodes

        self.atom_featurizer = CanonicalAtomFeaturizer()
        self.bond_featurizer = CanonicalBondFeaturizer(self_loop=True)
        self.fc = partial(smiles_to_bigraph, add_self_loop=True)

        self.proteinToken = proteinToken
        self.prot_encode = protein_encoder


        #self.text_encode = text_encoder

    def __len__(self):
        drugs_len = len(self.list_IDs)
        return drugs_len

    def __getitem__(self, index):
        index = self.list_IDs[index]
        v_d = self.df.iloc[index]["SMILES"]
        # todo
        v_smiles = smiles2onehot(v_d)
        # todo
        v_d = self.fc(
            smiles=v_d,
            node_featurizer=self.atom_featurizer,
            edge_featurizer=self.bond_featurizer,
        )
        # Graph
        actual_node_feats = v_d.ndata.pop("h")
        num_actual_nodes = actual_node_feats.shape[0]
        if num_actual_nodes < self.max_drug_nodes:
            num_virtual_nodes = self.max_drug_nodes - num_actual_nodes

            virtual_node_bit = torch.zeros([num_actual_nodes, 1])
            actual_node_feats = torch.cat((actual_node_feats, virtual_node_bit), 1)
            v_d.ndata["h"] = actual_node_feats
            virtual_node_feat = torch.cat(
                (torch.zeros(num_virtual_nodes, 74), torch.ones(num_virtual_nodes, 1)),
                1,
            )
            v_d.add_nodes(num_virtual_nodes, {"h": virtual_node_feat})

        v_d = v_d.add_self_loop()

        # Protein seq
        v_p = self.df.iloc[index]["Protein"]
        # if '_' in v_p:
        #     pdb.set_trace()
        # if len(v_p) < 1000:
        #     v_p += "_" * (1000 - len(v_p))
        # if len(v_p) > 1000:
        #     v_p = v_p[:1000]
        # pdb.set_trace()
        v_p = self.prot_encode(v_p)

        #v_t = self.df.iloc[index]["Function"]
        v_t = self.proteinToken[index].numpy()
        # pdb.set_trace()
        y = self.df.iloc[index]["Y"]
        #pdb.set_trace()

        return v_smiles, v_d, v_p, v_t, y


class MultiDataLoader(object):
    def __init__(self, dataloaders, n_batches):
        if n_batches <= 0:
            raise ValueError("n_batches should be > 0")
        self._dataloaders = dataloaders
        self._n_batches = np.maximum(1, n_batches)
        self._init_iterators()

    def _init_iterators(self):
        self._iterators = [iter(dl) for dl in self._dataloaders]

    def _get_nexts(self):
        def _get_next_dl_batch(di, dl):
            try:
                batch = next(dl)
            except StopIteration:
                new_dl = iter(self._dataloaders)
                self._iterators[di] = new_dl
                batch = next(new_dl)
            return batch

        return [_get_next_dl_batch(di, dl) for di, dl in enumerate(self._iterators)]

    def __iter__(self):
        for _ in range(self._n_batches):
            yield self._get_nexts()
        self._init_iterators()

    def __len__(self):
        return self._n_batches


#
# if __name__ == '__main__':
#     atom_featurizer = CanonicalAtomFeaturizer()
#     bond_featurizer = CanonicalBondFeaturizer(self_loop=True)
#     fc = partial(smiles_to_bigraph, add_self_loop=True)
#     smiles = 'OC1=NN=C(CC2=CC(C(=O)N3CCN(CC3)C(=O)C3CC3)=C(F)C=C2)C2=CC=CC=C12'
#     v_d = fc(smiles=smiles, node_featurizer=atom_featurizer, edge_featurizer=bond_featurizer)
#     print(v_d)
#     v = v_d.ndata.pop('h')
#
#     print(v.shape[1])
#     print(v.shape)
CHARISOSMISET = {"#": 29, "%": 30, ")": 31, "(": 1, "+": 32, "-": 33, "/": 34, ".": 2,
                 "1": 35, "0": 3, "3": 36, "2": 4, "5": 37, "4": 5, "7": 38, "6": 6,
                 "9": 39, "8": 7, "=": 40, "A": 41, "@": 8, "C": 42, "B": 9, "E": 43,
                 "D": 10, "G": 44, "F": 11, "I": 45, "H": 12, "K": 46, "M": 47, "L": 13,
                 "O": 48, "N": 14, "P": 15, "S": 49, "R": 16, "U": 50, "T": 17, "W": 51,
                 "V": 18, "Y": 52, "[": 53, "Z": 19, "]": 54, "\\": 20, "a": 55, "c": 56,
                 "b": 21, "e": 57, "d": 22, "g": 58, "f": 23, "i": 59, "h": 24, "m": 60,
                 "l": 25, "o": 61, "n": 26, "s": 62, "r": 27, "u": 63, "t": 28, "y": 64}

CHARISOSMILEN = 64

def smiles2onehot(smiles, MAX_SMI_LEN=290):

    x = np.zeros(MAX_SMI_LEN)

    for i, ch in enumerate(smiles[:MAX_SMI_LEN]):
        x[i] = CHARISOSMISET[ch]

    return x