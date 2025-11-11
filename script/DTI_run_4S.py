import os
import sys
import csv

import math
import pprint
import shutil
import logging
import argparse
import numpy as np
import pdb

import torch

import dgl
import torchdrug
from tqdm import tqdm
from torchdrug import core, datasets, tasks, models, layers, utils
from torchdrug.data import graph_collate
import torchdrug.data as td_data
from torchdrug.utils import comm, cuda
from dataloader import DTIDataset
from torch.utils.data import DataLoader
import pandas as pd
from DTImodels import MGNDTI
from trainer import Trainer
from configs import get_cfg_defaults
from datetime import datetime


sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from protst import dataset, model, task, util, data

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", help="yaml configuration file",
                        default="./config/t2p_retrieval/go_mf.yaml")
    parser.add_argument("-o", "--output_file", help="output file for retrieval results",
                        default="./t2p_go_mf.txt")
    parser.add_argument("-k", "--topk", help="topk for retrieval",
                        type=int, default=20)
    parser.add_argument(
    "--data",
    type=str,
    metavar="TASK",
    help="dataset",
    default="Davis",
    choices=["bindingdb", "biosnap", "human", "KIBA", "Davis"],)

    parser.add_argument("--modelType", help="seq, text, both",
                    type=str, default='text',choices=["seq", "text", "both"] )
    parser.add_argument("--cuda_id", help="cuda",
                    type=int, default=0)
    return util.proceed_parser(parser)

def build_dataset(cfg, logger):
    _dataset = core.Configurable.load_config_dict(cfg.dataset)
    if comm.get_rank() == 0:
        logger.warning(_dataset)
        logger.warning("#samples: %d" % len(_dataset))


    return _dataset

def build_protein_model(cfg, logger, device):
    protein_model = core.Configurable.load_config_dict(cfg.protein_model)
    if cfg.get("checkpoint") is not None:
        checkpoint = os.path.expanduser(cfg.checkpoint)
        model_state = torch.load(checkpoint, map_location=torch.device("cpu"))["model"]
        protein_model_state = {}
        for k in model_state.keys():
            if k.startswith("protein_model."):
                protein_model_state[k[14:]] = model_state[k]   #去掉前缀
        protein_model.load_state_dict(protein_model_state, strict=False)
        logger.warning(pprint.pformat(protein_model_state.keys()))

    for name, p in protein_model.named_parameters():
        p.requires_grad = False
    protein_model = protein_model.to(device)
    protein_model.eval()
    return protein_model

def build_text_model(cfg, logger, device):
    text_model = core.Configurable.load_config_dict(cfg.text_model)
    if cfg.get("checkpoint") is not None:
        checkpoint = os.path.expanduser(cfg.checkpoint)
        model_state = torch.load(checkpoint, map_location=torch.device("cpu"))["model"]
        text_model_state = {}
        for k in model_state.keys():
            if k.startswith("text_model."):
                text_model_state[k[11:]] = model_state[k]
        text_model.load_state_dict(text_model_state, strict=False)
        logger.warning(pprint.pformat(text_model_state.keys()))

    for name, p in text_model.named_parameters():
        p.requires_grad = False
    text_model = text_model.to(device)
    text_model.eval()
    return text_model

def fetch_logit_scale(cfg, logger):
    checkpoint = os.path.expanduser(cfg.checkpoint)
    model_state = torch.load(checkpoint, map_location=torch.device("cpu"))["model"]
    logit_scale = model_state["logit_scale"]
    logit_scale.requires_grad = False

    logit_scale = logit_scale.to(device)
    logit_scale = logit_scale.exp()
    return logit_scale

def prompt_embedding(DTIdatasets, text_model):
    # fetch prompts
    # prompt_file = os.path.expanduser(cfg.prompt.path)   #/home/zhz/ProtST/data/zero_shot_retrieval/t2p_prompt_go_mf.txt
    # prompts = []
    # with open(prompt_file, "r") as fin:
    #     for line in fin:
    #         line = line.strip()
    #         if line == "":
    #             continue
    #         prompts.append(line)

    # embed prompts
    #pdb.set_trace()
    prompts = DTIdatasets['Function']
    prompt_feature = []
    for prompt in tqdm(prompts, total=len(prompts)):
        
        prompt_token = text_model.tokenizer.encode(prompt, max_length=cfg.prompt.max_length, truncation=True,
                                                   add_special_tokens=False)
        prompt_token = [text_model.cls_idx] + prompt_token
        prompt_token = torch.tensor(prompt_token, dtype=torch.long, device=device).unsqueeze(0)
        attention_mask = prompt_token != text_model.pad_idx
        model_output = text_model(None, input_ids=prompt_token, attention_mask=attention_mask)
        prompt_feature.append(model_output["text_feature"])
    prompt_feature = torch.cat(prompt_feature, dim=0)
    prompt_feature = prompt_feature / prompt_feature.norm(dim=-1, keepdim=True)
    #pdb.set_trace()
    return prompt_feature.cpu()  # torch.Size([5, 512])

def get_prediction(cfg, logger, device, _dataset, protein_model, logit_scale, prompt_feature):
    dataloader = td_data.DataLoader(_dataset, cfg.batch_size, shuffle=False)
    dataloader = tqdm.tqdm(dataloader)

    # embed proteins
    preds = []
    for batch in dataloader:
        batch = cuda(batch, device=device)
        graph = batch["graph"]  #batch['targets'].shape = torch.Size([32, 489])
        pdb.set_trace()
        output = protein_model(graph, graph.residue_feature.float())
        protein_feature = output["graph_feature"]  # torch.Size([32, 512])
        protein_feature = protein_feature / protein_feature.norm(dim=-1, keepdim=True)
        pred = logit_scale * prompt_feature @ protein_feature.t()  #矩阵乘法
        preds.append(pred)
    preds = torch.cat(preds, dim=-1)

    return preds
 
def encode_protein(seq):
    graph = data.Protein._residue_from_sequence(seq)
    return graph

def graph_collate_func(x):
    d_smiles, d_graph, p, text , y = zip(*x)
    d_graph = dgl.batch(d_graph)
    #pdb.set_trace()
    #return torch.Tensor(np.array(d_smiles)), d_graph, torch.tensor(np.array(p)), torch.tensor(y)
    return torch.Tensor(np.array(d_smiles)), d_graph, graph_collate(p), torch.tensor(text), torch.tensor(y)

def mkdir(path):
    path = path.strip()
    path = path.rstrip("\\")
    is_exists = os.path.exists(path)
    if not is_exists:
        os.makedirs(path)




def mainDTI(protein_model, text_model):

    DTI_cfg = get_cfg_defaults()
    #pdb.set_trace()
    #output_path = '/home/zhz/ProtST/result/'

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    #output_path = os.path.join(DTI_cfg.RESULT.OUTPUT_DIR, args.data, args.modelType)
    output_path = os.path.join(DTI_cfg.RESULT.OUTPUT_DIR, args.data, args.modelType, current_time)
    DTI_cfg.RESULT.OUTPUT_DIR = output_path
    DTI_cfg.TASK.NAME = args.modelType

    print('TaskName: ',DTI_cfg.TASK.NAME)
    ##pdb.set_trace()

    mkdir(output_path)

    dataFolder = f"./{args.data}/"
    """load data"""
    train_set = pd.read_csv(dataFolder + "train.csv").dropna(subset=["Function"]).reset_index(drop=True)

    #pdb.set_trace()
    
    # seenBoth测试与验证
    seenBothTest_set = pd.read_csv(dataFolder + "seenBothTest.csv").dropna(subset=["Function"]).reset_index(drop=True)
    seenBothVal_set = pd.read_csv(dataFolder + "seenBothVal.csv").dropna(subset=["Function"]).reset_index(drop=True)
    # unseenDrug测试与验证
    unseenDrugTest_set = pd.read_csv(dataFolder + "unseenDrugTest.csv").dropna(subset=["Function"]).reset_index(drop=True)
    unseenDrugVal_set = pd.read_csv(dataFolder + "unseenDrugVal.csv").dropna(subset=["Function"]).reset_index(drop=True)
    # unseenProtein测试与验证
    unseenProteinTest_set = pd.read_csv(dataFolder + "unseenProteinTest.csv").dropna(subset=["Function"]).reset_index(drop=True)
    unseenProteinVal_set = pd.read_csv(dataFolder + "unseenProteinVal.csv").dropna(subset=["Function"]).reset_index(drop=True)
    # unseenBoth测试与验证
    unseenBothTest_set = pd.read_csv(dataFolder + "unseenBothTest.csv").dropna(subset=["Function"]).reset_index(drop=True)
    unseenBothVal_set = pd.read_csv(dataFolder + "unseenBothVal.csv").dropna(subset=["Function"]).reset_index(drop=True)

    
    train_dataset = DTIDataset(
        train_set.index.values,
        train_set,
        prompt_embedding(train_set, text_model),
        protein_encoder=encode_protein,
        
    )
    seenBothVal_dataset = DTIDataset(
        seenBothVal_set.index.values,
        seenBothVal_set,
        prompt_embedding(seenBothVal_set, text_model),
        protein_encoder=encode_protein,
    )
    seenBothTest_dataset = DTIDataset(
        seenBothTest_set.index.values,
        seenBothTest_set,
        prompt_embedding(seenBothTest_set, text_model),
        protein_encoder=encode_protein,
    )

    unseenDrugVal_dataset = DTIDataset(
        unseenDrugVal_set.index.values,
        unseenDrugVal_set,
        prompt_embedding(unseenDrugVal_set, text_model),
        protein_encoder=encode_protein,
    )
    unseenDrugTest_dataset = DTIDataset(
        unseenDrugTest_set.index.values,
        unseenDrugTest_set,
        prompt_embedding(unseenDrugTest_set, text_model),
        protein_encoder=encode_protein,
    )

    unseenProteinVal_dataset = DTIDataset(
        unseenProteinVal_set.index.values,
        unseenProteinVal_set,
        prompt_embedding(unseenProteinVal_set, text_model),
        protein_encoder=encode_protein,
    )
    unseenProteinTest_dataset = DTIDataset(
        unseenProteinTest_set.index.values,
        unseenProteinTest_set,
        prompt_embedding(unseenProteinTest_set, text_model),
        protein_encoder=encode_protein,
    )

    unseenBothVal_dataset = DTIDataset(
        unseenBothVal_set.index.values,
        unseenBothVal_set,
        prompt_embedding(unseenBothVal_set, text_model),
        protein_encoder=encode_protein,
    )
    unseenBothTest_dataset = DTIDataset(
        unseenBothTest_set.index.values,
        unseenBothTest_set,
        prompt_embedding(unseenBothTest_set, text_model),
        protein_encoder=encode_protein,
    )
    #pdb.set_trace()
    params = {
        "batch_size": DTI_cfg.SOLVER.BATCH_SIZE,
        "shuffle": False,
        "num_workers": DTI_cfg.SOLVER.NUM_WORKERS,
        "drop_last": True,
        "collate_fn": graph_collate_func,
        "pin_memory": True,
    }
    training_generator = DataLoader(train_dataset, **params)
    params["shuffle"] = False
    params["drop_last"] = False

    seenBothVal_generator = DataLoader(seenBothVal_dataset, **params)
    seenBothTest_generator = DataLoader(seenBothTest_dataset, **params)

    unseenDrugVal_generator = DataLoader(unseenDrugVal_dataset, **params)
    unseenDrugTest_generator = DataLoader(unseenDrugTest_dataset, **params)

    unseenProteinVal_generator = DataLoader(unseenProteinVal_dataset, **params)
    unseenProteinTest_generator = DataLoader(unseenProteinTest_dataset, **params)

    unseenBothVal_generator = DataLoader(unseenBothVal_dataset, **params)
    unseenBothTest_generator = DataLoader(unseenBothTest_dataset, **params)

    #冻结预训练模型的参数
    for param in protein_model.parameters():
        param.requires_grad = False
    for param in text_model.parameters():
        param.requires_grad = False

    #pdb.set_trace()
    model = MGNDTI(protein_model, text_model, **DTI_cfg).to(device=device)
    opt = torch.optim.Adam(
        model.parameters(), lr=DTI_cfg.SOLVER.LR, weight_decay=DTI_cfg.SOLVER.WEIGHT_DECAY
    )
    torch.backends.cudnn.benchmark = True
    trainer = Trainer(
        model,
        opt,
        device,
        training_generator,
        seenBothVal_generator,
        seenBothTest_generator,
        unseenDrugVal_generator,
        unseenDrugTest_generator,
        unseenProteinVal_generator,
        unseenProteinTest_generator,
        unseenBothVal_generator,
        unseenBothTest_generator,
        **DTI_cfg,
    )

    result = trainer.train()

    with open(os.path.join(output_path, "model_architecture.txt"), "w") as wf:
        wf.write(str(model))

    return result
        
if __name__ == "__main__":
    args, vars = parse_args()
    args.config = os.path.realpath(args.config)  #绝对路径
    cfg = util.load_config(args.config, context=vars)
    cfg.prompt.path = os.path.realpath(cfg.prompt.path)  # '/home/zhz/ProtST/data/zero_shot_retrieval/t2p_prompt_go_mf.txt'
    
    logger = util.get_root_logger()
    if comm.get_rank() == 0:
        logger.warning("Config file: %s" % args.config)
        logger.warning(pprint.pformat(cfg))

    #device = torch.device("cuda:1")
    device = torch.device(f'cuda:{args.cuda_id}' if torch.cuda.is_available() else 'cpu')

    #_dataset = build_dataset(cfg, logger)
    protein_model = build_protein_model(cfg, logger, device)
    text_model = build_text_model(cfg, logger, device)
    logit_scale = fetch_logit_scale(cfg, logger)

    #prompt_feature = prompt_embedding(cfg, text_model)
    result = mainDTI(protein_model, text_model)
    pdb.set_trace()
    preds = get_prediction(cfg, logger, device, _dataset, protein_model, logit_scale, prompt_feature)

    # get retrieval results
    assert preds.shape[1] == len(_dataset.pdb_files)
    _, topk_indices = torch.topk(preds, args.topk, dim=-1)
    with open(args.output_file, "w") as fout:
        for prompt_id in range(topk_indices.shape[0]):
            line = "\t".join([_dataset.pdb_files[i] for i in topk_indices[prompt_id]]) + "\n"
            fout.write(line)
    logger.warning("Output file: %s" % args.output_file)
