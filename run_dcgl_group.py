#!/usr/bin/env python
# -*- coding: utf-8 -*-
import setproctitle
import random, os, datetime, heapq, multiprocessing, numpy as np, torch
from tqdm import tqdm
from prettytable import PrettyTable
from time import time
from logging import getLogger
from collections import defaultdict

from utils.parser import parse_args_dcgl as parse_args
from utils.data_loader import load_data, generate_kg_batch
from modules.DCGL.DCGL import DCGL
from utils.evaluator_group import Evaluator
from utils.helper import early_stopping, init_logger
from utils.sampler import UniformSampler

seed = 2020
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

sampling = UniformSampler(seed)
setproctitle.setproctitle('EXP@KGCL_llm')

def neg_sampling_cpp(train_cf_pairs, train_user_dict):
    t0 = time()
    neg_items = sampling.sample_negative(
        train_cf_pairs[:, 0], n_items, train_user_dict, 1
    )
    train_cf_triples = np.concatenate(
        [train_cf_pairs, np.asarray(neg_items)], axis=1
    )
    logger.info('neg_sampling_cpp time: %.2fs', time() - t0)
    logger.info('train_cf_triples shape: %s', train_cf_triples.shape)
    return train_cf_triples

def get_feed_dict(train_cf_with_neg, start, end):
    entity_pairs = torch.from_numpy(train_cf_with_neg[start:end]).to(device).long()
    return {
        'users'      : entity_pairs[:, 0],
        'pos_items'  : entity_pairs[:, 1],
        'neg_items'  : entity_pairs[:, 2],
        'batch_start': start
    }

if __name__ == '__main__':
    try:

        args   = parse_args()
        device = torch.device(f"cuda:{args.gpu_id}") if args.cuda else torch.device("cpu")

        log_fn = init_logger(args)
        logger = getLogger()
        logger.info('PID: %d', os.getpid())
        logger.info("DESC: %s\n", args.desc)

        (train_cf, test_cf, user_dict, n_params, graph,
         kg_dict, adj_mat, llm_emb,
         item_popularity, user_popularity,
         user_pre_embed, item_pre_embed) = load_data(args)

        n_users     = n_params['n_users']
        n_items     = n_params['n_items']
        n_entities  = n_params['n_entities']
        n_relations = n_params['n_relations']
        n_nodes     = n_params['n_nodes']

        model = DCGL(
            n_params, args, graph, adj_mat, llm_emb,
            item_popularity, user_popularity,
            user_pre_embed, item_pre_embed
        ).to(device)
        model.print_shapes()

        if args.dataset == 'book-crossing':
            args.batch_size = 512
            args.kg_batch_size = 2048
            args.test_batch_size = 1024
            args.lr = 5e-4
        rec_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        kg_optimizer  = torch.optim.Adam(model.parameters(), lr=args.lr)
        evaluator     = Evaluator(args)

        test_interval   = 1
        early_stop_step = 10
        cur_best_pre_0  = 0
        cur_stopping_step = 0
        should_stop       = False

        logger.info("start training ...")
        for epoch in range(args.epoch):
            train_cf_with_neg = neg_sampling_cpp(train_cf, user_dict['train_user_set'])
            idx = np.arange(len(train_cf))
            np.random.shuffle(idx)
            train_cf_with_neg = train_cf_with_neg[idx]

            aug_views = model.get_aug_views()
            model.train()
            loss_dict_epoch = defaultdict(float)
            t_train_s = time()

            with tqdm(total=len(train_cf)//args.batch_size, desc=f"Epoch {epoch}") as pbar:
                s = 0
                while s + args.batch_size <= len(train_cf):
                    batch = get_feed_dict(train_cf_with_neg, s, s + args.batch_size)
                    batch['aug_views'] = aug_views
                    loss, loss_dict = model(batch)

                    rec_optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    rec_optimizer.step()

                    for k, v in loss_dict.items():
                        loss_dict_epoch[k] += v / len(train_cf)
                    s += args.batch_size
                    pbar.update(1)

            n_kg_batch = n_params['n_triplets'] // args.kg_batch_size
            kg_total_loss = 0
            for _ in tqdm(range(1, n_kg_batch + 1), leave=False, desc="KG batch"):
                h,r,pt,nt = generate_kg_batch(
                    kg_dict, args.kg_batch_size, n_params['n_entities']
                )
                h,r,pt,nt = map(lambda x:x.to(device), (h,r,pt,nt))
                kg_loss = (model.calc_kg_loss_transE(h,r,pt,nt) +
                           model.llm_calc_kg_loss_transE(h,r,pt,nt)) / 2
                kg_optimizer.zero_grad(set_to_none=True)
                kg_loss.backward()
                kg_optimizer.step()
                kg_total_loss += kg_loss.item()
            logger.info('KG Training: Epoch %d | mean loss %.4f',
                        epoch, kg_total_loss / n_kg_batch)

            if epoch % test_interval == 0:
                t_test_s = time()
                model.eval()
                with torch.no_grad():
                    ret = evaluator.test(
                        model, user_dict, n_params
                    )
                t_test_e = time()

                tbl = PrettyTable(field_names=[
                    "Epoch", "train-s", "test-s",
                    "Loss",  "recall", "ndcg"
                ])
                tbl.add_row([
                    epoch,
                    f"{time()-t_train_s:.1f}s",
                    f"{t_test_e-t_test_s:.1f}s",
                    list(loss_dict_epoch.values()),
                    ret['overall_recall'],
                    ret['overall_ndcg']
                ])
                logger.info("\n%s", tbl)

                def _fmt_group(gdict):
                    lines = []
                    for name, info in gdict.items():
                        lines.append(
                            f"{name:10s}  n={info['cnt']:4d}  "
                            f"recall={info['recall']:.4f}  "
                            f"ndcg={info['ndcg']:.4f}"
                        )
                    return "\n".join(lines)

                logger.info("User-groups:\n%s", _fmt_group(ret['user_groups']))
                logger.info("Item-groups:\n%s", _fmt_group(ret['item_groups']))

                cur_best_pre_0, cur_stopping_step, should_stop = early_stopping(
                    ret['overall_recall'], cur_best_pre_0,
                    cur_stopping_step, expected_order='acc',
                    flag_step=early_stop_step
                )
                if should_stop:
                    break

        logger.info('Finished. Early stopped at %d. Best recall@%d=%.4f',
                    epoch, evaluator.Ks[0], cur_best_pre_0)

    except Exception as e:
        logger.exception(e)
