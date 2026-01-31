from .metrics import precision_at_k, recall_at_k, ndcg_at_k, hit_at_k
import torch, numpy as np, heapq, multiprocessing
from collections import defaultdict
from tqdm import tqdm

cores = max(1, multiprocessing.cpu_count() // 2)


class Evaluator:
    def __init__(self, args):
        self.args       = args
        self.Ks         = eval(args.Ks)
        self.K_min      = self.Ks[0]
        self.device     = torch.device(f"cuda:{args.gpu_id}") if args.cuda else torch.device("cpu")
        self.batch_size = args.test_batch_size


    @staticmethod
    def _topK(r, test_items, K):
        pool = {i: r[i] for i in test_items}
        return heapq.nlargest(K, pool, key=pool.get)


    def _eval_user(self, uid, rating_vec, usr_cnt, item_grp_map):
        train_items = self.train_set.get(uid, [])
        test_items  = list(set(range(self.n_items)) - set(train_items))
        gt_items    = self.test_set[uid]

        top_items = self._topK(rating_vec, test_items, max(self.Ks))
        r_full    = [1 if i in gt_items else 0 for i in top_items]

        rec = recall_at_k(r_full, self.K_min, len(gt_items))
        ndg = ndcg_at_k  (r_full, self.K_min, gt_items)

        item_stats = {}
        for gid in range(4):
            gt_g = [i for i in gt_items if item_grp_map[i] == gid]
            if not gt_g: continue
            r_g = [1 if (item_grp_map[it]==gid and it in gt_items) else 0
                   for it in top_items[:self.K_min]]
            item_stats[gid] = (
                recall_at_k(r_g, self.K_min, len(gt_g)),
                ndcg_at_k  (r_g, self.K_min, gt_g)
            )
        return uid, rec, ndg, item_stats, usr_cnt


    def test(self, model, user_dict, n_params):
        self.n_items = n_params['n_items']
        self.n_users = n_params['n_users']
        self.train_set = user_dict['train_user_set']
        self.test_set  = user_dict['test_user_set']
        test_users = list(self.test_set.keys())

        usr_cnt = np.zeros(self.n_users, dtype=np.int32)
        itm_cnt = np.zeros(self.n_items, dtype=np.int32)
        for u,its in self.train_set.items():
            usr_cnt[u] += len(its); itm_cnt[list(its)] += 1
        for u,its in self.test_set.items():
            usr_cnt[u] += len(its); itm_cnt[list(its)] += 1

        def u_gid(c): return 0 if c<18 else 1 if c<36 else 2 if c<72 else 3
        def i_gid(c): return 0 if c<12 else 1 if c<24 else 2 if c<48 else 3

        item_grp_map = np.array([i_gid(c) for c in itm_cnt], dtype=np.int8)

        usr_grp_cnt = defaultdict(int)
        for c in usr_cnt: usr_grp_cnt[u_gid(c)] += 1
        itm_grp_cnt = defaultdict(int)
        for g in item_grp_map: itm_grp_cnt[g] += 1

        (u0,i0), (u1,i1) = model.generate()
        u0,i0,u1,i1 = map(lambda x:x.to(self.device), (u0,i0,u1,i1))

        item_ids = torch.arange(self.n_items, device=self.device)
        _, i_gate = model.gated_fusion(i0, i1, item_ids, 'item') 
        i_gate_c = i_gate

        inv_i_gate = 1.0 - i_gate_c

        score_mat = np.zeros((len(test_users), self.n_items), dtype=np.float32)
        for idx in tqdm(range(0, len(test_users), self.batch_size), desc="Scoring"):
            u_batch = test_users[idx:idx+self.batch_size]
            u_idx   = torch.tensor(u_batch, device=self.device)

            u0_b, u1_b = u0[u_idx], u1[u_idx]
            s0 = model.rating(u0_b, i0).cpu().numpy()
            s1 = model.rating(u1_b, i1).cpu().numpy()

            _, u_gate = model.gated_fusion(u0_b, u1_b, u_idx, 'user')
            inv_u_gate = 1.0 - u_gate

            w1_raw = (u_gate @ i_gate_c.t()).cpu().numpy()
            w2_raw = (inv_u_gate @ inv_i_gate.t()).cpu().numpy()

            denom = w1_raw + w2_raw + 1e-8
            w1 = w1_raw / denom
            w2 = w2_raw / denom

            score_mat[idx:idx+len(u_batch)] = w1 * s1 + w2 * s0

        pool = multiprocessing.Pool(cores)
        args_iter = ((uid, score_mat[i], usr_cnt[uid], item_grp_map)
                     for i,uid in enumerate(test_users))
        res_iter = pool.starmap(self._eval_user, args_iter)
        pool.close(); pool.join()

        overall_rec = overall_ndg = 0.0
        usr_sum = {g:{'rec':0.,'ndg':0.,'cnt':0} for g in range(4)}
        itm_sum = {g:{'rec':0.,'ndg':0.,'cnt':0} for g in range(4)}

        for uid,rec,ndg,itm_stat,uc in res_iter:
            overall_rec += rec; overall_ndg += ndg
            ug = u_gid(uc)
            usr_sum[ug]['rec'] += rec; usr_sum[ug]['ndg'] += ndg; usr_sum[ug]['cnt'] += 1
            for gid,(rg,ng) in itm_stat.items():
                itm_sum[gid]['rec'] += rg; itm_sum[gid]['ndg'] += ng; itm_sum[gid]['cnt'] += 1

        n_eval = len(test_users)
        res = dict(
            overall_recall = overall_rec / n_eval,
            overall_ndcg   = overall_ndg / n_eval,
            user_groups    = {},
            item_groups    = {}
        )
        u_names = ['[0,18)','[18,36)','[36,72)','[72+)']
        i_names = ['[0,12)','[12,24)','[24,48)','[48+)']

        for g,nm in enumerate(u_names):
            info = usr_sum[g]; c = max(info['cnt'],1)
            res['user_groups'][nm] = dict(
                cnt   = usr_grp_cnt[g],
                recall= info['rec']/c,
                ndcg  = info['ndg']/c
            )
        for g,nm in enumerate(i_names):
            info = itm_sum[g]; c = max(info['cnt'],1)
            res['item_groups'][nm] = dict(
                cnt   = itm_grp_cnt[g],
                recall= info['rec']/c,
                ndcg  = info['ndg']/c
            )
        return res
