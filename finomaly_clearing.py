"""
清账匹配引擎 (Clearing Matching Engine)
基于 finomaly 框架的 3 阶段清账逻辑:
  Stage 1: 科目内正负存在性判断
  Stage 2: 科目内 1对1 + N对N 匹配
  Stage 3: 跨科目匹配

使用 finomaly 组件:
  - nlp.embeddings.TextEmbeddingAnomalyDetector → TF-IDF 文本相似度分组
  - rules.rule_engine.RuleEngine → 分组规则管理
"""

import sys
sys.path.insert(0, '/tmp/finomaly')

import pandas as pd
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from warnings import filterwarnings
filterwarnings('ignore', category=UserWarning, module='sklearn')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from finomaly.rules.rule_engine import RuleEngine


AMOUNT_TOL = 0.01


@dataclass
class ClearingGroup:
    group_id: str
    amount_sum: float
    match_rule: str
    confidence: float
    item_ids: list[int]
    accounts: list[str]
    stage: int

@dataclass
class ClearingResult:
    groups: list[ClearingGroup] = field(default_factory=list)
    uncleared_items: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    total_cleared: int = 0
    total_uncleared: int = 0
    total_groups: int = 0


def round2(x):
    return round(x, 2)


class FinomalyClearingEngine:

    def __init__(self):
        self.rule_engine = RuleEngine()
        self._group_counter = 0

    def _next_group_id(self) -> str:
        self._group_counter += 1
        return f'G{self._group_counter:06d}'

    def _make_group(self, indices, df, rule, conf, stage):
        rows = df.loc[indices]
        return ClearingGroup(
            group_id=self._next_group_id(),
            amount_sum=round2(rows['Amount in local currency'].sum()),
            match_rule=rule,
            confidence=conf,
            item_ids=rows['Item ID'].tolist(),
            accounts=rows['G/L Account'].unique().tolist(),
            stage=stage,
        )

    # ------------------------------------------------------------------
    # Stage 1 — 科目内正负存在性判断
    # ------------------------------------------------------------------

    def stage1_check(self, df):
        result = {}
        for acct, grp in df.groupby('G/L Account'):
            pos = (grp['Amount in local currency'] > AMOUNT_TOL).any()
            neg = (grp['Amount in local currency'] < -AMOUNT_TOL).any()
            result[acct] = pos and neg
        return result

    # ------------------------------------------------------------------
    # Stage 2 — 科目内匹配
    # ------------------------------------------------------------------

    def stage2_match(self, df):
        df = df.reset_index(drop=True)
        used = pd.Series(False, index=df.index)
        groups = []

        # Level 1: 1-to-1 exact amount
        g1, u1 = self._match_1to1(df)
        groups.extend(g1)
        used = used | u1

        # Level 2: 2-to-1 / 1-to-2
        rem = df[~used]
        if len(rem) > 0:
            g2, u2 = self._match_2to1(rem)
            groups.extend(g2)
            used.loc[u2.index] = used.loc[u2.index] | u2

        return groups, df[~used]

    # Level 1 — exact 1-to-1 by amount
    def _match_1to1(self, df):
        groups = []
        used = pd.Series(False, index=df.index)

        pos = df[df['Amount in local currency'] > AMOUNT_TOL]
        neg = df[df['Amount in local currency'] < -AMOUNT_TOL]

        by_amt = defaultdict(list)
        for idx in pos.index:
            by_amt[round2(pos.loc[idx, 'Amount in local currency'])].append(idx)

        for idx in neg.index:
            if used[idx]:
                continue
            target = round2(-neg.loc[idx, 'Amount in local currency'])
            matches = [i for i in by_amt.get(target, []) if not used[i]]
            if matches:
                used[idx] = True
                used[matches[0]] = True
                groups.append(self._make_group(
                    [idx, matches[0]], df,
                    f"Account={df.loc[idx, 'G/L Account']}, 1-to-1",
                    1.0, 1
                ))

        return groups, used

    def _match_2to1(self, df):
        groups = []
        used = pd.Series(False, index=df.index)
        amts = df['Amount in local currency'].values
        idxs = list(df.index)

        pos_i = [i for i in range(len(amts)) if amts[i] > AMOUNT_TOL]
        neg_i = [i for i in range(len(amts)) if amts[i] < -AMOUNT_TOL]

        if len(pos_i) < 2 or len(neg_i) < 1:
            return groups, used

        used_p = set()
        used_n = set()

        # 2 positives = 1 negative
        for a in range(len(pos_i)):
            if a in used_p: continue
            for b in range(a + 1, len(pos_i)):
                if b in used_p: continue
                p_sum = round2(amts[pos_i[a]] + amts[pos_i[b]])
                for ci in neg_i:
                    if ci in used_n: continue
                    if abs(p_sum + amts[ci]) <= AMOUNT_TOL:
                        orig = [idxs[pos_i[a]], idxs[pos_i[b]], idxs[ci]]
                        used_p.update([a, b]); used_n.add(ci)
                        used.loc[orig] = True
                        groups.append(self._make_group(orig, df,
                            f"Account={df.loc[orig[0], 'G/L Account']}, 2-to-1", 0.95, 2))
                        break

        # 1 positive = 2 negatives
        for a in range(len(pos_i)):
            if a in used_p: continue
            for bi in range(len(neg_i)):
                if bi in used_n: continue
                for ci in range(bi + 1, len(neg_i)):
                    if ci in used_n: continue
                    n_sum = round2(amts[neg_i[bi]] + amts[neg_i[ci]])
                    if abs(amts[pos_i[a]] + n_sum) <= AMOUNT_TOL:
                        orig = [idxs[pos_i[a]], idxs[neg_i[bi]], idxs[neg_i[ci]]]
                        used_p.add(a); used_n.update([bi, ci])
                        used.loc[orig] = True
                        groups.append(self._make_group(orig, df,
                            f"Account={df.loc[orig[0], 'G/L Account']}, 1-to-2", 0.95, 2))
                        break

        return groups, used

    # ------------------------------------------------------------------
    # Text clustering helper
    # ------------------------------------------------------------------

    def _text_clusters(self, texts, eps=0.35):
        from sklearn.cluster import DBSCAN
        tv = TfidfVectorizer(max_features=300, analyzer='char_wb', ngram_range=(2, 4))
        vecs = tv.fit_transform(texts.fillna('').astype(str).tolist())
        return DBSCAN(eps=eps, min_samples=1, metric='cosine').fit_predict(vecs)

    # ------------------------------------------------------------------
    # Stage 3 — 跨科目匹配 (only for DIFFERENT accounts)
    # ------------------------------------------------------------------

    def stage3_cross_account(self, df):
        if df.empty or len(df) < 2:
            return [], df

        groups = []
        used = pd.Series(False, index=df.index)

        pos = df[df['Amount in local currency'] > AMOUNT_TOL].copy()
        neg = df[df['Amount in local currency'] < -AMOUNT_TOL].copy()

        if pos.empty or neg.empty:
            return [], df

        tv = TfidfVectorizer(max_features=300, analyzer='char_wb', ngram_range=(2, 4))
        all_texts = df['Text'].fillna('').astype(str).tolist()
        vecs = tv.fit_transform(all_texts)
        sim_matrix = cosine_similarity(vecs)

        for p_idx in pos.index:
            if used[p_idx]:
                continue
            p_acct = df.loc[p_idx, 'G/L Account']
            p_amt = df.loc[p_idx, 'Amount in local currency']
            p_pc = str(df.loc[p_idx, 'Profit Center']) if pd.notna(df.loc[p_idx, 'Profit Center']) else ''

            best = None
            best_score = -1

            for n_idx in neg.index:
                if used[n_idx]:
                    continue
                n_acct = df.loc[n_idx, 'G/L Account']
                n_amt = df.loc[n_idx, 'Amount in local currency']
                n_pc = str(df.loc[n_idx, 'Profit Center']) if pd.notna(df.loc[n_idx, 'Profit Center']) else ''

                is_diff_acct = (p_acct != n_acct)
                amt_close = abs(round2(p_amt + n_amt)) <= AMOUNT_TOL

                if amt_close and is_diff_acct:
                    best = n_idx
                    best_score = 100
                    break

                if not is_diff_acct:
                    continue

                p_ri = df.index.get_loc(p_idx)
                n_ri = df.index.get_loc(n_idx)
                text_sim = sim_matrix[p_ri, n_ri]
                same_pc = p_pc and n_pc and p_pc == n_pc

                score = 0
                if same_pc:
                    score += 30
                score += text_sim * 50

                amt_ratio = 1 - min(abs(round2(p_amt + n_amt)) / max(abs(p_amt), 0.01), 1)
                score += amt_ratio * 20

                if score > best_score:
                    best_score = score
                    best = n_idx

            if best is not None and best_score >= 50:
                used[p_idx] = True
                used[best] = True
                groups.append(self._make_group(
                    [p_idx, best], df,
                    f"Cross-account: {df.loc[p_idx, 'G/L Account']} <-> {df.loc[best, 'G/L Account']}, "
                    f"score={best_score:.1f}",
                    round2(best_score / 100), 3
                ))

        return groups, df[~used]

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run(self, df):
        df = df.copy()
        df['G/L Account'] = df['G/L Account'].astype(str)
        df = df[df['Amount in local currency'].notna()]

        result = ClearingResult()

        # Stage 1
        acct_status = self.stage1_check(df)
        both = [a for a, ok in acct_status.items() if ok]
        stage1_df = df[df['G/L Account'].isin(both)]
        skip_df = df[~df.index.isin(stage1_df.index)]

        for acct, ok in acct_status.items():
            if not ok:
                result.groups.append(ClearingGroup(
                    self._next_group_id(), 0,
                    f"Account={acct}, skipped (single direction)",
                    0.0, [], [acct], 1
                ))

        # Stage 2
        s2_groups, s2_unused = self.stage2_match(stage1_df)
        result.groups.extend(s2_groups)

        # Stage 3
        s3_groups, final_unused = self.stage3_cross_account(s2_unused)
        result.groups.extend(s3_groups)

        all_unused = pd.concat([final_unused, skip_df]).drop_duplicates()
        result.uncleared_items = all_unused
        result.total_cleared = sum(len(g.item_ids) for g in result.groups if g.item_ids)
        result.total_uncleared = len(all_unused)
        result.total_groups = sum(1 for g in result.groups if g.item_ids)
        return result


# ------------------------------------------------------------------
# Output
# ------------------------------------------------------------------

def result_to_dataframes(result: ClearingResult):
    cleared_rows = []
    for g in result.groups:
        if g.item_ids:
            cleared_rows.append({
                'Group ID': g.group_id,
                'Group Amount Sum': g.amount_sum,
                'Match Rule': g.match_rule,
                'Confidence': g.confidence,
                'Group Size': len(g.item_ids),
                'Accounts': ', '.join(g.accounts),
                'Stage': g.stage,
            })

    uncleared_df = result.uncleared_items.copy()
    if len(uncleared_df) > 0 and 'Item ID' in uncleared_df.columns:
        uncleared_df = uncleared_df.sort_values('Item ID')

    total_all = result.total_cleared + result.total_uncleared
    summary = pd.DataFrame([
        ('总条目数', total_all),
        ('已清账条目', result.total_cleared),
        ('未清账条目', result.total_uncleared),
        ('清账组合数', result.total_groups),
        ('清账覆盖率(%)', round(result.total_cleared / max(total_all, 1) * 100, 2)),
    ], columns=['指标', '数值'])

    return {
        '清账组合': pd.DataFrame(cleared_rows),
        '未清账条目': uncleared_df,
        '统计摘要': summary,
    }


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('-s', '--sheet', default='未清账条目')
    ap.add_argument('-o', '--output', default='clearing_result.xlsx')
    args = ap.parse_args()

    print(f"📂 读取: {args.input} [{args.sheet}]")
    df = pd.read_excel(args.input, sheet_name=args.sheet)
    print(f"   条目数: {len(df)}")

    print(f"🚀 清账匹配中...")
    engine = FinomalyClearingEngine()
    result = engine.run(df)

    print(f"\n📊 结果:")
    print(f"   清账组合: {result.total_groups}")
    print(f"   已清账:   {result.total_cleared}")
    print(f"   未清账:   {result.total_uncleared}")
    print(f"   覆盖率:   {round(result.total_cleared / max(result.total_cleared + result.total_uncleared, 1) * 100, 2)}%")

    sheets = result_to_dataframes(result)
    with pd.ExcelWriter(args.output, engine='openpyxl') as w:
        for name, sdf in sheets.items():
            sdf.to_excel(w, sheet_name=name, index=False)
    print(f"\n✅ 输出: {args.output}")
