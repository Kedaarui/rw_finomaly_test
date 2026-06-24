"""
快捷运行脚本: 处理列名映射, 调用 finomaly_miner 并输出结果 Excel
"""
import sys; sys.path.insert(0, '/tmp/finomaly')
import pandas as pd
import warnings; warnings.filterwarnings('ignore')
from finomaly_miner import run
import argparse

COLUMN_ALIASES = {
    'G/L Account': ['G/L Account', 'Account', 'GL Account', 'GLAccount'],
    'Profit Center': ['Profit Center', 'Profit_Center', 'ProfitCenter'],
    'Trading partner': ['Trading partner', 'Trading Partner', 'Trading_Partner', 'TradingPartner'],
    'Assignment': ['Assignment'],
    'Reference': ['Reference'],
    'Document Type': ['Document Type', 'Document_Type', 'DocumentType'],
    'Amount in local currency': ['Amount in local currency', 'Amount in Local Currency',
                                  'Amount', 'Local Amount'],
    'Text': ['Text', 'Document Header Text', 'Header Text'],
}


def normalize_columns(df):
    """将常见列名变体映射为 miner 期望的标准列名。"""
    mapping = {}
    for standard, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                mapping[alias] = standard
                break
    return df.rename(columns=mapping)


def main():
    ap = argparse.ArgumentParser(description='Finomaly Miner — 快捷运行')
    ap.add_argument('input', help='输入 Excel 文件')
    ap.add_argument('-s', '--sheet', default=None,
                    help='Sheet 名称 (默认自动选择第一个非空 sheet)')
    ap.add_argument('-o', '--output', default=None,
                    help='输出 Excel 文件路径 (默认: {input}_result.xlsx)')
    ap.add_argument('--master', default=None,
                    help='Master rules 文件路径')
    ap.add_argument('--model', default='nmf_model.joblib',
                    help='ML 模型文件路径')
    ap.add_argument('-n', '--top-n', type=int, default=15)
    ap.add_argument('--partial', action='store_true',
                    help='增量训练')
    args = ap.parse_args()

    # 读取数据
    xl = pd.ExcelFile(args.input)
    sheet = args.sheet
    if sheet is None:
        sheet = xl.sheet_names[0]
        print(f"自动选择 sheet: [{sheet}]")

    df = pd.read_excel(args.input, sheet_name=sheet)
    df = normalize_columns(df)

    # 确保必要列存在
    if 'G/L Account' not in df.columns:
        print("错误: 找不到科目列 (G/L Account / Account)")
        sys.exit(1)
    if 'Amount in local currency' not in df.columns:
        print("错误: 找不到金额列 (Amount in local currency)")
        sys.exit(1)

    # 补全缺失列
    for col in ['Profit Center', 'Trading partner', 'Reference', 'Assignment',
                'Document Type', 'Text']:
        if col not in df.columns:
            df[col] = ''

    df['G/L Account'] = df['G/L Account'].astype(str)
    df = df[df['Amount in local currency'].notna()]
    df_orig = df.copy()
    print(f"条目数: {len(df)}", flush=True)

    # 输出路径
    if args.output is None:
        base = args.input.rsplit('.', 1)[0]
        args.output = f'{base}_result.xlsx'

    # 运行挖掘
    rules, remaining, all_matched = run(
        df, top_n=args.top_n,
        model_path=args.model,
        partial=args.partial,
        master_rules_path=args.master,
    )

    # ── 输出 Excel ──
    review_rows = []
    for i, r in enumerate(rules):
        if r.source != 'ml':
            continue
        for part in r.group_keys.split('|'):
            field, value = part.split('=', 1) if '=' in part else (part, '')
            review_rows.append(dict(
                规则ID=f'ML-{i+1:03d}', 科目=r.account,
                规则字符串=r.group_keys, 字段=field, 字段值=value,
                字段说明='(空)' if not value else '',
                Score=r.total_score, 审核状态='pending', 审核备注='',
            ))
    review_df = pd.DataFrame(review_rows) if review_rows else pd.DataFrame()

    rule_rows = []
    for r in rules:
        rule_rows.append({
            'Account': r.account, 'Rule': r.group_keys,
            'Total Score': r.total_score, 'Match Rate': r.match_rate,
            'Amount Rate': r.amount_rate, 'Compactness': r.avg_compactness,
            'Matched Groups': r.zero_sum_groups,
            'Matched Items': r.matched_items, 'Total Items': r.total_items,
            'Source': r.source,
        })

    detail_rows = []
    for g in all_matched:
        for item_id in g.item_ids:
            base = df_orig.loc[item_id].to_dict() if item_id in df_orig.index else {}
            detail_rows.append({**{'Group ID': g.group_id, 'Rule': g.rule,
                'Score': g.confidence, 'Amount Sum': g.amount_sum}, **base})
    detail_df = pd.DataFrame(detail_rows) if detail_rows else pd.DataFrame()
    if not detail_df.empty:
        detail_df = detail_df.sort_values('Group ID').reset_index(drop=True)

    group_df = pd.DataFrame([{
        'Group ID': g.group_id, 'Rule': g.rule,
        'Score': g.confidence, 'Amount Sum': g.amount_sum,
        'Account': g.account, 'Items': len(g.item_ids),
    } for g in all_matched]) if all_matched else pd.DataFrame()

    used = set()
    for g in all_matched:
        used.update(g.item_ids)
    remaining_cleared = df_orig.drop(index=list(used), errors='ignore')

    matched_items = sum(len(g.item_ids) for g in all_matched)
    summary = pd.DataFrame([
        ('总条目数', len(df_orig)),
        ('已匹配条目', matched_items),
        ('未匹配条目', len(remaining_cleared)),
        ('挖掘规则数', len(rules)),
        ('Master规则数', sum(1 for r in rules if r.source == 'master')),
        ('ML发现规则数', sum(1 for r in rules if r.source == 'ml')),
        ('覆盖率(%)', round(matched_items / max(len(df_orig), 1) * 100, 2)),
    ], columns=['指标', '数值'])

    with pd.ExcelWriter(args.output, engine='openpyxl') as w:
        pd.DataFrame(rule_rows).to_excel(w, sheet_name='规则报告', index=False)
        if not group_df.empty:
            group_df.to_excel(w, sheet_name='匹配组汇总', index=False)
        if not detail_df.empty:
            detail_df.to_excel(w, sheet_name='匹配明细', index=False)
        if not review_df.empty:
            review_df.to_excel(w, sheet_name='待审核规则', index=False)
        remaining_cleared.to_excel(w, sheet_name='未清账条目', index=False)
        summary.to_excel(w, sheet_name='统计摘要', index=False)

    print(f"\n输出: {args.output}", flush=True)
    if not review_df.empty:
        print(f"待审核规则: {review_df['规则ID'].nunique()} 条 → "
              f"打开 '{args.output}' 的 '待审核规则' sheet 填写审核状态", flush=True)


if __name__ == '__main__':
    main()
