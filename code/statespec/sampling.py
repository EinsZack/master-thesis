"""
sampling.py

从 GSM8K main/test 集随机采样 100 条，
分成 4 组（每组 25 条），保存为 JSON 文件供推理脚本读取。

输出文件：./data/gsm8k/sample_100.json
格式：
{
  "meta": {
    "total": 100,
    "num_groups": 4,
    "group_size": 25,
    "seed": <seed>,
    "source": "gsm8k/main/test"
  },
  "groups": [
    [
      {"idx": <原始行号>, "question": "...", "answer": "..."},
      ...   // 25 条
    ],
    ...     // 共 4 组
  ]
}

用法：
  python sampling.py [--seed 42] [--output ./data/gsm8k/sample_100.json]
"""

import argparse
import json
import random
import os
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Sample 100 questions from GSM8K test set")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument(
        "--output",
        type=str,
        default="./data/gsm8k/sample_100.json",
        help="输出 JSON 路径（默认 ./data/gsm8k/sample_100.json）",
    )
    parser.add_argument(
        "--parquet",
        type=str,
        default="./data/gsm8k/main/test-00000-of-00001.parquet",
        help="GSM8K test parquet 路径",
    )
    parser.add_argument("--total", type=int, default=100, help="总采样数（默认 100）")
    parser.add_argument("--num_groups", type=int, default=4, help="分组数（默认 4）")
    args = parser.parse_args()

    assert args.total % args.num_groups == 0, \
        f"total ({args.total}) 必须能被 num_groups ({args.num_groups}) 整除"
    group_size = args.total // args.num_groups

    # 读取数据集
    df = pd.read_parquet(args.parquet)
    print(f"GSM8K test 集共 {len(df)} 条，从中随机采样 {args.total} 条（seed={args.seed}）")

    rng = random.Random(args.seed)
    indices = rng.sample(range(len(df)), args.total)
    indices.sort()   # 排序，方便复现时对照原始行号

    sampled = [
        {
            "idx": int(i),
            "question": df.iloc[i]["question"],
            "answer": df.iloc[i]["answer"],
        }
        for i in indices
    ]

    # 分组：前 group_size 条给 group 0，依次类推
    groups = [
        sampled[g * group_size: (g + 1) * group_size]
        for g in range(args.num_groups)
    ]

    output = {
        "meta": {
            "total": args.total,
            "num_groups": args.num_groups,
            "group_size": group_size,
            "seed": args.seed,
            "source": "gsm8k/main/test",
        },
        "groups": groups,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"已保存到 {args.output}")
    print(f"分组情况：{args.num_groups} 组 × {group_size} 条")
    for g, group in enumerate(groups):
        print(f"  Group {g}: idx={group[0]['idx']}~{group[-1]['idx']}  "
              f"首题: {group[0]['question'][:40]}...")


if __name__ == "__main__":
    main()
