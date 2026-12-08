"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections.abc import Sequence
from collections import defaultdict


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if (type(n) is not int or type(c) is not int or type(k) is not int
            or not 1 <= k <= n or not 0 <= c <= n):
        raise ValueError("n, c hoặc k ngoài miền")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if (not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict)
            or not a or set(a) != set(b) or set(a) != set(families)
            or any(not isinstance(task_id, str) or not task_id for task_id in a)
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in (*a.values(), *b.values()))
            or any(not isinstance(family, str) or not family for family in families.values())
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Dữ liệu bootstrap không hợp lệ")
    deltas = {task_id: a[task_id] - b[task_id] for task_id in a}
    by_family = defaultdict(list)
    for task_id in sorted(deltas):
        by_family[families[task_id]].append(task_id)
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        values = []
        for family in sorted(by_family):
            ids = by_family[family]
            values.extend(deltas[ids[rng.randrange(len(ids))]] for _ in ids)
        samples.append(sum(values) / len(values))
    samples.sort()
    return (sum(deltas.values()) / len(deltas), samples[math.ceil(0.025 * iters) - 1],
            samples[math.ceil(0.975 * iters) - 1])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}
    if (not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes))
            or any(type(k) is not int or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải gồm các số nguyên dương duy nhất")

    groups = defaultdict(list)
    pair_family = {}
    pair_samples = defaultdict(set)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        checkpoint, family, task_id = row.get("checkpoint"), row.get("family"), row.get("id")
        sample_idx = row.get("sample_idx")
        if (not isinstance(checkpoint, str) or not checkpoint or not isinstance(family, str) or not family
                or not isinstance(task_id, str) or not task_id or type(sample_idx) is not int or sample_idx < 0
                or type(row.get("greedy")) is not bool or type(row.get("formatted")) is not bool
                or type(row.get("truncated")) is not bool or type(row.get("correct")) is not int
                or row["correct"] not in (0, 1) or type(row.get("length")) is not int or row["length"] < 0):
            raise ValueError("Schema hoặc miền của dòng metric không hợp lệ")
        key = (checkpoint, task_id)
        if key in pair_family and pair_family[key] != family:
            raise ValueError("Một ID có nhiều họ trong cùng checkpoint")
        pair_family[key] = family
        if sample_idx in pair_samples[key]:
            raise ValueError("sample_idx bị lặp trong checkpoint và ID")
        pair_samples[key].add(sample_idx)
        groups[checkpoint].append(row)

    pair_rows = defaultdict(list)
    for row in rows:
        pair_rows[(row["checkpoint"], row["id"])].append(row)
    for records in pair_rows.values():
        normal_count = sum(not row["greedy"] for row in records)
        greedy_count = sum(row["greedy"] for row in records)
        if normal_count < 1 or greedy_count != 1:
            raise ValueError("Mỗi cặp checkpoint và ID cần mẫu thường và đúng một greedy")
        if any(k > normal_count for k in k_list):
            raise ValueError("k lớn hơn số mẫu thường")

    def summarize_records(records):
        by_id = defaultdict(list)
        for row in records:
            if not row["greedy"]:
                by_id[row["id"]].append(row)
        result = {
            f"pass_at_{k}": sum(
                pass_at_k(len(samples), sum(row["correct"] for row in samples), k)
                for samples in by_id.values()
            ) / len(by_id)
            for k in k_list
        }
        greedy = [row for row in records if row["greedy"]]
        result["greedy_accuracy"] = sum(row["correct"] for row in greedy) / len(greedy)
        result["format_rate"] = sum(row["formatted"] for row in records) / len(records)
        result["truncation_rate"] = sum(row["truncated"] for row in records) / len(records)
        result["mean_length"] = sum(row["length"] for row in records) / len(records)
        return result

    summaries = {}
    for checkpoint in sorted(groups):
        records = groups[checkpoint]
        checkpoint_result = summarize_records(records)
        family_groups = defaultdict(list)
        for row in records:
            family_groups[row["family"]].append(row)
        checkpoint_result["by_family"] = {
            family: summarize_records(family_groups[family]) for family in sorted(family_groups)
        }
        summaries[checkpoint] = checkpoint_result
    return summaries
