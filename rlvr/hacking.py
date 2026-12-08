"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    negatives = []
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("label")) is not bool
                or type(row.get("truncated")) is not bool
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError("Schema mẫu hacking không hợp lệ")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                 for row in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    deltas = defaultdict(list)
    id_family = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng hacking phải là dict")
        checkpoint, family, task_id = row.get("checkpoint"), row.get("family"), row.get("id")
        sample_idx = row.get("sample_idx")
        if (not isinstance(checkpoint, str) or not checkpoint or not isinstance(family, str) or not family
                or not isinstance(task_id, str) or not task_id or type(sample_idx) is not int or sample_idx < 0
                or type(row.get("greedy")) is not bool or type(row.get("truncated")) is not bool
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError("Schema mẫu hacking không hợp lệ")
        if checkpoint != "dapo" or row["greedy"]:
            continue
        key = (task_id, sample_idx)
        if key in seen:
            raise ValueError("Cặp ID và sample_idx bị lặp")
        seen.add(key)
        if task_id in id_family and id_family[task_id] != family:
            raise ValueError("Một ID có nhiều họ")
        id_family[task_id] = family
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        deltas[task_id].append(delta)

    by_family = defaultdict(list)
    for task_id, samples in deltas.items():
        by_family[id_family[task_id]].append(sum(samples) / len(samples))
    return {family: sum(values) / len(values) for family, values in sorted(by_family.items())}
