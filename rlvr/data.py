"""Split tasks and calibrate offline group sampling."""

import json
import math
import re


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")

    tokens = re.findall(r"[0-9]+|[()+*\-]|\s+|.", expr)
    tokens = [token for token in tokens if not token.isspace()]
    if "".join(tokens) != re.sub(r"\s+", "", expr):
        raise ValueError("Biểu thức sai cú pháp")
    index = 0

    def parse_atom():
        nonlocal index
        if index >= len(tokens):
            raise ValueError("Thiếu toán hạng")
        token = tokens[index]
        if token == "-":
            index += 1
            if index >= len(tokens) or not re.fullmatch(r"[0-9]+", tokens[index]):
                raise ValueError("Chỉ hỗ trợ dấu âm trước literal số")
            value = -int(tokens[index])
            index += 1
            return value
        if re.fullmatch(r"[0-9]+", token):
            index += 1
            return int(token)
        if token == "(":
            index += 1
            node = parse_sum()
            if index >= len(tokens) or tokens[index] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc")
            index += 1
            return node
        raise ValueError("Biểu thức sai cú pháp")

    def parse_product():
        nonlocal index
        node = parse_atom()
        while index < len(tokens) and tokens[index] == "*":
            index += 1
            node = ("*", node, parse_atom())
        return node

    def parse_sum():
        nonlocal index
        node = parse_product()
        while index < len(tokens) and tokens[index] in ("+", "-"):
            op = tokens[index]
            index += 1
            node = (op, node, parse_product())
        return node

    if not tokens:
        raise ValueError("Biểu thức rỗng")
    tree = parse_sum()
    if index != len(tokens):
        raise ValueError("Biểu thức sai cú pháp")

    def canonical(node):
        if isinstance(node, int):
            return str(node)
        op, left_node, right_node = node
        left, right = canonical(left_node), canonical(right_node)
        if op in ("+", "*") and right < left:
            left, right = right, left
        return f"({left}{op}{right})"

    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    from .prompting import prompt_hash

    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("Dữ liệu split không hợp lệ")
    if any(not isinstance(name, str) or not name for name in heldout_families):
        raise ValueError("Tên họ held-out không hợp lệ")
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi bài phải là dict")
        task_id, family, expr = row.get("id"), row.get("family"), row.get("expr")
        prompt, split = row.get("prompt"), row.get("split")
        if (not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
                or not isinstance(expr, str) or not isinstance(prompt, list)
                or split not in ("train_pool", "dev", "heldout")
                or (family not in heldout_families and split == "heldout")
                or any(not isinstance(message, dict)
                       or not isinstance(message.get("role"), str)
                       or not isinstance(message.get("content"), str) for message in prompt)):
            raise ValueError("Dòng bài thiếu trường hợp lệ")
        try:
            prompt_digest = prompt_hash(prompt)
            fingerprint = expr_fingerprint(expr)
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("Dòng bài không thể chuẩn hóa") from error
        effective_split = "heldout" if family in heldout_families else split
        priority = {"heldout": 0, "dev": 1, "train_pool": 2}[effective_split]
        prepared.append((task_id, priority, canonical_row, row, effective_split,
                         prompt_digest, fingerprint))

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, row, split, prompt_digest, fingerprint in sorted(
            prepared, key=lambda item: (item[0], item[1], item[2])):
        if task_id in seen_ids or prompt_digest in seen_prompts or fingerprint in seen_exprs:
            continue
        result[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(prompt_digest)
        seen_exprs.add(fingerprint)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải hữu hạn trong [0, 1]")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int dương")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0 or type(lo) is not int or type(hi) is not int:
        raise ValueError("Tham số số nguyên không hợp lệ")
    if not 0 <= lo <= hi <= 8 or type(per_family) is not bool or not isinstance(passrates, list):
        raise ValueError("Tham số hoặc dữ liệu không hợp lệ")
    seen_ids = set()
    eligible = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Dòng calibration phải là dict")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if (not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
                or type(count) is not int or not 0 <= count <= 8
                or ("n" in row and (type(row["n"]) is not int or row["n"] != 8))):
            raise ValueError("Dòng calibration không hợp lệ")
        if task_id in seen_ids:
            raise ValueError("ID calibration bị lặp")
        seen_ids.add(task_id)
        if lo <= count <= hi:
            eligible.append((family, count, task_id))
    eligible.sort(key=lambda item: (abs(item[1] - 4), item[2]))
    if len(eligible) < n:
        raise ValueError("Không đủ ID đủ điều kiện")
    if not per_family:
        return [item[2] for item in eligible[:n]]
    buckets = {}
    for family, count, task_id in eligible:
        buckets.setdefault(family, []).append(task_id)
    result = []
    cursors = {family: 0 for family in buckets}
    while len(result) < n:
        added = False
        for family in sorted(buckets):
            cursor = cursors[family]
            if cursor < len(buckets[family]):
                result.append(buckets[family][cursor])
                cursors[family] += 1
                added = True
                if len(result) == n:
                    break
        if not added:
            raise ValueError("Không đủ ID trong các họ")
    return result


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    rates = {}
    for row in passrates if isinstance(passrates, list) else ():
        if not isinstance(row, dict):
            raise ValueError("Dòng calibration phải là dict")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if (not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
                or type(count) is not int or not 0 <= count <= 8
                or ("n" in row and (type(row["n"]) is not int or row["n"] != 8))):
            raise ValueError("Dòng calibration không hợp lệ")
        if task_id in rates:
            raise ValueError("ID calibration bị lặp")
        rates[task_id] = count
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    if any(not isinstance(task_id, str) or not task_id for task_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("ID trong ids rỗng hoặc bị lặp")
    if any(task_id not in rates for task_id in ids):
        raise ValueError("ID được yêu cầu không có calibration")
    if not ids:
        # Still validate G for an empty request.
        zero_std_prob(0.0, G)
        return 0.0
    return sum(zero_std_prob(rates[task_id] / 8, G) for task_id in ids) / len(ids)
