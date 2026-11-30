"""美国集运海运特惠分单求解器。执行 python 集运优化.py --help 查看用法。"""

import argparse
import csv
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


# 重量用克，运费用分，以整数处理公斤进位、用券门槛和分币边界。
SMALL_ACTUAL = 21500
MAX_GRAMS = 65000
MAX_ITEMS = 50
BIG_FEE = 12000
# 若围长上限为 G，则 V <= G³/108 立方厘米，每 6 立方厘米折合 1 克。
SMALL_VOLUME = 265**3 // (108 * 6)
MAX_VOLUME = 327**3 // (108 * 6)
EXAMPLES = Path(__file__).resolve().parent / "示例"


def number(raw):
    try:
        value = Decimal(str(raw))
    except InvalidOperation as exc:
        raise ValueError(f"无法识别数字「{raw}」") from exc
    if not value.is_finite() or value < 0:
        raise ValueError(f"需要非负有限数，收到「{raw}」")
    return value


def units(raw, scale):
    value = number(raw) * scale
    if value != value.to_integral_value():
        raise ValueError(f"数值「{raw}」超过允许精度（最小单位为 {Decimal(1) / scale}）")
    return int(value)


def yes(raw):
    if raw not in ("是", "否"):
        raise ValueError(f"应填写「是」或「否」，收到「{raw}」")
    return raw == "是"


def stamp(raw, end=False):
    try:
        value = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"日期或时间格式错误「{raw}」") from exc
    if value.tzinfo is not None:
        raise ValueError("日期请使用与 App 券面一致的本地时间，不带时区")
    return datetime.combine(value.date(), time.max) if end and len(raw) == 10 else value


def read_rows(path, required, parse):
    result = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not required <= set(header):
            raise ValueError(f"{path} 表头重复或缺少字段 {sorted(required - set(header))}")
        for row in reader:
            try:
                if None in row:
                    raise ValueError("列数过多，含英文逗号的字段需用双引号包裹")
                row = {key: (val or "").strip() for key, val in row.items()}
                if any(row.values()):
                    result.append(parse(row, len(result)))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path} 第 {reader.line_num} 行，{exc}") from exc
    return result


@dataclass(frozen=True)
class Item:
    key: str
    name: str
    actual: int
    volume: int
    large: bool
    missing_volume: bool
    batch: str


def read_items(path):
    def parse(row, index):
        name, actual = row["商品名"], units(row["实重kg"], 1000)
        key = row.get("编号") or str(index + 1)
        if not name or not 0 < actual <= MAX_GRAMS or "|" in key:
            raise ValueError("商品名须有内容，实重须在 (0, 65] kg，编号不能含 |")
        sides = [row.get(k) for k in ("长cm", "宽cm", "高cm")]
        volumes = []
        large = False
        if any(sides):
            if not all(sides):
                raise ValueError("使用尺寸时请同时填写长、宽、高")
            length, width, height = sorted(map(number, sides), reverse=True)
            girth = length + 2 * (width + height)
            if height <= 0 or length > 240 or girth > 327:
                raise ValueError(f"{name} 的入库尺寸为零或超出海运承运上限")
            large = length > 120 or width > 75 or girth > 265
            volumes.append(int(length * width * height / 6))
        if row.get("体积cm3"):
            cm3 = number(row["体积cm3"])
            if cm3 <= 0:
                raise ValueError("已填写的体积须大于零")
            volumes.append(int(cm3 / 6))
        if row.get("体积重kg"):
            volumes.append(units(row["体积重kg"], 1000))
        if len(set(volumes)) > 1:
            raise ValueError("尺寸、体积或体积重折算到克后有冲突")
        vol = volumes[0] if volumes else 0
        if vol > MAX_VOLUME:
            raise ValueError(f"{name} 的体积超过围长 327 cm 所允许的最大外箱体积")
        return Item(key, name, actual, vol, large, not volumes, row.get("批次", ""))

    items = read_rows(path, {"商品名", "实重kg"}, parse)
    if not items or len({i.key for i in items}) != len(items):
        raise ValueError("商品清单须非空，编号须唯一（同名商品可以使用不同编号）")
    if len({i.batch for i in items}) != 1:
        raise ValueError("一次计算的商品请使用同一批次，或统一留空")
    return items


@dataclass(frozen=True)
class Coupon:
    name: str
    kind: str
    percent: int
    amount: int
    threshold: int
    cap: int | None
    stack: bool
    stock: int
    start: datetime | None
    end: datetime | None


def read_coupons(path, when):
    def parse(row, _):
        name, kind = row["券名"], row["类型"]
        if not name or kind not in ("折扣", "满减", "免首重"):
            raise ValueError("请填写券名，类型可选 折扣、满减、免首重")
        percent = units(row.get("减免百分比") or 0, 100)
        amount = units(row.get("面额元") or 0, 100)
        if percent > 10000 or (kind == "折扣" and not percent) or (kind == "满减" and not amount):
            raise ValueError("折扣券须填写 (0,100] 的减免百分比，满减券须填写正面额")
        start = stamp(row["生效时间"]) if row.get("生效时间") else None
        end = stamp(row["截止时间"], end=True) if row.get("截止时间") else None
        if start and end and start > end:
            raise ValueError("生效时间晚于截止时间")
        return Coupon(name, kind, percent, amount, units(row.get("门槛元") or 0, 100),
                      units(row["封顶元"], 100) if row.get("封顶元") else None,
                      yes(row["可叠渠道价"]), units(row.get("张数") or 1, 1), start, end)

    all_coupons = read_rows(path, {"券名", "类型", "可叠渠道价"}, parse)
    if len(set(c.name for c in all_coupons)) != len(all_coupons):
        raise ValueError("券名须唯一，相同券请用「张数」记录库存")
    return [c for c in all_coupons if c.stock and (not c.start or c.start <= when)
            and (not c.end or when <= c.end)]


@dataclass(frozen=True)
class Record:
    name: str
    ids: frozenset
    boxes: tuple
    channel: bool


def read_records(path, items):
    indices = {item.key: i for i, item in enumerate(items)}
    def parse(row, _):
        if row.get("批次") and row["批次"] != items[0].batch:
            raise ValueError("试算记录与商品批次不一致")
        keys = [k.strip() for k in row["商品编号"].split("|")]
        if len(set(keys)) != len(keys) or any(k not in indices for k in keys):
            raise ValueError("试算商品编号重复或不在本次清单中")
        ids = frozenset(indices[k] for k in keys)
        if row["状态"] == "排除预估":
            return Record(row["组合名"], ids, (), False)
        if row["状态"] != "已试算":
            raise ValueError("状态可填「已试算」或「排除预估」")
        grams = [units(x, 1000) for x in row["各箱计费重kg"].split("|")]
        fees = [units(x, 100) for x in row["各箱大件费元"].split("|")]
        if (len(grams) != len(fees) or len(grams) > len(ids)
                or any(not 0 < g <= MAX_GRAMS for g in grams)):
            raise ValueError("各箱的重量与费用须一一对应，每箱须在 (0, 65] kg")
        if len(ids) > MAX_ITEMS:
            raise ValueError("一次合单最多 50 个入库包裹")
        return Record(row["组合名"], ids, tuple(zip(grams, fees)), yes(row["可用渠道价"]))
    records = read_rows(path, {"组合名", "商品编号", "状态", "各箱计费重kg", "各箱大件费元", "可用渠道价"}, parse)
    if len({r.ids for r in records}) != len(records):
        raise ValueError("同一勾选组合有多条试算，请保留当前适用的一条")
    return records


def matching_record_file(items_path, batch):
    """自动沿用同目录、同一非空批次的分箱记录，避免把旧批次套用到新商品。"""
    path = items_path.with_name("合包试算.csv")
    if not batch or not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        batches = {(row.get("批次") or "").strip() for row in csv.DictReader(stream)
                   if (row.get("商品编号") or "").strip()}
    return path if batches == {batch} else None


@dataclass(frozen=True)
class Config:
    rate: int = 9000
    codes: int | None = None
    remote: int = 0


def quote(boxes, channel, coupon, cfg):
    """各出库箱独立进位并单列大件费。各箱合计后在一次结账上使用一张券。"""
    rate = cfg.rate if channel else 10000
    freight = fees = 0
    for grams, big_fee in boxes:
        kilos = (grams + 999) // 1000
        base = 100 * (23 * kilos + (65 if grams <= SMALL_ACTUAL else 0))
        freight += (base * rate + 5000) // 10000
        fees += big_fee + cfg.remote
    gross = freight + fees
    saved = 0
    if coupon is not None:
        if (channel and not coupon.stack) or gross < coupon.threshold:
            return None
        if coupon.kind == "折扣":
            saved = gross * coupon.percent // 10000
        elif coupon.kind == "满减":
            saved = coupon.amount
        else:
            if all(g > SMALL_ACTUAL for g, _ in boxes):
                return None
            saved = (8800 * rate + 5000) // 10000
        if coupon.cap is not None:
            saved = min(saved, coupon.cap)
    saved = min(saved, gross)
    return freight, fees, saved, gross - saved


@dataclass(frozen=True)
class Band:
    # 一个价档内的券前运费、大件费与门槛判断相同。实测订单直接保存各箱明细。
    low: int
    a_cap: int
    v_cap: int
    item_cap: int
    large: bool
    boxes: tuple
    record: Record | None = None


def build_bands(items, records):
    total_a, total_v = sum(i.actual for i in items), sum(i.volume for i in items)
    bands = []
    for kilo in range(1, 66):
        bottom, top = (kilo - 1) * 1000 + 1, min(kilo * 1000, max(total_a, total_v))
        if bottom > top:
            break
        intervals = [(bottom, top)]
        if bottom <= SMALL_ACTUAL < top:
            intervals = [(bottom, SMALL_ACTUAL), (SMALL_ACTUAL + 1, top)]
        for low, high in intervals:
            for large in (False, True):
                a_cap = min(high, total_a, MAX_GRAMS if large else SMALL_ACTUAL)
                v_cap = min(high, total_v, MAX_VOLUME if large else SMALL_VOLUME)
                eligible = [i for i in items if i.actual <= a_cap and i.volume <= v_cap and (large or not i.large)]
                if not eligible:
                    continue
                a_cap = min(a_cap, sum(sorted((i.actual for i in eligible), reverse=True)[:MAX_ITEMS]))
                v_cap = min(v_cap, sum(sorted((i.volume for i in eligible), reverse=True)[:MAX_ITEMS]))
                if max(a_cap, v_cap) < low:
                    continue
                if large and a_cap <= SMALL_ACTUAL and v_cap <= SMALL_VOLUME and not any(i.large for i in eligible):
                    continue
                bands.append(Band(low, a_cap, v_cap, min(MAX_ITEMS, len(eligible)),
                                  large, ((high, BIG_FEE if large else 0),)))
    for rec in records:
        if rec.boxes:
            a, v = sum(items[i].actual for i in rec.ids), sum(items[i].volume for i in rec.ids)
            bands.append(Band(max(a, v), a, v, len(rec.ids), False, rec.boxes, rec))
    return bands


@dataclass(frozen=True)
class Option:
    band: int
    coupon: int | None
    channel: bool
    cost: int


def build_options(bands, coupons, cfg):
    options = []
    for index, band in enumerate(bands):
        candidates = []
        for channel in (False, True):
            if channel and (cfg.codes == 0 or (band.record and not band.record.channel)):
                continue
            for c in [None, *range(len(coupons))]:
                bill = quote(band.boxes, channel, None if c is None else coupons[c], cfg)
                if bill is not None and (c is None or bill[2] > 0):
                    candidates.append(Option(index, c, channel, bill[-1]))
        # 在同一箱型内丢弃价格更高且占用相同或更多稀缺资源的选择。
        kept = []
        for opt in sorted(candidates, key=lambda o: (o.cost, o.coupon is not None, o.channel)):
            if any(q.cost <= opt.cost and (q.coupon is None or q.coupon == opt.coupon)
                   and (cfg.codes is None or q.channel <= opt.channel) for q in kept):
                continue
            kept.append(opt)
        options.extend(kept)
    return options


class IntegerModel:
    """给 HiGHS 建稀疏整数模型。所有目标和约束系数均来自整数克、分和件数。"""

    def __init__(self):
        self.cost = []
        self.upper = []
        self.rows, self.cols, self.data = [], [], []
        self.lower_rows, self.upper_rows = [], []

    def var(self, cost=0, upper=1):
        self.cost.append(cost)
        self.upper.append(upper)
        return len(self.cost) - 1

    def row(self, entries, low=-math.inf, high=math.inf):
        r = len(self.lower_rows)
        for col, value in entries:
            if value:
                self.rows.append(r)
                self.cols.append(col)
                self.data.append(value)
        self.lower_rows.append(low)
        self.upper_rows.append(high)

    def solve(self):
        if not self.cost:
            return [] if all(lo <= 0 <= hi for lo, hi in zip(self.lower_rows, self.upper_rows)) else None
        shape = (len(self.lower_rows), len(self.cost))
        matrix = coo_matrix((self.data, (self.rows, self.cols)), shape=shape, dtype=float).tocsc()
        result = milp(c=self.cost, integrality=np.ones(len(self.cost)),
                      bounds=Bounds(np.zeros(len(self.cost)), self.upper),
                      constraints=LinearConstraint(matrix, self.lower_rows, self.upper_rows),
                      options={"mip_rel_gap": 0.0})
        if result.status == 2:
            return None
        if not result.success:
            raise RuntimeError(f"整数求解器未证明最优或不可行，状态 {result.status}，{result.message}")
        values = np.rint(result.x).astype(np.int64)
        sums = matrix @ values
        if (np.any(sums < np.array(self.lower_rows) - 1e-6)
                or np.any(sums > np.array(self.upper_rows) + 1e-6)
                or np.any(values < 0) or np.any(values > self.upper)):
            raise RuntimeError("整数解复核失败")
        return values.tolist()


def fits(item, band):
    return item.actual <= band.a_cap and item.volume <= band.v_cap and (band.large or not item.large)


def choose_profile(items, bands, options, coupons, cfg, cuts, known_only=False):
    """先选择各价档的订单数量和用券。暂时按总容量覆盖货物，得到可证明的下界。"""
    n = len(items)
    model = IntegerModel()
    by_band = [[] for _ in bands]
    variables = []
    for opt in options:
        band = bands[opt.band]
        if known_only and band.record is None:
            continue
        var = model.var(opt.cost * (n + 1) + 1, 1 if band.record else n)
        variables.append((var, opt))
        by_band[opt.band].append(var)
    model.row(((j, 1) for j, _ in variables), 1, n)
    for c, coupon in enumerate(coupons):
        model.row(((j, 1) for j, opt in variables if opt.coupon == c), high=coupon.stock)
    if cfg.codes is not None:
        model.row(((j, 1) for j, opt in variables if opt.channel), high=cfg.codes)
    for i, item in enumerate(items):
        measured = [(j, 1) for j, o in variables if bands[o.band].record and i in bands[o.band].record.ids]
        if known_only:
            model.row(measured, 1, 1)
        else:
            model.row(measured, high=1)
            allowed = [(j, 1) for j, o in variables if not bands[o.band].record and fits(item, bands[o.band])]
            model.row(measured + allowed, low=1)
    if not known_only:
        model.row(((j, bands[o.band].a_cap) for j, o in variables), low=sum(x.actual for x in items))
        model.row(((j, bands[o.band].v_cap) for j, o in variables), low=sum(x.volume for x in items))
        model.row(((j, bands[o.band].item_cap) for j, o in variables), low=n)
        model.row(((j, bands[o.band].low) for j, o in variables), high=sum(max(x.actual, x.volume) for x in items))
    for profile in cuts:
        # 精确排除已经证实装不下的一组箱型数量。换券无法改变这组箱型的可装性。
        # 新解必须减少至少一种原有箱型，或者增加订单总数。
        flags = []
        for band, count in profile.items():
            flag = model.var()
            flags.append(flag)
            model.row([(j, 1) for j in by_band[band]] + [(flag, n - count + 1)], high=n)
        more = model.var()
        flags.append(more)
        model.row([(j, 1) for j, _ in variables] + [(more, -(sum(profile.values()) + 1))], low=0)
        model.row(((f, 1) for f in flags), low=1)
    solution = model.solve()
    if solution is None:
        return None
    return [opt for j, opt in variables for _ in range(solution[j])]


@dataclass(frozen=True)
class Order:
    ids: frozenset
    option: Option
    boxes: tuple
    source: str


def assign_items(items, bands, profile, records):
    """把不可拆分的商品逐件放入选定的价档，严格实现取大、进位和大件判断。"""
    placed = set()
    orders, pending = [], []
    for opt in profile:
        band = bands[opt.band]
        if band.record:
            rec = band.record
            if placed & rec.ids:
                return None
            placed.update(rec.ids)
            orders.append(Order(rec.ids, opt, rec.boxes, f"实测分箱 · {rec.name}"))
        else:
            pending.append(opt)
    remain = sorted(set(range(len(items))) - placed)
    if not pending:
        return None if remain else orders
    if not len(pending) <= len(remain) <= MAX_ITEMS * len(pending):
        return None
    pending.sort(key=lambda opt: max(bands[opt.band].a_cap, bands[opt.band].v_cap), reverse=True)
    model = IntegerModel()
    by_item = {i: [] for i in remain}
    by_order = []
    remaining_set = set(remain)
    for position, opt in enumerate(pending):
        band = bands[opt.band]
        # 在同价方案中优先使较小的一单少勾几件，便于在 App 中预览。
        x = {i: model.var(position) for i in remain if fits(items[i], band)}
        if not x:
            return None
        by_order.append(x)
        for i, var in x.items():
            by_item[i].append(var)
        model.row(((j, 1) for j in x.values()), 1, band.item_cap)
        actual = [(j, items[i].actual) for i, j in x.items()]
        volume = [(j, items[i].volume) for i, j in x.items()]
        model.row(actual, high=band.a_cap)
        model.row(volume, high=band.v_cap)
        # 至少有一个重量达到档位下限，防止人为提高公斤数去凑券的门槛。
        pick_volume = model.var()
        model.row(actual + [(pick_volume, band.low)], low=band.low)
        model.row(volume + [(pick_volume, -band.low)], low=0)
        if band.large:
            heavy, bulky = model.var(), model.var()
            model.row(actual + [(heavy, -(SMALL_ACTUAL + 1))], low=0)
            model.row(volume + [(bulky, -(SMALL_VOLUME + 1))], low=0)
            model.row([(heavy, 1), (bulky, 1)] + [(j, 1) for i, j in x.items() if items[i].large], low=1)
        for rec in records:
            if rec.ids <= remaining_set and rec.ids <= x.keys():
                # 同一组勾选采用实测记录，已知被拆分的组合也要从单箱预估中排除。
                model.row(((j, 1 if i in rec.ids else -1) for i, j in x.items()), high=len(rec.ids) - 1)
    for choices in by_item.values():
        model.row(((j, 1) for j in choices), 1, 1)
    solution = model.solve()
    if solution is None:
        return None
    for opt, x in zip(pending, by_order):
        ids = frozenset(i for i, j in x.items() if solution[j])
        actual, volume = sum(items[i].actual for i in ids), sum(items[i].volume for i in ids)
        large = actual > SMALL_ACTUAL or volume > SMALL_VOLUME or any(items[i].large for i in ids)
        band = bands[opt.band]
        if large != band.large or not band.low <= max(actual, volume) <= band.boxes[0][0]:
            raise RuntimeError("分配结果与收费档位不一致")
        orders.append(Order(ids, opt, ((max(actual, volume), BIG_FEE if large else 0),), "预估一箱 · 待 App 确认"))
    return orders


def total(plan):
    return sum(o.option.cost for o in plan)


def verify(plan, items, coupons, cfg):
    seen, stock = Counter(), Counter()
    codes = 0
    for order in plan:
        seen.update(order.ids)
        opt = order.option
        coupon = None if opt.coupon is None else coupons[opt.coupon]
        if coupon is not None:
            stock[opt.coupon] += 1
        codes += int(opt.channel)
        price = quote(order.boxes, opt.channel, coupon, cfg)
        if price is None or price[-1] != opt.cost:
            raise RuntimeError("订单用券或分币金额复核失败")
    if (seen != Counter(range(len(items))) or any(stock[c] > coupons[c].stock for c in stock)
            or (cfg.codes is not None and codes > cfg.codes)):
        raise RuntimeError("商品覆盖、券库存或渠道码使用次数复核失败")


def optimize(items, coupons, cfg, records):
    bands = build_bands(items, records)
    options = build_options(bands, coupons, cfg)
    known = None
    if any(r.boxes for r in records):
        fixed = choose_profile(items, bands, options, coupons, cfg, [], known_only=True)
        if fixed is not None:
            known = assign_items(items, bands, fixed, records)
            verify(known, items, coupons, cfg)
    cuts = []
    while True:
        profile = choose_profile(items, bands, options, coupons, cfg, cuts)
        if profile is None:
            raise ValueError("当前包裹上限、试算记录及输入下没有可行的完整方案")
        if known is not None and total(known) <= sum(opt.cost for opt in profile):
            return known, known
        plan = assign_items(items, bands, profile, records)
        if plan is not None:
            verify(plan, items, coupons, cfg)
            return plan, known
        cuts.append(Counter(o.band for o in profile))


def money(cents):
    return f"¥{cents // 100}.{cents % 100:02}"


def print_plan(title, plan, items, coupons, cfg):
    print(f"\n{title}　{money(total(plan))}，共 {len(plan)} 次结账")
    for idx, order in enumerate(sorted(plan, key=lambda o: (len(o.ids), min(o.ids))), 1):
        opt = order.option
        coupon = None if opt.coupon is None else coupons[opt.coupon]
        freight, fees, saved, net = quote(order.boxes, opt.channel, coupon, cfg)
        print(f"  第 {idx} 单　{money(net)}　{order.source}")
        print("    勾选　" + "、".join(f"[{items[i].key}] {items[i].name}" for i in sorted(order.ids)))
        print("    出库箱　" + " / ".join(f"{g / 1000:.3f} kg → {(g + 999) // 1000} kg"
                                      f"（大件费 {money(fee)}）" for g, fee in order.boxes))
        print(f"    {'渠道价' if opt.channel else '普通价'} {money(freight)}，附加费 {money(fees)}，"
              f"{coupon.name if coupon else '不用券'}减 {money(saved)}")


def main():
    cli = argparse.ArgumentParser(description="根据商品与优惠券 CSV 精确求解美国海运特惠分单模型。", add_help=False)
    inputs = cli.add_argument_group("输入文件")
    inputs.add_argument("items", metavar="商品CSV", type=Path, nargs="?", help="一行一个入库包裹")
    inputs.add_argument("coupons", metavar="优惠券CSV", type=Path, nargs="?", help="一行一种券，只有表头表示无券")
    flags = cli.add_argument_group("选项")
    flags.add_argument("-h", "--help", action="help", help="查看使用说明")
    evidence = flags.add_mutually_exclusive_group()
    evidence.add_argument("--试算", metavar="CSV", type=Path, help="可选，App 实际分箱或已排除的勾选组合")
    evidence.add_argument("--仅模型", action="store_true", help="只依赖商品和券，忽略同目录的批次试算")
    flags.add_argument("--时间", metavar="日期或时间", help="按券面时区判断有效期，可填 YYYY-MM-DDTHH:MM")
    flags.add_argument("--渠道次数", metavar="N", type=int, help="默认不限次数，0 表示关闭渠道价")
    flags.add_argument("--渠道费率", metavar="比例", default="0.90", help="渠道运费乘数，默认 0.90")
    flags.add_argument("--偏远费", metavar="元", choices=(0, 30, 40), default=0, type=int, help="每个出库箱的偏远附加费，默认 0")
    args = cli.parse_args()
    if (args.items is None) != (args.coupons is None):
        cli.error("请同时提供商品和优惠券两个 CSV，或无参数运行内置示例")
    demo = args.items is None
    try:
        when = stamp(args.时间) if args.时间 else (datetime(2026, 11, 29, 20) if demo else datetime.now())
        rate = units(args.渠道费率, 10000)
        if not 0 < rate <= 10000 or (args.渠道次数 is not None and args.渠道次数 < 0):
            raise ValueError("渠道费率须在 (0,1]，渠道次数须为非负整数")
        cfg = Config(rate, args.渠道次数, args.偏远费 * 100)
        items_path = args.items or EXAMPLES / "商品.csv"
        items = read_items(items_path)
        coupons = read_coupons(args.coupons or EXAMPLES / "优惠券.csv", when)
        path = None if args.仅模型 else (args.试算 or matching_record_file(items_path, items[0].batch))
        records = read_records(path, items) if path is not None else []
        print(f"核价时间 {when:%Y-%m-%d %H:%M:%S}，{len(items)} 个入库包裹，"
              f"实重 {sum(x.actual for x in items) / 1000:.3f} kg，已知体积重 {sum(x.volume for x in items) / 1000:.3f} kg")
        print(f"有效券 {sum(c.stock for c in coupons)} 张，渠道可用次数 "
              f"{'不限' if cfg.codes is None else cfg.codes}，已读入 {len(records)} 条试算"
              + (f"（{path}）" if path else ""))
        missing = [i.key for i in items if i.missing_volume]
        if missing:
            print("缺少体积的编号 " + "、".join(missing) + " 仅计入实重，预估运费可能偏低。")
        plan, known = optimize(items, coupons, cfg, records)
        print_plan("模型最优方案", plan, items, coupons, cfg)
        if known is None:
            print("\n尚无实测分箱覆盖全部商品，预估组合请在 App 确认。")
        elif all(o.source.startswith("实测") for o in plan):
            print("\n所有推荐订单已有实测分箱，按输入的有效优惠券重算的合计达到模型最优。")
        else:
            print_plan("仅使用实测分箱的最低方案", known, items, coupons, cfg)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        cli.exit(2, f"计算未完成。{exc}\n")


if __name__ == "__main__":
    main()
