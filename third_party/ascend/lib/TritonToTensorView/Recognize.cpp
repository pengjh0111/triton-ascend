// Recognize separable global-memory tiles before Triton pointer lowering.
#include "TritonToTensorView/Passes.h"
#include "bishengir/Dialect/TensorView/IR/TensorViewDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::triton;

namespace {
struct Axis {
  Value coordinate;
  Value origin;
  Value extraOrigin;
  SmallVector<Value, 2> advances;
  bool block = false;
  Value dynamicStride;
  Value gate;
  bool maskConsumed = false;
  Value limit;
  Value residualMask;
  int64_t step = 0;
  int64_t stride = 1;
  int64_t sparseExtent = 0;
  bool sparse = false;
  bool lowerBound = false;
};

static Value unsplat(Value v) {
  if (auto splat = v.getDefiningOp<SplatOp>())
    return splat.getSrc();
  return {};
}

static std::optional<int64_t> integer(Value v) {
  if (Value scalar = unsplat(v))
    v = scalar;
  APInt value;
  if (matchPattern(v, m_ConstantInt(&value)) && value.getBitWidth() <= 64)
    return value.getSExtValue();
  return std::nullopt;
}

// Only peel shape changes that identify a single logical axis.
static Value project(Value v, int &axis) {
  if (auto broadcast = v.getDefiningOp<BroadcastOp>())
    v = broadcast.getSrc();
  if (auto expand = v.getDefiningOp<ExpandDimsOp>()) {
    axis = 1 - expand.getAxis();
    v = expand.getSrc();
  }
  return v;
}

static bool multipleOf(Value v, int64_t width) {
  if (auto n = integer(v))
    return *n % width == 0;
  if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    auto factor = integer(mul.getRhs());
    return factor && *factor % width == 0;
  }
  return false;
}

// Match a conjunction by SSA identity. Look through AND only.
static bool requiresMask(Value mask, Value pred) {
  if (!mask || !pred)
    return false;
  if (mask == pred)
    return true;
  if (auto both = mask.getDefiningOp<arith::AndIOp>())
    return requiresMask(both.getLhs(), pred) ||
           requiresMask(both.getRhs(), pred);
  return false;
}

// Inclusive prefix sum of bits minus one is in [0, width) and strictly
// increasing on active lanes. Keep the original scan and the entire mask.
static bool matchCompaction(Value index, Value mask, Axis &axis,
                            int64_t width) {
  auto sub = index.getDefiningOp<arith::SubIOp>();
  if (!sub || integer(sub.getRhs()) != 1)
    return false;
  auto scan = sub.getLhs().getDefiningOp<ScanOp>();
  if (!scan || scan->getNumOperands() != 1 || scan.getAxis() != 0)
    return false;
  auto bits = scan->getOperand(0).getDefiningOp<arith::ExtUIOp>();
  if (!bits || !getElementTypeOrSelf(bits.getIn()).isInteger(1) ||
      !requiresMask(mask, bits.getIn()))
    return false;
  Block &body = scan->getRegion(0).front();
  if (body.getNumArguments() != 2 ||
      body.getTerminator()->getNumOperands() != 1)
    return false;
  auto sum = body.getTerminator()->getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!sum || sum.getLhs() != body.getArgument(0) ||
      sum.getRhs() != body.getArgument(1))
    return false;
  axis.sparseExtent = width;
  return true;
}

// Prove a binary-search midpoint stays in [0, initialHigh) when active.
// Both loop-carried bounds must be preserved or narrowed under low < high.
static bool matchMidpoint(Value index, Value mask, Axis &axis) {
  auto mid = index.getDefiningOp<arith::AddIOp>();
  if (!mid || !getElementTypeOrSelf(index).isInteger(32))
    return false;
  auto div = mid.getRhs().getDefiningOp<arith::DivSIOp>();
  if (!div || integer(div.getRhs()) != 2)
    return false;
  auto diff = div.getLhs().getDefiningOp<arith::SubIOp>();
  if (!diff || diff.getRhs() != mid.getLhs())
    return false;
  auto low = dyn_cast<BlockArgument>(mid.getLhs());
  auto high = dyn_cast<BlockArgument>(diff.getLhs());
  if (!low || !high || low.getOwner() != high.getOwner() ||
      !low.getArgNumber() || !high.getArgNumber() || low == high)
    return false;
  auto loop = dyn_cast<scf::ForOp>(low.getOwner()->getParentOp());
  if (!loop || integer(loop.getInitArgs()[low.getArgNumber() - 1]) != 0)
    return false;
  Value limit = unsplat(loop.getInitArgs()[high.getArgNumber() - 1]);
  if (!limit)
    return false;
  auto update = [&](BlockArgument arg) {
    return low.getOwner()
        ->getTerminator()
        ->getOperand(arg.getArgNumber() - 1)
        .getDefiningOp<arith::SelectOp>();
  };
  auto lo = update(low), hi = update(high);
  if (!lo || !hi || lo.getFalseValue() != low || hi.getFalseValue() != high ||
      hi.getTrueValue() != index)
    return false;
  auto next = lo.getTrueValue().getDefiningOp<arith::AddIOp>();
  if (!next || next.getLhs() != index || integer(next.getRhs()) != 1)
    return false;
  for (auto cmp : low.getUsers()) {
    auto active = dyn_cast<arith::CmpIOp>(cmp);
    if (active && active.getPredicate() == arith::CmpIPredicate::slt &&
        active.getLhs() == low && active.getRhs() == high &&
        requiresMask(mask, active) && requiresMask(lo.getCondition(), active) &&
        requiresMask(hi.getCondition(), active)) {
      axis.limit = limit;
      return true;
    }
  }
  return false;
}

// (x / d) * d + x % d is exactly x for defined signed division.
// Never simplify a reshape using a different physical pitch.
static Value recoverLinear(Value v) {
  auto add = v.getDefiningOp<arith::AddIOp>();
  if (!add)
    return v;
  for (unsigned i : {0u, 1u}) {
    auto mul = add->getOperand(i).getDefiningOp<arith::MulIOp>();
    auto rem = add->getOperand(1 - i).getDefiningOp<arith::RemSIOp>();
    if (!mul || !rem)
      continue;
    for (unsigned j : {0u, 1u}) {
      auto div = mul->getOperand(j).getDefiningOp<arith::DivSIOp>();
      if (div && div.getLhs() == rem.getLhs() && div.getRhs() == rem.getRhs() &&
          mul->getOperand(1 - j) == rem.getRhs())
        return rem.getLhs();
    }
  }
  return v;
}

static bool matchAxis(Value term, ArrayRef<int64_t> tile,
                      MutableArrayRef<Axis> axes, bool store, Value mask) {
  int dim = tile.size() == 1 ? 0 : -1;
  term = project(term, dim);
  Value dynamicStride;
  int64_t stride = 1;
  bool noWrap = false;
  if (auto mul = term.getDefiningOp<arith::MulIOp>()) {
    noWrap = mul.hasNoSignedWrap();
    Value pitch = mul.getRhs(), coord = mul.getLhs();
    if (!integer(pitch) && !unsplat(pitch))
      std::swap(pitch, coord);
    if (auto factor = integer(pitch)) {
      if (*factor <= 0 || *factor > INT32_MAX)
        return false;
      stride = *factor;
    } else {
      dynamicStride = unsplat(pitch);
      if (!dynamicStride || (!dynamicStride.getType().isInteger(64) && !noWrap))
        return false;
      stride = ShapedType::kDynamic;
    }
    term = project(coord, dim);
  }
  bool widened = false;
  if (auto ext = term.getDefiningOp<arith::ExtSIOp>()) {
    widened = getElementTypeOrSelf(term).isInteger(64);
    term = project(ext.getIn(), dim);
  }
  auto type = dyn_cast<RankedTensorType>(term.getType());
  if (dim < 0 || unsigned(dim) >= axes.size() || !type || type.getRank() != 1 ||
      (!type.getElementType().isInteger(32) &&
       !type.getElementType().isInteger(64)) ||
      type.getDimSize(0) != tile[dim] || axes[dim].coordinate)
    return false;
  Axis &axis = axes[dim];
  axis.coordinate = term;
  axis.stride = stride;
  axis.dynamicStride = dynamicStride;
  axis.step = tile[dim];
  if (axes.size() == 1 && stride == 1 && mask &&
      (matchCompaction(term, mask, axis, tile[dim]) ||
       (!store && matchMidpoint(term, mask, axis)))) {
    axis.sparse = axis.lowerBound = axis.maskConsumed = true;
    axis.residualMask = mask;
    return true;
  }
  // An existing unsigned remainder or bit mask proves an upper
  // bound without reducing the vector or inspecting the data at runtime.
  if (axes.size() == 1 && stride == 1 && type.getElementType().isInteger(32)) {
    int64_t extent = 0;
    Value input;
    if (auto rem = term.getDefiningOp<arith::RemUIOp>()) {
      extent = integer(rem.getRhs()).value_or(0);
      input = rem.getLhs();
    } else if (auto bits = term.getDefiningOp<arith::AndIOp>()) {
      extent = integer(bits.getRhs()).value_or(-1) + 1;
      input = bits.getLhs();
    }
    if (extent > 0) {
      // Rotating the lanes modulo a power-of-two width remains a
      // permutation even when the uniform i32 shift wraps.
      if (store) {
        auto rotation = input.getDefiningOp<arith::AddIOp>();
        if (!rotation || extent != tile[dim] || !llvm::isPowerOf2_64(extent))
          return false;
        Value lanes = rotation.getLhs(), shift = rotation.getRhs();
        if (!unsplat(shift) && !integer(shift))
          std::swap(lanes, shift);
        if (!lanes.getDefiningOp<MakeRangeOp>() ||
            (!unsplat(shift) && !integer(shift)))
          return false;
      }
      axis.sparse = axis.lowerBound = axis.maskConsumed = true;
      axis.sparseExtent = extent;
      axis.residualMask = mask;
      return true;
    }
  }
  // XOR with a uniform value is bijective. With a width-limited key
  // it also permutes the tile without needing runtime uniqueness checks.
  if (auto perm = term.getDefiningOp<arith::XOrIOp>();
      perm && stride == 1 && type.getElementType().isInteger(32) &&
      llvm::isPowerOf2_64(tile[dim])) {
    auto r = perm.getLhs().getDefiningOp<MakeRangeOp>();
    auto key = integer(perm.getRhs());
    auto bounded = perm.getRhs().getDefiningOp<arith::AndIOp>();
    bool inTile = key && *key >= 0 && *key < tile[dim];
    if (bounded && integer(bounded.getRhs()) == tile[dim] - 1 &&
        unsplat(bounded.getLhs()))
      inTile = true;
    if (r && r.getStart() == 0 && inTile) {
      axis.sparse = axis.lowerBound = true;
      axis.sparseExtent = tile[dim];
      return true;
    }
  }
  Value lanes = term;
  if (auto add = term.getDefiningOp<arith::AddIOp>()) {
    axis.origin = unsplat(add.getLhs());
    lanes = add.getRhs();
    if (!axis.origin) {
      axis.origin = unsplat(add.getRhs());
      lanes = add.getLhs();
    }
    if (!axis.origin) {
      axis.sparse = true;
      return !store && (stride == 1 || widened);
    }
    // Some frontends extend each operand before adding. Retain the
    // original i32 block product, but compare against the full i64 limit.
    if (type.getElementType().isInteger(64)) {
      auto start = axis.origin.getDefiningOp<arith::ExtSIOp>();
      auto lane = lanes.getDefiningOp<arith::ExtSIOp>();
      if (!start || !lane || !start.getIn().getType().isInteger(32))
        return false;
      axis.origin = start.getIn();
      lanes = lane.getIn();
      widened = true;
    }
    auto mul = axis.origin.getDefiningOp<arith::MulIOp>();
    if (auto inner = lanes.getDefiningOp<arith::AddIOp>();
        inner && type.getElementType().isInteger(32) &&
        multipleOf(axis.origin, tile[dim])) {
      auto start = unsplat(inner.getLhs());
      if (!start || !multipleOf(start, tile[dim]))
        return false;
      axis.extraOrigin = axis.origin;
      axis.origin = start;
      lanes = inner.getRhs();
    } else if (auto sum = axis.origin.getDefiningOp<arith::AddIOp>();
               sum && multipleOf(sum.getLhs(), tile[dim]) &&
               multipleOf(sum.getRhs(), tile[dim])) {
      // Nested tile loops can use several aligned scalar offsets.
    } else if (mul) {
      axis.step = integer(mul.getRhs()).value_or(0);
    } else {
      auto arg = dyn_cast<BlockArgument>(axis.origin);
      auto loop = arg ? dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp())
                      : scf::ForOp();
      if (!loop || loop.getInductionVar() != arg)
        return false;
      // Grid-stride loops use pid * B and num_programs * B. The IV
      // still names a block in the original B-wide partition.
      if (integer(loop.getLowerBound()) == 0 && integer(loop.getStep())) {
        axis.step = *integer(loop.getStep());
        axis.lowerBound = true;
      } else if (!multipleOf(loop.getLowerBound(), tile[dim]) ||
                 !multipleOf(loop.getStep(), tile[dim])) {
        return false;
      }
    }
    // An aligned, possibly wrapped i32 origin cannot wrap again within
    // this tile. Keep the original product rather than widening it.
    // Overlapping windows additionally need an explicit no-wrap proof.
    if (axis.step <= 0 || !llvm::isPowerOf2_64(axis.step) ||
        (axis.step < tile[dim] && !type.getElementType().isInteger(64) &&
         !add.hasNoSignedWrap()))
      return false;
  }
  if (auto range = lanes.getDefiningOp<MakeRangeOp>()) {
    if (range.getStart() != 0 || range.getEnd() != tile[dim])
      return false;
    return widened || noWrap || stride == 1 ||
           (!dynamicStride && !axis.origin &&
            (tile[dim] - 1) * stride <= INT32_MAX);
  }
  if (axis.origin || (!widened && !noWrap && stride != 1))
    return false;
  axis.sparse = true;
  // All other scatters require an injective constant vector.
  DenseIntElementsAttr indices;
  if (type.getElementType().isInteger(32) &&
      matchPattern(term, m_Constant(&indices))) {
    llvm::SmallSet<int64_t, 16> seen;
    for (auto index : indices.getValues<int32_t>()) {
      if (index < 0 || (store && !seen.insert(index).second))
        return false;
      axis.sparseExtent = std::max(axis.sparseExtent, int64_t(index) + 1);
    }
    axis.lowerBound = true;
    return true;
  }
  // Any already computed SSA index vector is usable when its own
  // lower and upper comparisons are present. Never synthesize bounds.
  return !store;
}

static bool matchMask(Value mask, MutableArrayRef<Axis> axes, int dim = -1) {
  if (!mask || (axes.size() == 1 && axes.front().maskConsumed))
    return true;
  // A uniform guard selects an empty window, not a vector of indices.
  if (axes.size() == 1 && !axes.front().gate) {
    if (Value gate = unsplat(mask)) {
      axes.front().gate = gate;
      return true;
    }
  }
  if (axes.size() == 1)
    dim = 0;
  mask = project(mask, dim);
  if (auto both = mask.getDefiningOp<arith::AndIOp>())
    return matchMask(both.getLhs(), axes, dim) &&
           matchMask(both.getRhs(), axes, dim);
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return false;
  Value lhs = project(cmp.getLhs(), dim);
  if (auto wide = lhs.getDefiningOp<arith::ExtSIOp>();
      wide && dim >= 0 && unsigned(dim) < axes.size() &&
      wide.getIn() == axes[dim].coordinate)
    lhs = wide.getIn();
  if (dim < 0 || unsigned(dim) >= axes.size() || axes[dim].coordinate != lhs) {
    // A separate tail predicate on the index stream can be encoded by
    // selecting an out-of-bounds coordinate for those lanes only.
    if (dim < 0 || unsigned(dim) >= axes.size() || !axes[dim].sparse ||
        axes[dim].residualMask ||
        cast<RankedTensorType>(mask.getType()).getRank() != 1)
      return false;
    axes[dim].residualMask = mask;
    return true;
  }
  Axis &axis = axes[dim];
  if (cmp.getPredicate() == arith::CmpIPredicate::sge &&
      integer(cmp.getRhs()) == 0) {
    axis.lowerBound = true;
    return true;
  }
  if (cmp.getPredicate() != arith::CmpIPredicate::slt || axis.limit)
    return false;
  axis.limit = unsplat(cmp.getRhs());
  if (!axis.limit && integer(cmp.getRhs()))
    axis.limit = cmp.getRhs();
  return bool(axis.limit);
}

static bool matchPadding(Value other, tv::PaddingValue &padding) {
  if (!other)
    return true; // Triton leaves masked lanes unspecified.
  if (Value scalar = unsplat(other))
    other = scalar;
  if (integer(other) == 0)
    return true;
  APFloat value(0.0);
  if (!matchPattern(other, m_ConstantFloat(&value)))
    return false;
  if (value.isInfinity()) {
    padding = value.isNegative() ? tv::PaddingValue::NEG_INF
                                 : tv::PaddingValue::POS_INF;
    return true;
  }
  return value.isZero() && !value.isNegative();
}

struct Tile {
  Value base;
  Value baseOffset;
  SmallVector<Axis, 2> axes;
  tv::PaddingValue padding = tv::PaddingValue::ZERO;

  // Block pointers already carry logical metadata. Order describes layout
  // preference, not an axis permutation. Preserve shape/stride order.
  template <typename Op> bool matchBlock(Op op, RankedTensorType data) {
    if (op.getMask())
      return false;
    if constexpr (std::is_same_v<Op, LoadOp>) {
      if (op.getOther())
        return false;
      if (op.getPadding() == PaddingOption::PAD_NAN) {
        if (!isa<FloatType>(data.getElementType()))
          return false;
        padding = tv::PaddingValue::NAN_VALUE;
      }
    }
    Value ptr = op.getPtr();
    while (auto advance = ptr.template getDefiningOp<AdvanceOp>()) {
      if (advance.getOffsets().size() != axes.size())
        return false;
      for (auto [i, delta] : llvm::enumerate(advance.getOffsets()))
        if (integer(delta) != 0)
          axes[i].advances.push_back(delta);
      ptr = advance.getPtr();
    }
    auto make = ptr.template getDefiningOp<MakeTensorPtrOp>();
    if (!make || make.getOffsets().size() != axes.size())
      return false;
    base = make.getBase();
    if (cast<PointerType>(base.getType()).getAddressSpace() != 1)
      return false;
    for (auto [i, axis] : llvm::enumerate(axes)) {
      axis.origin = make.getOffsets()[i];
      axis.lowerBound = llvm::is_contained(op.getBoundaryCheck(), int32_t(i));
      if (axis.lowerBound)
        axis.limit = make.getShape()[i];
      Value stride = make.getStrides()[i];
      if (auto pitch = integer(stride)) {
        if (*pitch <= 0 || *pitch > INT32_MAX)
          return false;
        axis.stride = *pitch;
      } else {
        axis.dynamicStride = stride;
        axis.stride = ShapedType::kDynamic;
      }
      const int64_t width = data.getDimSize(i);
      axis.step = width;
      // A dynamic i32 product may wrap before it is sign extended.
      auto aligned = [&](Value v) {
        return (llvm::isPowerOf2_64(width) || integer(v).has_value()) &&
               multipleOf(v, width);
      };
      if (axis.lowerBound &&
          (!aligned(axis.origin) || !llvm::all_of(axis.advances, aligned)))
        axis.step = 1;
      axis.block = true;
    }
    if constexpr (std::is_same_v<Op, StoreOp>) {
      if (axes.size() != 2) {
        // Sort physical axes solely for proving disjoint destination
        // addresses. The emitted view retains the original logical order.
        SmallVector<std::pair<int64_t, int64_t>> layout;
        for (auto [dim, axis] : llvm::enumerate(axes)) {
          if (data.getDimSize(dim) == 1)
            continue;
          if (axis.dynamicStride)
            return false;
          layout.emplace_back(axis.stride, data.getDimSize(dim));
        }
        llvm::sort(layout);
        int64_t span = 1;
        for (auto [pitch, width] : layout) {
          if (pitch < span || (width - 1) > (INT64_MAX - span) / pitch)
            return false;
          span += (width - 1) * pitch;
        }
        return true;
      }
      for (unsigned inner : {0u, 1u}) {
        auto &a = axes[inner], &b = axes[1 - inner];
        if (a.dynamicStride)
          continue;
        if (!b.dynamicStride && b.stride >= data.getDimSize(inner) * a.stride)
          return true;
        if (a.stride == 1 && a.limit && b.dynamicStride == a.limit)
          return true;
      }
      return false;
    }
    return true;
  }

  template <typename Op> bool match(Op op, RankedTensorType data) {
    constexpr bool store = std::is_same_v<Op, StoreOp>;
    if (!data || data.getEncoding() || !data.hasStaticShape() ||
        data.getRank() < 1 || op.getCache() != CacheModifier::NONE ||
        op.getEvict() != EvictionPolicy::NORMAL ||
        !op->getDiscardableAttrDictionary().empty())
      return false;
    if constexpr (!store)
      if (op.getIsVolatile() || !matchPadding(op.getOther(), padding))
        return false;
    Type element = data.getElementType();
    if (!element.isF16() && !element.isBF16() && !element.isF32() &&
        !element.isInteger(8) && !element.isInteger(16) &&
        !element.isInteger(32) && !element.isInteger(64))
      return false;
    if (llvm::any_of(data.getShape(),
                     [](int64_t n) { return n <= 0 || n > INT32_MAX; }))
      return false;
    axes.resize(data.getRank());
    auto tile = data.getShape();
    Value ptr = op.getPtr();
    if (isa<PointerType>(ptr.getType()))
      return matchBlock(op, data);
    if (axes.size() > 2 || !op.getBoundaryCheck().empty())
      return false;
    if constexpr (!store)
      if (op.getPadding())
        return false;
    while (auto add = ptr.template getDefiningOp<AddPtrOp>()) {
      Value offset = recoverLinear(add.getOffset());
      // Factor a uniform i64 offset out of an existing vector add. This
      // preserves modulo-64 address arithmetic and avoids rebuilding a
      // vector of global indices for each block of a compaction scan.
      if (auto plus = offset.getDefiningOp<arith::AddIOp>();
          axes.size() == 1 && plus &&
          getElementTypeOrSelf(offset).isInteger(64)) {
        for (unsigned i : {0u, 1u}) {
          Value shift = unsplat(plus->getOperand(i));
          auto wide = plus->getOperand(1 - i).getDefiningOp<arith::ExtSIOp>();
          if (shift && wide && wide.getIn().getDefiningOp<arith::SubIOp>()) {
            baseOffset = shift;
            offset = wide.getIn();
            break;
          }
        }
      }
      if (auto sum = offset.getDefiningOp<arith::AddIOp>();
          axes.size() == 2 && sum) {
        if (!matchAxis(sum.getLhs(), tile, axes, store, op.getMask()) ||
            !matchAxis(sum.getRhs(), tile, axes, store, op.getMask()))
          return false;
        // Widening an i32 row + column sum must not undo wrapping.
        if (!getElementTypeOrSelf(offset).isInteger(64)) {
          if (!sum.hasNoSignedWrap() &&
              (axes[0].dynamicStride || axes[1].dynamicStride ||
               axes[0].origin || axes[1].origin || axes[0].sparse ||
               axes[1].sparse ||
               (tile[0] - 1) * axes[0].stride + (tile[1] - 1) * axes[1].stride >
                   INT32_MAX))
            return false;
        }
      } else if (!matchAxis(offset, tile, axes, store, op.getMask()))
        return false;
      ptr = add.getPtr();
      if (auto broadcast = ptr.template getDefiningOp<BroadcastOp>())
        ptr = broadcast.getSrc();
    }
    base = unsplat(ptr);
    if (!base || cast<PointerType>(base.getType()).getAddressSpace() != 1 ||
        !matchMask(op.getMask(), axes))
      return false;
    bool sparse = false;
    bool strided = false;
    for (auto [axis, width] : llvm::zip(axes, tile)) {
      if (!axis.coordinate)
        return false;
      if (axis.sparse &&
          (!axis.lowerBound || (!axis.limit && !axis.sparseExtent)))
        return false;
      sparse |= axis.sparse;
      strided |= axis.step != width;
    }
    if (axes.size() == 2 && llvm::any_of(axes, [](const Axis &axis) {
          return getElementTypeOrSelf(axis.coordinate).isInteger(64);
        }))
      return false;
    // Sparse lowering computes end = index + 1. Filter invalid i64
    // coordinates before that addition, including INT64_MAX.
    if (sparse && axes.size() == 1 &&
        getElementTypeOrSelf(axes.front().coordinate).isInteger(64))
      axes.front().residualMask = op.getMask();
    if (sparse && strided)
      return false;
    // Independent sparse axes form a Cartesian product. A scatter also
    // needs non-overlapping rows, even for distinct row coordinates.
    if (store && axes.size() == 2 &&
        (axes[0].dynamicStride || axes[1].dynamicStride ||
         ((axes[1].sparse || axes[0].stride < tile[1] * axes[1].stride) &&
          (axes[0].sparse || axes[1].stride < tile[0] * axes[0].stride))))
      return false;
    return true;
  }

  Value build(OpBuilder &b, Location loc, RankedTensorType type,
              SmallVectorImpl<Value> &indices) {
    auto constant = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIndexOp>(loc, n);
    };
    auto index = [&](Value v) -> Value {
      if (auto n = integer(v))
        return constant(*n);
      return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
    };
    auto tile = type.getShape();
    SmallVector<int64_t> shape, strides, steps, sparse;
    SmallVector<Value> sizes, pitches;
    Value zero = constant(0);
    Value pointer = base;
    if (baseOffset)
      pointer = b.create<AddPtrOp>(loc, base.getType(), base, baseOffset);
    for (auto [dim, axis] : llvm::enumerate(axes)) {
      strides.push_back(axis.stride);
      pitches.push_back(axis.dynamicStride ? index(axis.dynamicStride)
                                           : constant(axis.stride));
      steps.push_back(axis.step);
      Value size;
      if (axis.sparse) {
        sparse.push_back(dim);
        Value coordinates = axis.coordinate;
        if (axis.residualMask) {
          auto coordinateType = cast<RankedTensorType>(coordinates.getType());
          auto invalid = DenseElementsAttr::get(
              coordinateType,
              b.getIntegerAttr(coordinateType.getElementType(), -1));
          Value sentinel = b.create<arith::ConstantOp>(loc, invalid);
          coordinates = b.create<arith::SelectOp>(loc, axis.residualMask,
                                                  coordinates, sentinel);
        }
        indices.push_back(coordinates);
        size = axis.limit ? index(axis.limit) : constant(axis.sparseExtent);
      } else {
        Value origin = axis.origin;
        if (axis.extraOrigin)
          origin = b.create<arith::AddIOp>(loc, origin, axis.extraOrigin);
        Value start = origin ? index(origin) : zero;
        for (Value delta : axis.advances)
          start = b.create<arith::AddIOp>(loc, start, index(delta));
        // Unchecked block dimensions move the base directly. A negative
        // offset on such an axis is a valid relative address, not padding.
        if (axis.block && !axis.lowerBound) {
          Value shift = b.create<arith::MulIOp>(loc, start, pitches.back());
          Value offset =
              b.create<arith::IndexCastOp>(loc, b.getI64Type(), shift);
          pointer = b.create<AddPtrOp>(loc, base.getType(), pointer, offset);
          indices.push_back(zero);
          sizes.push_back(constant(tile[dim]));
          shape.push_back(tile[dim]);
          continue;
        }
        Value end = axis.limit ? index(axis.limit)
                               : b.create<arith::AddIOp>(loc, start,
                                                         constant(tile[dim]))
                                     .getResult();
        // A signed upper-only mask admits negative coordinates. Move
        // the descriptor base back, preserving the original lane addresses.
        if (axis.origin && !axis.lowerBound) {
          // Bound the i64 extent before subtracting a negative bias.
          if (axis.limit && getElementTypeOrSelf(axis.limit).isInteger(64))
            end =
                b.create<arith::MinSIOp>(loc, end, constant(int64_t(1) << 32));
          Value bias = b.create<arith::MinSIOp>(loc, start, zero);
          Value shift = b.create<arith::MulIOp>(loc, bias, pitches.back());
          Value offset =
              b.create<arith::IndexCastOp>(loc, b.getI64Type(), shift);
          pointer = b.create<AddPtrOp>(loc, base.getType(), pointer, offset);
          start = b.create<arith::SubIOp>(loc, start, bias);
          end = b.create<arith::SubIOp>(loc, end, bias);
        }
        indices.push_back(
            b.create<arith::DivSIOp>(loc, start, constant(axis.step)));
        size = end;
      }
      if (axis.gate)
        size = b.create<arith::SelectOp>(loc, axis.gate, size, zero);
      if (!axis.limit && !axis.origin && !axis.gate) {
        int64_t extent = axis.sparse ? axis.sparseExtent : tile[dim];
        sizes.push_back(constant(extent));
        shape.push_back(extent);
      } else {
        sizes.push_back(b.create<arith::MaxSIOp>(loc, size, zero));
        shape.push_back(ShapedType::kDynamic);
      }
    }
    auto *ctx = b.getContext();
    auto viewType = [&](Attribute encoding) {
      return tv::TensorViewType::get(ctx, shape, type.getElementType(), strides,
                                     encoding);
    };
    Value address = b.create<PtrToIntOp>(loc, b.getI64Type(), pointer);
    Value root = b.create<tv::MakeTensorViewOp>(loc, viewType({}), address,
                                                sizes, pitches);
    if (!sparse.empty()) {
      auto attr = tv::GatherScatterViewAttr::get(ctx, tile, sparse, padding);
      return b.create<tv::MakeGatherScatterViewOp>(loc, viewType(attr), root);
    }
    if (tile != ArrayRef<int64_t>(steps)) {
      auto attr = tv::StridedViewAttr::get(ctx, tile, steps, padding);
      return b.create<tv::MakeStridedViewOp>(loc, viewType(attr), root);
    }
    auto attr = tv::PartitionViewAttr::get(ctx, tile, padding);
    return b.create<tv::MakePartitionViewOp>(loc, viewType(attr), root);
  }
};

struct RecognizeTensorViewPass
    : PassWrapper<RecognizeTensorViewPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RecognizeTensorViewPass)
  StringRef getArgument() const override { return "recognize-tensor-view"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<tv::TensorViewDialect, tensor::TensorDialect,
                    arith::ArithDialect>();
  }

  template <typename Op> void rewrite(Op op, Type type) {
    auto data = dyn_cast<RankedTensorType>(type);
    Tile tile;
    if (!tile.match(op, data))
      return;
    OpBuilder b(op);
    Location loc = op.getLoc();
    SmallVector<Value> indices;
    Operation *prev = op->getPrevNode();
    Value view = tile.build(b, loc, data, indices);
    // Only move newly emitted, non-trapping scalar/descriptor calculations.
    // In particular, keep gathers, scans, vector masks and all existing
    // program operations at their original execution frequency.
    Operation *first = prev ? prev->getNextNode() : &op->getBlock()->front();
    for (Operation *node = first, *next; node != op.getOperation();
         node = next) {
      next = node->getNextNode();
      if (!isa<arith::ConstantOp, arith::IndexCastOp, arith::MaxSIOp,
               arith::MinSIOp, arith::SubIOp, arith::AddIOp, arith::MulIOp,
               arith::SelectOp, PtrToIntOp, AddPtrOp, tv::MakeTensorViewOp,
               tv::MakePartitionViewOp, tv::MakeStridedViewOp,
               tv::MakeGatherScatterViewOp>(node) ||
          isa<ShapedType>(node->getResult(0).getType()))
        continue;
      while (auto loop = dyn_cast<scf::ForOp>(node->getParentOp())) {
        if (!llvm::all_of(node->getOperands(), [&](Value v) {
              return loop.isDefinedOutsideOfLoop(v);
            }))
          break;
        node->moveBefore(loop);
      }
    }
    if constexpr (std::is_same_v<Op, LoadOp>) {
      Value init = b.create<tensor::EmptyOp>(loc, data.getShape(),
                                             data.getElementType());
      Value result =
          b.create<tv::ViewLoadOp>(loc, data, view, init, indices).getResult();
      op.getResult().replaceAllUsesWith(result);
    } else {
      b.create<tv::ViewStoreOp>(loc, view, op.getValue(), indices);
    }
    op.erase();
  }

  void runOnOperation() override {
    getOperation().walk([&](Operation *op) {
      if (auto load = dyn_cast<LoadOp>(op))
        rewrite(load, load.getType());
      else if (auto store = dyn_cast<StoreOp>(op))
        rewrite(store, store.getValue().getType());
    });
  }
};
} // namespace

std::unique_ptr<Pass> mlir::triton::createRecognizeTensorViewPass() {
  return std::make_unique<RecognizeTensorViewPass>();
}
