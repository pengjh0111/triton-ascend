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

static bool matchAxis(Value term, ArrayRef<int64_t> tile,
                      MutableArrayRef<Axis> axes, bool store) {
  int dim = tile.size() == 1 ? 0 : -1;
  term = project(term, dim);
  int64_t stride = 1;
  if (auto mul = term.getDefiningOp<arith::MulIOp>()) {
    auto factor = integer(mul.getRhs());
    if (!factor || *factor <= 0 || *factor > INT32_MAX)
      return false;
    stride = *factor;
    term = project(mul.getLhs(), dim);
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
  axis.step = tile[dim];
  Value lanes = term;
  if (auto add = term.getDefiningOp<arith::AddIOp>()) {
    axis.origin = unsplat(add.getLhs());
    lanes = add.getRhs();
    if (!axis.origin) {
      axis.origin = unsplat(add.getRhs());
      lanes = add.getLhs();
    }
    if (!axis.origin)
      return false;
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
    if (mul) {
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
    return widened || stride == 1 ||
           (!axis.origin && (tile[dim] - 1) * stride <= INT32_MAX);
  }
  if (axis.origin || (!widened && stride != 1))
    return false;
  axis.sparse = true;
  // Constant scatter must be injective. Dynamic scatter stays in TTIR.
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
  return !store && isa_and_nonnull<LoadOp, tv::ViewLoadOp, arith::SelectOp>(
                       term.getDefiningOp());
}

static bool matchMask(Value mask, MutableArrayRef<Axis> axes) {
  if (!mask)
    return true;
  if (auto both = mask.getDefiningOp<arith::AndIOp>())
    return matchMask(both.getLhs(), axes) && matchMask(both.getRhs(), axes);
  int dim = axes.size() == 1 ? 0 : -1;
  auto cmp = project(mask, dim).getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return false;
  Value lhs = project(cmp.getLhs(), dim);
  if (dim < 0 || unsigned(dim) >= axes.size() || axes[dim].coordinate != lhs) {
    // A separate tail predicate on the index stream can be encoded by
    // selecting an out-of-bounds coordinate for those lanes only.
    if (axes.size() != 1 || !axes.front().sparse || axes.front().residualMask)
      return false;
    axes.front().residualMask = mask;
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
  SmallVector<Axis, 2> axes;
  tv::PaddingValue padding = tv::PaddingValue::ZERO;

  template <typename Op> bool match(Op op, RankedTensorType data) {
    constexpr bool store = std::is_same_v<Op, StoreOp>;
    if (!data || data.getEncoding() || !data.hasStaticShape() ||
        data.getRank() < 1 || data.getRank() > 2 ||
        !op.getBoundaryCheck().empty() ||
        op.getCache() != CacheModifier::NONE ||
        op.getEvict() != EvictionPolicy::NORMAL ||
        !op->getDiscardableAttrDictionary().empty())
      return false;
    if constexpr (!store)
      if (op.getIsVolatile() || op.getPadding() ||
          !matchPadding(op.getOther(), padding))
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
    while (auto add = ptr.template getDefiningOp<AddPtrOp>()) {
      Value offset = add.getOffset();
      if (auto sum = offset.getDefiningOp<arith::AddIOp>();
          axes.size() == 2 && sum) {
        if (!matchAxis(sum.getLhs(), tile, axes, store) ||
            !matchAxis(sum.getRhs(), tile, axes, store))
          return false;
        // Widening an i32 row + column sum must not undo wrapping.
        if (!getElementTypeOrSelf(offset).isInteger(64)) {
          if (axes[0].origin || axes[1].origin || axes[0].sparse ||
              axes[1].sparse ||
              (tile[0] - 1) * axes[0].stride + (tile[1] - 1) * axes[1].stride >
                  INT32_MAX)
            return false;
        }
      } else if (!matchAxis(offset, tile, axes, store))
        return false;
      ptr = add.getPtr();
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
        (axes[1].sparse || axes[0].stride < tile[1] * axes[1].stride))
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
    for (auto [dim, axis] : llvm::enumerate(axes)) {
      strides.push_back(axis.stride);
      pitches.push_back(constant(axis.stride));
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
        Value start = axis.origin ? index(axis.origin) : zero;
        Value end = axis.limit ? index(axis.limit)
                               : b.create<arith::AddIOp>(loc, start,
                                                         constant(tile[dim]))
                                     .getResult();
        // A signed upper-only mask admits negative coordinates. Move
        // the descriptor base back, preserving the original lane addresses.
        if (axis.origin && !axis.lowerBound) {
          // Bound the i64 extent before subtracting a negative bias.
          if (axis.limit && getElementTypeOrSelf(axis.coordinate).isInteger(64))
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
      if (!axis.limit && !axis.origin) {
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
    Value view = tile.build(b, loc, data, indices);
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
