#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir::triton {
std::unique_ptr<Pass> createRecognizeTensorViewPass();
}
