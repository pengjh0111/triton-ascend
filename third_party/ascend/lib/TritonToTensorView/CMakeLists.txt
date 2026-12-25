add_triton_library(TritonToTensorView
  Recognize.cpp

  LINK_LIBS PUBLIC
  BiShengIRTensorViewDialect
  MLIRArithDialect
  MLIRPass
  MLIRSCFDialect
  MLIRTensorDialect
  TritonIR
)
