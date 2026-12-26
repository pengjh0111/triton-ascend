// RUN: triton-opt %s --recognize-tensor-view --mark-tensor-kind --verify-each | FileCheck %s

// CHECK-LABEL: @roles(
// CHECK-SAME: !tt.ptr<f32> {tt.tensor_kind = 0 : i32}
// CHECK-SAME: !tt.ptr<f32> {tt.tensor_kind = 1 : i32}
// CHECK-SAME: !tt.ptr<f32> {tt.tensor_kind = 2 : i32}
// CHECK: tv.view_load
// CHECK: tv.view_store
// CHECK: tv.view_load
// CHECK: tt.store
tt.func @roles(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>, %c: !tt.ptr<f32>, %m: tensor<8xi1>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %x = tt.splat %a : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %y = tt.splat %b : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %z = tt.splat %c : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %p = tt.addptr %x, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %q = tt.addptr %y, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %r = tt.addptr %z, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %p : tensor<8x!tt.ptr<f32>>
  tt.store %q, %v : tensor<8x!tt.ptr<f32>>
  %w = tt.load %r : tensor<8x!tt.ptr<f32>>
  tt.store %r, %w, %m : tensor<8x!tt.ptr<f32>>
  tt.return
}
