// RUN: triton-opt %s --recognize-tensor-view --canonicalize --cse --verify-each | FileCheck %s

// CHECK-LABEL: @paired
// CHECK: arith.select
// CHECK: arith.muli {{.*}} : index
// CHECK: tv.make_gather_scatter_view
// CHECK: tv.view_load
tt.func @paired(%base: !tt.ptr<f32>, %r: tensor<8xi64>, %c: tensor<8xi64>, %rows: i32, %cols: i32, %pitch: i32) -> tensor<8xf32> {
  %m = arith.extsi %rows : i32 to i64
  %n = arith.extsi %cols : i32 to i64
  %width = arith.extsi %pitch : i32 to i64
  %z = arith.constant dense<0> : tensor<8xi64>
  %mr = tt.splat %m : i64 -> tensor<8xi64>
  %nc = tt.splat %n : i64 -> tensor<8xi64>
  %stride = tt.splat %width : i64 -> tensor<8xi64>
  %rl = arith.cmpi sge, %r, %z : tensor<8xi64>
  %rh = arith.cmpi sgt, %mr, %r : tensor<8xi64>
  %cl = arith.cmpi sle, %z, %c : tensor<8xi64>
  %ch = arith.cmpi slt, %c, %nc : tensor<8xi64>
  %a = arith.andi %rl, %rh : tensor<8xi1>
  %b = arith.andi %cl, %ch : tensor<8xi1>
  %mask = arith.andi %a, %b : tensor<8xi1>
  %off = arith.muli %r, %nc : tensor<8xi64>
  %id = arith.addi %off, %c : tensor<8xi64>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %addr = tt.addptr %p, %id : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %v = tt.load %addr, %mask : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @different_pitch
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @different_pitch(%base: !tt.ptr<f32>, %r: tensor<8xi64>, %c: tensor<8xi64>, %rows: i32, %cols: i32, %pitch: i32) -> tensor<8xf32> {
  %m = arith.extsi %rows : i32 to i64
  %n = arith.extsi %cols : i32 to i64
  %width = arith.extsi %pitch : i32 to i64
  %z = arith.constant dense<0> : tensor<8xi64>
  %mr = tt.splat %m : i64 -> tensor<8xi64>
  %nc = tt.splat %n : i64 -> tensor<8xi64>
  %stride = tt.splat %width : i64 -> tensor<8xi64>
  %rl = arith.cmpi sge, %r, %z : tensor<8xi64>
  %rh = arith.cmpi sgt, %mr, %r : tensor<8xi64>
  %cl = arith.cmpi sle, %z, %c : tensor<8xi64>
  %ch = arith.cmpi slt, %c, %nc : tensor<8xi64>
  %a = arith.andi %rl, %rh : tensor<8xi1>
  %b = arith.andi %cl, %ch : tensor<8xi1>
  %mask = arith.andi %a, %b : tensor<8xi1>
  %off = arith.muli %r, %stride : tensor<8xi64>
  %id = arith.addi %off, %c : tensor<8xi64>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %addr = tt.addptr %p, %id : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %v = tt.load %addr, %mask : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @no_lower
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @no_lower(%base: !tt.ptr<f32>, %r: tensor<8xi64>, %c: tensor<8xi64>, %rows: i32, %cols: i32, %pitch: i32) -> tensor<8xf32> {
  %m = arith.extsi %rows : i32 to i64
  %n = arith.extsi %cols : i32 to i64
  %width = arith.extsi %pitch : i32 to i64
  %z = arith.constant dense<0> : tensor<8xi64>
  %mr = tt.splat %m : i64 -> tensor<8xi64>
  %nc = tt.splat %n : i64 -> tensor<8xi64>
  %stride = tt.splat %width : i64 -> tensor<8xi64>
  %rl = arith.cmpi sge, %r, %z : tensor<8xi64>
  %rh = arith.cmpi sgt, %mr, %r : tensor<8xi64>
  %cl = arith.cmpi sle, %z, %c : tensor<8xi64>
  %ch = arith.cmpi slt, %c, %nc : tensor<8xi64>
  %a = arith.andi %rh, %rh : tensor<8xi1>
  %b = arith.andi %cl, %ch : tensor<8xi1>
  %mask = arith.andi %a, %b : tensor<8xi1>
  %off = arith.muli %r, %nc : tensor<8xi64>
  %id = arith.addi %off, %c : tensor<8xi64>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %addr = tt.addptr %p, %id : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %v = tt.load %addr, %mask : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @or_mask
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @or_mask(%base: !tt.ptr<f32>, %r: tensor<8xi64>, %c: tensor<8xi64>, %rows: i32, %cols: i32, %pitch: i32) -> tensor<8xf32> {
  %m = arith.extsi %rows : i32 to i64
  %n = arith.extsi %cols : i32 to i64
  %width = arith.extsi %pitch : i32 to i64
  %z = arith.constant dense<0> : tensor<8xi64>
  %mr = tt.splat %m : i64 -> tensor<8xi64>
  %nc = tt.splat %n : i64 -> tensor<8xi64>
  %stride = tt.splat %width : i64 -> tensor<8xi64>
  %rl = arith.cmpi sge, %r, %z : tensor<8xi64>
  %rh = arith.cmpi sgt, %mr, %r : tensor<8xi64>
  %cl = arith.cmpi sle, %z, %c : tensor<8xi64>
  %ch = arith.cmpi slt, %c, %nc : tensor<8xi64>
  %a = arith.andi %rl, %rh : tensor<8xi1>
  %b = arith.ori %cl, %ch : tensor<8xi1>
  %mask = arith.andi %a, %b : tensor<8xi1>
  %off = arith.muli %r, %nc : tensor<8xi64>
  %id = arith.addi %off, %c : tensor<8xi64>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %addr = tt.addptr %p, %id : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %v = tt.load %addr, %mask : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @clamped
// CHECK: tv.make_gather_scatter_view
// CHECK: tv.view_load
tt.func @clamped(%base: !tt.ptr<f32>, %x: tensor<8xi32>, %n: i32) -> tensor<8xf32> {
  %z = arith.constant dense<0> : tensor<8xi32>
  %i = arith.maxsi %x, %z : tensor<8xi32>
  %limit = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %limit : tensor<8xi32>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %addr = tt.addptr %p, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %addr, %mask : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @unknown_sign
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @unknown_sign(%base: !tt.ptr<f32>, %x: tensor<8xi32>, %n: i32) -> tensor<8xf32> {
  %z = arith.constant dense<0> : tensor<8xi32>
  %i = arith.maxsi %x, %z : tensor<8xi32>
  %limit = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi ult, %x, %limit : tensor<8xi32>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %addr = tt.addptr %p, %x : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %addr, %mask : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @unsigned_bound
// CHECK: tv.make_gather_scatter_view
// CHECK: tv.view_load
tt.func @unsigned_bound(%base: !tt.ptr<f32>, %x: tensor<8xi32>, %n: i32) -> tensor<8xf32> {
  %z = arith.constant dense<0> : tensor<8xi32>
  %i = arith.maxsi %x, %z : tensor<8xi32>
  %limit = arith.constant dense<128> : tensor<8xi32>
  %mask = arith.cmpi ult, %x, %limit : tensor<8xi32>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %addr = tt.addptr %p, %x : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %addr, %mask : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}
