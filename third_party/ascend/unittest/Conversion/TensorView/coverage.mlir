// RUN: triton-opt %s --recognize-tensor-view --canonicalize --cse --verify-each | FileCheck %s

// CHECK-LABEL: @uniform_prefix
// CHECK: tv.make_partition_view
// CHECK-SAME: tile = [1]
// CHECK: tv.view_load
// CHECK: tt.broadcast
// CHECK: arith.select
tt.func @uniform_prefix(%p: !tt.ptr<f32>, %block: i32, %n: i32) -> tensor<8xf32> {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %base, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @uniform_suffix
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @uniform_suffix(%p: !tt.ptr<f32>, %block: i32, %n: i32) -> tensor<8xf32> {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi sgt, %i, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %base, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @bool_bytes
// CHECK: tv.view_load
// CHECK-SAME: was_bool_to_int8 = true
// CHECK: arith.cmpi ne
tt.func @bool_bytes(%p: !tt.ptr<i1>, %block: i32, %n: i32) -> tensor<8xi1> {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<i1> -> tensor<8x!tt.ptr<i1>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i1>>, tensor<8xi32>
  %bytes = tt.bitcast %ptr : tensor<8x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i8>>
  %zero = arith.constant dense<0> : tensor<8xi8>
  %x = tt.load %bytes, %mask, %zero {was_bool_to_int8 = true} : tensor<8x!tt.ptr<i8>>
  %v = arith.cmpi ne, %x, %zero : tensor<8xi8>
  tt.return %v : tensor<8xi1>
}

// CHECK-LABEL: @unknown_attr
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @unknown_attr(%p: !tt.ptr<i1>, %block: i32, %n: i32) -> tensor<8xi1> {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<i1> -> tensor<8x!tt.ptr<i1>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i1>>, tensor<8xi32>
  %bytes = tt.bitcast %ptr : tensor<8x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i8>>
  %zero = arith.constant dense<0> : tensor<8xi8>
  %x = tt.load %bytes, %mask, %zero {was_bool_to_int8 = true, unknown = true} : tensor<8x!tt.ptr<i8>>
  %v = arith.cmpi ne, %x, %zero : tensor<8xi8>
  tt.return %v : tensor<8xi1>
}

// CHECK-LABEL: @byte_consumer
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @byte_consumer(%p: !tt.ptr<i1>, %block: i32, %n: i32) -> tensor<8xi1> {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<i1> -> tensor<8x!tt.ptr<i1>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i1>>, tensor<8xi32>
  %bytes = tt.bitcast %ptr : tensor<8x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i8>>
  %zero = arith.constant dense<0> : tensor<8xi8>
  %x = tt.load %bytes, %mask, %zero {was_bool_to_int8 = true} : tensor<8x!tt.ptr<i8>>
  %v = arith.cmpi sge, %x, %zero : tensor<8xi8>
  tt.return %v : tensor<8xi1>
}

// CHECK-LABEL: @shift
// CHECK: tt.addptr
// CHECK: tv.view_load
tt.func @shift(%p: !tt.ptr<f32>, %bias: i32, %block: i32, %n: i32) -> tensor<8xf32> {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %s = tt.splat %bias : i32 -> tensor<8xi32>
  %off = arith.addi %s, %i overflow<nsw> : tensor<8xi32>
  %ptr = tt.addptr %base, %off : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %ptr, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @wrapping_shift
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @wrapping_shift(%p: !tt.ptr<f32>, %bias: i32, %block: i32, %n: i32) -> tensor<8xf32> {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %s = tt.splat %bias : i32 -> tensor<8xi32>
  %off = arith.addi %s, %i : tensor<8xi32>
  %ptr = tt.addptr %base, %off : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %ptr, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @native_wide
// CHECK: arith.cmpi ult
// CHECK: tv.view_load
tt.func @native_wide(%p: !tt.ptr<f32>, %block: i64, %n: i64) -> tensor<8xf32> {
  %b = arith.constant 8 : i64
  %start = arith.muli %block, %b : i64
  %origin = tt.splat %start : i64 -> tensor<8xi64>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %wide = arith.extsi %lane : tensor<8xi32> to tensor<8xi64>
  %i = arith.addi %origin, %wide : tensor<8xi64>
  %bound = tt.splat %n : i64 -> tensor<8xi64>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %ptr, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @unaligned_wide
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @unaligned_wide(%p: !tt.ptr<f32>, %block: i64, %n: i64) -> tensor<8xf32> {
  %b = arith.constant 7 : i64
  %start = arith.muli %block, %b : i64
  %origin = tt.splat %start : i64 -> tensor<8xi64>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %wide = arith.extsi %lane : tensor<8xi32> to tensor<8xi64>
  %i = arith.addi %origin, %wide : tensor<8xi64>
  %bound = tt.splat %n : i64 -> tensor<8xi64>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %ptr, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @carried_exit
// CHECK: arith.maxsi
// CHECK: tv.view_load
tt.func @carried_exit(%p: !tt.ptr<f32>, %block: i32, %n: i32) -> tensor<8xf32> {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %step = arith.constant dense<8> : tensor<8xi32>
  %one = arith.constant 1 : i32
  %exit = scf.for %j = %block to %n step %one iter_args(%a = %i) -> (tensor<8xi32>) : i32 {
    %next = arith.addi %a, %step : tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %exit, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %exit : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %ptr, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @wrong_increment
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @wrong_increment(%p: !tt.ptr<f32>, %block: i32, %n: i32) -> tensor<8xf32> {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %step = arith.constant dense<4> : tensor<8xi32>
  %one = arith.constant 1 : i32
  %exit = scf.for %j = %block to %n step %one iter_args(%a = %i) -> (tensor<8xi32>) : i32 {
    %next = arith.addi %a, %step : tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %exit, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %exit : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %ptr, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @bounded_rows
// CHECK: arith.select
// CHECK: tv.make_gather_scatter_view
// CHECK: tv.view_load
tt.func @bounded_rows(%p: !tt.ptr<f32>, %idx: tensor<2xi64>, %pitch32: i32, %n: i32, %tail: tensor<2xi64>) -> tensor<2x4xf32> {
  %pitch = arith.extsi %pitch32 : i32 to i64
  %n64 = arith.extsi %n : i32 to i64
  %zero = arith.constant dense<0> : tensor<2xi64>
  %end = tt.splat %n64 : i64 -> tensor<2xi64>
  %lo = arith.cmpi sge, %idx, %zero : tensor<2xi64>
  %hi = arith.cmpi slt, %idx, %end : tensor<2xi64>
  %both = arith.andi %lo, %hi : tensor<2xi1>
  %ok = arith.cmpi sge, %tail, %zero : tensor<2xi64>
  %valid = arith.andi %ok, %both : tensor<2xi1>
  %a = tt.expand_dims %valid {axis = 1 : i32} : tensor<2xi1> -> tensor<2x1xi1>
  %mask = tt.broadcast %a : tensor<2x1xi1> -> tensor<2x4xi1>
  %r = tt.expand_dims %idx {axis = 1 : i32} : tensor<2xi64> -> tensor<2x1xi64>
  %s = tt.splat %pitch : i64 -> tensor<2x1xi64>
  %row = arith.muli %r, %s : tensor<2x1xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<2x1x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %row : tensor<2x1x!tt.ptr<f32>>, tensor<2x1xi64>
  %rows = tt.broadcast %ptr : tensor<2x1x!tt.ptr<f32>> -> tensor<2x4x!tt.ptr<f32>>
  %c = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %b = tt.expand_dims %c {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %cols = tt.broadcast %b : tensor<1x4xi32> -> tensor<2x4xi32>
  %ptrs = tt.addptr %rows, %cols : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
  %v = tt.load %ptrs, %mask : tensor<2x4x!tt.ptr<f32>>
  tt.return %v : tensor<2x4xf32>
}

// CHECK-LABEL: @missing_lower_bound
// CHECK-NOT: tv.
// CHECK: tt.load
tt.func @missing_lower_bound(%p: !tt.ptr<f32>, %idx: tensor<2xi64>, %pitch32: i32, %n: i32, %tail: tensor<2xi64>) -> tensor<2x4xf32> {
  %pitch = arith.extsi %pitch32 : i32 to i64
  %n64 = arith.extsi %n : i32 to i64
  %zero = arith.constant dense<0> : tensor<2xi64>
  %end = tt.splat %n64 : i64 -> tensor<2xi64>
  %lo = arith.cmpi sge, %idx, %zero : tensor<2xi64>
  %hi = arith.cmpi slt, %idx, %end : tensor<2xi64>
  %ok2 = arith.cmpi sge, %tail, %zero : tensor<2xi64>
  %both = arith.andi %ok2, %hi : tensor<2xi1>
  %ok = arith.cmpi sge, %tail, %zero : tensor<2xi64>
  %valid = arith.andi %ok, %both : tensor<2xi1>
  %a = tt.expand_dims %valid {axis = 1 : i32} : tensor<2xi1> -> tensor<2x1xi1>
  %mask = tt.broadcast %a : tensor<2x1xi1> -> tensor<2x4xi1>
  %r = tt.expand_dims %idx {axis = 1 : i32} : tensor<2xi64> -> tensor<2x1xi64>
  %s = tt.splat %pitch : i64 -> tensor<2x1xi64>
  %row = arith.muli %r, %s : tensor<2x1xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<2x1x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %row : tensor<2x1x!tt.ptr<f32>>, tensor<2x1xi64>
  %rows = tt.broadcast %ptr : tensor<2x1x!tt.ptr<f32>> -> tensor<2x4x!tt.ptr<f32>>
  %c = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %b = tt.expand_dims %c {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %cols = tt.broadcast %b : tensor<1x4xi32> -> tensor<2x4xi32>
  %ptrs = tt.addptr %rows, %cols : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
  %v = tt.load %ptrs, %mask : tensor<2x4x!tt.ptr<f32>>
  tt.return %v : tensor<2x4xf32>
}

// CHECK-LABEL: @guarded_subtile
// CHECK: arith.andi
// CHECK-SAME: : i1
// CHECK: tv.view_load
tt.func @guarded_subtile(%p: !tt.ptr<f32>, %bias: i64, %sub: i32, %a: i1, %g: i1, %block: i64, %n: i64) -> tensor<8xf32> {
  %b = arith.constant 8 : i64
  %start = arith.muli %block, %b : i64
  %k = arith.constant 8 : i32
  %subidx = arith.muli %sub, %k : i32
  %sub64 = arith.extsi %subidx : i32 to i64
  %sum = arith.addi %start, %sub64 : i64
  %origin = tt.splat %sum : i64 -> tensor<8xi64>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %wide = arith.extsi %lane : tensor<8xi32> to tensor<8xi64>
  %i = arith.addi %origin, %wide : tensor<8xi64>
  %bound = tt.splat %n : i64 -> tensor<8xi64>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %s = tt.splat %bias : i64 -> tensor<8xi64>
  %addr = arith.addi %s, %i : tensor<8xi64>
  %left = tt.splat %a : i1 -> tensor<8xi1>
  %right = tt.splat %g : i1 -> tensor<8xi1>
  %m = arith.andi %mask, %left : tensor<8xi1>
  %both = arith.andi %m, %right : tensor<8xi1>
  %ptr = tt.addptr %base, %addr : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %ptr, %both, %zero : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}
