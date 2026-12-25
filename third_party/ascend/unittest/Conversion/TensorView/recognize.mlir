// RUN: triton-opt %s --recognize-tensor-view --canonicalize --cse --verify-each | FileCheck %s

// CHECK-LABEL: @tail
// CHECK: tt.ptr_to_int
// CHECK: tv.make_tensor_view
// CHECK: tv.make_partition_view
// CHECK-SAME: tile = [8]
// CHECK-SAME: padding_value = zero
// CHECK: tv.view_load
// CHECK-SAME: outs(
// CHECK: tv.view_store
tt.func @tail(%p: !tt.ptr<f32>, %block: i32, %n: i32) {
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
  %v = tt.load %ptr, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %mask : tensor<8x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: @window
// CHECK: tv.make_strided_view
// CHECK-SAME: strides=[3]
// CHECK-SAME: traversal_strides = [16]
// CHECK-SAME: "-inf"
// CHECK: tv.view_load
tt.func @window(%p: !tt.ptr<f32>, %block: i32, %n: i32) -> tensor<8xf32> {
  %b = arith.constant 16 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
  %wide = arith.extsi %i : tensor<8xi32> to tensor<8xi64>
  %pitch = arith.constant dense<3> : tensor<8xi64>
  %offset = arith.muli %wide, %pitch : tensor<8xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %neg = arith.constant dense<0xFF800000> : tensor<8xf32>
  %v = tt.load %ptr, %mask, %neg : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @sparse
// CHECK: tv.make_gather_scatter_view
// CHECK-SAME: sparse_dim = [0]
// CHECK: tv.view_load
// CHECK: tv.view_store
// CHECK: tt.store
tt.func @sparse(%p: !tt.ptr<f32>) {
  %ids = arith.constant dense<[3,0,7,2]> : tensor<4xi32>
  %repeat = arith.constant dense<[1,2,1,0]> : tensor<4xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %ids : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %dup = tt.addptr %base, %repeat : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %v = tt.load %ptr : tensor<4x!tt.ptr<f32>>
  tt.store %ptr, %v : tensor<4x!tt.ptr<f32>>
  tt.store %dup, %v : tensor<4x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: @matrix
// CHECK: tv.make_partition_view
// CHECK-SAME: strides=[8, 1]
// CHECK-SAME: tile = [2, 4]
// CHECK: tv.view_load
// CHECK: tv.view_store
tt.func @matrix(%p: !tt.ptr<f32>) {
  %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %c = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %a = tt.expand_dims %r {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %b = tt.expand_dims %c {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %pitch = arith.constant dense<8> : tensor<2x1xi32>
  %row = arith.muli %a, %pitch : tensor<2x1xi32>
  %rows = tt.broadcast %row : tensor<2x1xi32> -> tensor<2x4xi32>
  %cols = tt.broadcast %b : tensor<1x4xi32> -> tensor<2x4xi32>
  %offset = arith.addi %rows, %cols : tensor<2x4xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %offset : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
  %v = tt.load %ptr : tensor<2x4x!tt.ptr<f32>>
  tt.store %ptr, %v : tensor<2x4x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: @reject
// CHECK-NOT: tv.
// CHECK: tt.load
// CHECK: tt.load
// CHECK: tt.load
// CHECK: tt.store
// CHECK-NOT: tv.
tt.func @reject(%p: !tt.ptr<f32>, %m: tensor<8xi1>, %n: i32) -> tensor<8xf32> {
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %tail = arith.cmpi slt, %lane, %bound : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %lane : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %one = arith.constant dense<1.0> : tensor<8xf32>
  %x = tt.load %ptr, %tail, %one : tensor<8x!tt.ptr<f32>>
  %y = tt.load %ptr {isVolatile = true} : tensor<8x!tt.ptr<f32>>
  %z = tt.load %ptr, %m : tensor<8x!tt.ptr<f32>>
  %sum = arith.addf %x, %y : tensor<8xf32>
  tt.store %ptr, %sum, %m : tensor<8x!tt.ptr<f32>>
  tt.return %z : tensor<8xf32>
}

// CHECK-LABEL: @overlap
// CHECK: tv.make_strided_view
// CHECK-SAME: strides=[3]
// CHECK-SAME: traversal_strides = [4]
// CHECK-SAME: "-inf"
// CHECK: tv.view_load
tt.func @overlap(%p: !tt.ptr<f32>, %block: i32, %n: i32) -> tensor<8xf32> {
  %b = arith.constant 4 : i32
  %start = arith.muli %block, %b : i32
  %origin = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %origin, %lane overflow<nsw> : tensor<8xi32>
  %bound = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
  %wide = arith.extsi %i : tensor<8xi32> to tensor<8xi64>
  %pitch = arith.constant dense<3> : tensor<8xi64>
  %offset = arith.muli %wide, %pitch : tensor<8xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %neg = arith.constant dense<0xFF800000> : tensor<8xf32>
  %v = tt.load %ptr, %mask, %neg : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// CHECK-LABEL: @take
// CHECK: dense<-1>
// CHECK: tv.view_load
// CHECK: %[[IDS:.*]] = arith.select
// CHECK: tv.make_gather_scatter_view
// CHECK: tv.view_load {{.*}}[%[[IDS]]]
// CHECK: tt.store
tt.func @take(%p: !tt.ptr<f32>, %q: !tt.ptr<i32>, %n: i32, %m: i32) {
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %len = tt.splat %m : i32 -> tensor<8xi32>
  %tail = arith.cmpi slt, %lane, %len : tensor<8xi32>
  %source = tt.splat %q : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ip = tt.addptr %source, %lane : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %ids = tt.load %ip, %tail, %zero : tensor<8x!tt.ptr<i32>>
  %end = tt.splat %n : i32 -> tensor<8xi32>
  %lo = arith.cmpi sge, %ids, %zero : tensor<8xi32>
  %hi = arith.cmpi slt, %ids, %end : tensor<8xi32>
  %ok = arith.andi %lo, %hi : tensor<8xi1>
  %mask = arith.andi %tail, %ok : tensor<8xi1>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %ids : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %ptr, %mask : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %mask : tensor<8x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: @grid
// CHECK: scf.for
// CHECK: tv.make_partition_view
// CHECK: tv.view_store
tt.func @grid(%p: !tt.ptr<f32>, %pid: i32, %n: i32, %workers: i32, %v: tensor<8xf32>) {
  %b = arith.constant 8 : i32
  %start = arith.muli %pid, %b : i32
  %delta = arith.muli %workers, %b : i32
  scf.for %iv = %start to %n step %delta : i32 {
    %origin = tt.splat %iv : i32 -> tensor<8xi32>
    %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %i = arith.addi %origin, %lane : tensor<8xi32>
    %bound = tt.splat %n : i32 -> tensor<8xi32>
    %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
    %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %ptr, %v, %mask : tensor<8x!tt.ptr<f32>>
  }
  tt.return
}

// CHECK-LABEL: @extended
// CHECK: tt.ptr_to_int
// CHECK: tv.make_tensor_view
// CHECK: tv.make_partition_view
// CHECK-SAME: tile = [8]
// CHECK-SAME: padding_value = zero
// CHECK: tv.view_load
// CHECK-SAME: outs(
// CHECK: tv.view_store
tt.func @extended(%p: !tt.ptr<f32>, %block: i32, %n: i64) {
  %b = arith.constant 8 : i32
  %start = arith.muli %block, %b : i32
  %ws = arith.extsi %start : i32 to i64
  %origin = tt.splat %ws : i64 -> tensor<8xi64>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %wl = arith.extsi %lane : tensor<8xi32> to tensor<8xi64>
  %i = arith.addi %origin, %wl : tensor<8xi64>
  %bound = tt.splat %n : i64 -> tensor<8xi64>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %ptr, %mask, %zero : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %mask : tensor<8x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: @take64
// CHECK: dense<-1>
// CHECK: tv.view_load
// CHECK: %[[IDS:.*]] = arith.select
// CHECK: tv.make_gather_scatter_view
// CHECK: tv.view_load {{.*}}[%[[IDS]]]
// CHECK: tt.store
tt.func @take64(%p: !tt.ptr<f32>, %q: !tt.ptr<i64>, %n: i64, %m: i32) {
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %len = tt.splat %m : i32 -> tensor<8xi32>
  %tail = arith.cmpi slt, %lane, %len : tensor<8xi32>
  %source = tt.splat %q : !tt.ptr<i64> -> tensor<8x!tt.ptr<i64>>
  %ip = tt.addptr %source, %lane : tensor<8x!tt.ptr<i64>>, tensor<8xi32>
  %zero = arith.constant dense<0> : tensor<8xi64>
  %ids = tt.load %ip, %tail, %zero : tensor<8x!tt.ptr<i64>>
  %end = tt.splat %n : i64 -> tensor<8xi64>
  %lo = arith.cmpi sge, %ids, %zero : tensor<8xi64>
  %hi = arith.cmpi slt, %ids, %end : tensor<8xi64>
  %ok = arith.andi %lo, %hi : tensor<8xi1>
  %mask = arith.andi %tail, %ok : tensor<8xi1>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %ids : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
  %v = tt.load %ptr, %mask : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %mask : tensor<8x!tt.ptr<f32>>
  tt.return
}
