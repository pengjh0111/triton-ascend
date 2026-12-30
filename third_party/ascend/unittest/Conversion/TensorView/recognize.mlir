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

// CHECK-LABEL: @block
// CHECK: tv.make_tensor_view
// CHECK-SAME: strides=[?, 1]
// CHECK: tv.make_strided_view
// CHECK-SAME: traversal_strides = [1, 4]
// CHECK: tv.view_load
// CHECK: tv.view_store
tt.func @block(%p: !tt.ptr<f32>, %m: i64, %n: i64, %row: i32) {
  %one = arith.constant 1 : i64
  %zero = arith.constant 0 : i32
  %four = arith.constant 4 : i32
  %b = tt.make_tensor_ptr %p, [%m, %n], [%n, %one], [%row, %zero] {order = array<i32: 1, 0>} : <tensor<2x4xf32>>
  %a = tt.advance %b, [%zero, %four] : !tt.ptr<tensor<2x4xf32>>
  %v = tt.load %a {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<2x4xf32>>
  tt.store %a, %v {boundaryCheck = array<i32: 0, 1>} : !tt.ptr<tensor<2x4xf32>>
  tt.return
}

// CHECK-LABEL: @partial
// CHECK: tt.addptr
// CHECK: tv.make_tensor_view
// CHECK-SAME: tensor_view<2x?xf32
// CHECK: tv.view_load
// CHECK-SAME: nan
// CHECK: tt.store
tt.func @partial(%p: !tt.ptr<f32>, %m: i64, %n: i64, %pitch: i64, %row: i32) {
  %one = arith.constant 1 : i64
  %zero = arith.constant 0 : i32
  %b = tt.make_tensor_ptr %p, [%m, %n], [%pitch, %one], [%row, %zero] {order = array<i32: 1, 0>} : <tensor<2x4xf32>>
  %v = tt.load %b {boundaryCheck = array<i32: 1>, padding = 2 : i32} : !tt.ptr<tensor<2x4xf32>>
  tt.store %b, %v {boundaryCheck = array<i32: 1>} : !tt.ptr<tensor<2x4xf32>>
  tt.return
}

// CHECK-LABEL: @compact
// CHECK-COUNT-1: "tt.scan"
// CHECK: arith.select
// CHECK: tv.make_gather_scatter_view
// CHECK: tv.view_load
// CHECK: tv.view_store
// CHECK: tt.store
tt.func @compact(%p: !tt.ptr<f32>, %bits: tensor<8xi1>, %tail: tensor<8xi1>) {
  %one = arith.constant dense<1> : tensor<8xi32>
  %x = arith.extui %bits : tensor<8xi1> to tensor<8xi32>
  %s = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %a, %b : i32
    tt.scan.return %sum : i32
  }) : (tensor<8xi32>) -> tensor<8xi32>
  %idx = arith.subi %s, %one : tensor<8xi32>
  %m = arith.andi %bits, %tail : tensor<8xi1>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %idx : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %ptr, %m : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %m : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %tail : tensor<8x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: @compact_add
// CHECK-COUNT-1: "tt.scan"
// CHECK: arith.select
// CHECK: tv.make_gather_scatter_view
// CHECK: tv.view_load
// CHECK: tv.view_store
// CHECK: tt.store
tt.func @compact_add(%p: !tt.ptr<f32>, %bits: tensor<8xi1>, %tail: tensor<8xi1>) {
  %one = arith.constant dense<-1> : tensor<8xi32>
  %x = arith.extui %bits : tensor<8xi1> to tensor<8xi32>
  %s = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %b, %a : i32
    tt.scan.return %sum : i32
  }) : (tensor<8xi32>) -> tensor<8xi32>
  %idx = arith.addi %one, %s : tensor<8xi32>
  %m = arith.andi %bits, %tail : tensor<8xi1>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %idx : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %ptr, %m : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %m : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %tail : tensor<8x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: @wrong_compact_sum
// CHECK-NOT: tv.make_gather_scatter_view
// CHECK: tt.load
// CHECK-COUNT-2: tt.store
tt.func @wrong_compact_sum(%p: !tt.ptr<f32>, %bits: tensor<8xi1>, %tail: tensor<8xi1>) {
  %one = arith.constant dense<-1> : tensor<8xi32>
  %x = arith.extui %bits : tensor<8xi1> to tensor<8xi32>
  %s = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %b, %b : i32
    tt.scan.return %sum : i32
  }) : (tensor<8xi32>) -> tensor<8xi32>
  %idx = arith.addi %one, %s : tensor<8xi32>
  %m = arith.andi %bits, %tail : tensor<8xi1>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %idx : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %ptr, %m : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %m : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v, %tail : tensor<8x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: @rotate
// CHECK: tv.make_gather_scatter_view
// CHECK: tv.view_load
// CHECK: tv.view_store
// CHECK: tt.store
tt.func @rotate(%p: !tt.ptr<f32>, %shift: i32, %vector: tensor<8xi32>) {
  %mask = arith.constant dense<7> : tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %k = tt.splat %shift : i32 -> tensor<8xi32>
  %sum = arith.addi %lane, %k : tensor<8xi32>
  %idx = arith.andi %sum, %mask : tensor<8xi32>
  %bad = arith.andi %vector, %mask : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %idx : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %dup = tt.addptr %base, %bad : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %ptr : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %v : tensor<8x!tt.ptr<f32>>
  tt.store %dup, %v : tensor<8x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: @row_gather
// CHECK: tv.make_tensor_view
// CHECK-SAME: strides=[?, 1]
// CHECK: tv.make_gather_scatter_view
// CHECK-SAME: sparse_dim = [0]
// CHECK: tv.view_load
tt.func @row_gather(%p: !tt.ptr<f32>, %idx: tensor<2xi32>, %pitch: i64, %n: i32, %tail: tensor<2xi32>) -> tensor<2x4xf32> {
  %zero = arith.constant dense<0> : tensor<2xi32>
  %end = tt.splat %n : i32 -> tensor<2xi32>
  %lo = arith.cmpi sge, %idx, %zero : tensor<2xi32>
  %hi = arith.cmpi slt, %idx, %end : tensor<2xi32>
  %both = arith.andi %lo, %hi : tensor<2xi1>
  %ok = arith.cmpi sge, %tail, %zero : tensor<2xi32>
  %valid = arith.andi %ok, %both : tensor<2xi1>
  %a = tt.expand_dims %valid {axis = 1 : i32} : tensor<2xi1> -> tensor<2x1xi1>
  %mask = tt.broadcast %a : tensor<2x1xi1> -> tensor<2x4xi1>
  %wide = arith.extsi %idx : tensor<2xi32> to tensor<2xi64>
  %r = tt.expand_dims %wide {axis = 1 : i32} : tensor<2xi64> -> tensor<2x1xi64>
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

// CHECK-LABEL: @linear
// CHECK: arith.select
// CHECK: tv.make_partition_view
// CHECK: tv.view_load
// CHECK: tt.load
tt.func @linear(%p: !tt.ptr<f32>, %d: i32, %pitch: i32, %gate: i1) -> tensor<8xf32> {
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %width = tt.splat %d : i32 -> tensor<8xi32>
  %stride = tt.splat %pitch : i32 -> tensor<8xi32>
  %r = arith.divsi %lane, %width : tensor<8xi32>
  %c = arith.remsi %lane, %width : tensor<8xi32>
  %a = arith.muli %r, %width : tensor<8xi32>
  %b = arith.muli %r, %stride : tensor<8xi32>
  %i = arith.addi %a, %c : tensor<8xi32>
  %j = arith.addi %b, %c : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %x = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %y = tt.addptr %base, %j : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %m = tt.splat %gate : i1 -> tensor<8xi1>
  %v = tt.load %x, %m : tensor<8x!tt.ptr<f32>>
  %w = tt.load %y, %m : tensor<8x!tt.ptr<f32>>
  %res = arith.addf %v, %w : tensor<8xf32>
  tt.return %res : tensor<8xf32>
}

// CHECK-LABEL: @search
// CHECK: tv.make_gather_scatter_view
// CHECK: scf.for
// CHECK: arith.divsi
// CHECK: arith.select
// CHECK-NOT: tv.make_tensor_view
// CHECK: tv.view_load
// CHECK: tt.load
tt.func @search(%p: !tt.ptr<i32>, %n: i32, %steps: i32, %tail: tensor<8xi1>) -> tensor<8xi32> {
  %zero = arith.constant dense<0> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %init = tt.splat %n : i32 -> tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %lb = arith.constant 0 : i32
  %step = arith.constant 1 : i32
  %s:2 = scf.for %i = %lb to %steps step %step iter_args(%lo = %zero, %hi = %init) -> (tensor<8xi32>, tensor<8xi32>) : i32 {
    %active = arith.cmpi slt, %lo, %hi : tensor<8xi32>
    %m = arith.andi %active, %tail : tensor<8xi1>
    %len = arith.subi %hi, %lo : tensor<8xi32>
    %half = arith.divsi %len, %two : tensor<8xi32>
    %mid = arith.addi %lo, %half : tensor<8xi32>
    %ptr = tt.addptr %base, %mid : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %v = tt.load %ptr, %m, %zero : tensor<8x!tt.ptr<i32>>
    %w = tt.load %ptr, %tail, %zero : tensor<8x!tt.ptr<i32>>
    %left = arith.cmpi slt, %v, %w : tensor<8xi32>
    %right = arith.cmpi sge, %v, %w : tensor<8xi32>
    %dec = arith.andi %m, %left : tensor<8xi1>
    %inc = arith.andi %m, %right : tensor<8xi1>
    %next = arith.addi %mid, %one : tensor<8xi32>
    %l = arith.select %inc, %next, %lo : tensor<8xi1>, tensor<8xi32>
    %h = arith.select %dec, %mid, %hi : tensor<8xi1>, tensor<8xi32>
    scf.yield %l, %h : tensor<8xi32>, tensor<8xi32>
  }
  tt.return %s#0 : tensor<8xi32>
}

// A dense vector used by a dot epilogue must remain sliceable by sub-block
// tiling. An independent vector load of the same shape is still eligible.
// CHECK-LABEL: @dot_epilogue
// CHECK: tt.load
// CHECK: tv.view_load
// CHECK: tt.dot
// CHECK: tt.broadcast
tt.func @dot_epilogue(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>, %a: tensor<16x32xf16>, %b: tensor<32x16xf16>) -> (tensor<16x16xf32>, tensor<16xf32>) {
  %lane = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %inp = tt.load %ptr : tensor<16x!tt.ptr<f32>>
  %other = tt.splat %q : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ptr2 = tt.addptr %other, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %copy = tt.load %ptr2 : tensor<16x!tt.ptr<f32>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %dot = tt.dot %a, %b, %zero : tensor<16x32xf16> * tensor<32x16xf16> -> tensor<16x16xf32>
  %col = tt.expand_dims %inp {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
  %bias = tt.broadcast %col : tensor<16x1xf32> -> tensor<16x16xf32>
  %sum = arith.addf %bias, %dot : tensor<16x16xf32>
  tt.return %sum, %copy : tensor<16x16xf32>, tensor<16xf32>
}
