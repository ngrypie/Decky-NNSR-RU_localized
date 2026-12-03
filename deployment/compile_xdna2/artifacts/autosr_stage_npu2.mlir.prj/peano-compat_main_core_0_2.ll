; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target triple = "aie2p"

@in_col0__cons__buf1 = external global [4096 x i8]
@in_col0__cons__buf0 = external global [4096 x i8]
@out_col0__buf1 = external global [4096 x i8]
@out_col0__buf0 = external global [4096 x i8]
@w_col0__cons__buf0 = external global [2304 x i8]

declare void @debug_i32(i32)

; Unknown intrinsic
declare void @llvm.aie2p.event(i32)

; Unknown intrinsic
declare void @llvm.aie2p.put.ms(i32, i32)

; Unknown intrinsic
declare { i32, i32 } @llvm.aie2p.get.ss()

; Unknown intrinsic
declare void @llvm.aie2p.mcd.write.vec(<16 x i32>, i32)

; Unknown intrinsic
declare <16 x i32> @llvm.aie2p.scd.read.vec(i32)

; Unknown intrinsic
declare void @llvm.aie2p.acquire(i32, i32)

; Unknown intrinsic
declare void @llvm.aie2p.release(i32, i32)

; Unknown intrinsic
declare void @llvm.aie2p.set.ctrl.reg(i32, i32)

declare void @autosr_conv3x3_relu_i8(ptr, ptr, ptr)

define void @core_0_2() {
  %1 = alloca { ptr, ptr, i64, [1 x i64], [1 x i64] }, i64 1
  store { ptr, ptr, i64, [1 x i64], [1 x i64] } { ptr inttoptr (i64 3735928559 to ptr), ptr @in_col0__cons__buf0, i64 0, [1 x i64] [i64 4096], [1 x i64] [i64 1] }, ptr %1
  %2 = alloca { ptr, ptr, i64, [1 x i64], [1 x i64] }, i64 1
  store { ptr, ptr, i64, [1 x i64], [1 x i64] } { ptr inttoptr (i64 3735928559 to ptr), ptr @in_col0__cons__buf1, i64 0, [1 x i64] [i64 4096], [1 x i64] [i64 1] }, ptr %2
  %3 = alloca { ptr, ptr, i64, [1 x i64], [1 x i64] }, i64 1
  store { ptr, ptr, i64, [1 x i64], [1 x i64] } { ptr inttoptr (i64 3735928559 to ptr), ptr @out_col0__buf0, i64 0, [1 x i64] [i64 4096], [1 x i64] [i64 1] }, ptr %3
  %4 = alloca { ptr, ptr, i64, [1 x i64], [1 x i64] }, i64 1
  store { ptr, ptr, i64, [1 x i64], [1 x i64] } { ptr inttoptr (i64 3735928559 to ptr), ptr @out_col0__buf1, i64 0, [1 x i64] [i64 4096], [1 x i64] [i64 1] }, ptr %4
  br label %5

5:                                                ; preds = %19, %0
  call void @llvm.aie2p.acquire(i32 49, i32 -1)
  br label %6

6:                                                ; preds = %9, %5
  %7 = phi i32 [ %18, %9 ], [ 0, %5 ]
  %8 = icmp slt i32 %7, 8
  br i1 %8, label %9, label %19

9:                                                ; preds = %6
  call void @llvm.aie2p.acquire(i32 53, i32 -1)
  %10 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %1
  call void @llvm.aie2p.acquire(i32 50, i32 -1)
  %11 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %3
  %12 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %10, 1
  %13 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %11, 1
  call void @autosr_conv3x3_relu_i8(ptr %12, ptr @w_col0__cons__buf0, ptr %13)
  call void @llvm.aie2p.release(i32 52, i32 1)
  %14 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %1
  %15 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %2
  store { ptr, ptr, i64, [1 x i64], [1 x i64] } %15, ptr %1
  store { ptr, ptr, i64, [1 x i64], [1 x i64] } %14, ptr %2
  call void @llvm.aie2p.release(i32 51, i32 1)
  %16 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %3
  %17 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %4
  store { ptr, ptr, i64, [1 x i64], [1 x i64] } %17, ptr %3
  store { ptr, ptr, i64, [1 x i64], [1 x i64] } %16, ptr %4
  %18 = add i32 %7, 1
  br label %6

19:                                               ; preds = %6
  call void @llvm.aie2p.release(i32 48, i32 1)
  br label %5
}

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
