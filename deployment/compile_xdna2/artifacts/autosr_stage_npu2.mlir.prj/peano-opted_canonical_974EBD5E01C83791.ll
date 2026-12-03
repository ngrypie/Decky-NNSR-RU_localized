; ModuleID = '/mnt/d/Bazzite-NPU/deployment/compile_xdna2/artifacts/autosr_stage_npu2.mlir.prj/canonical_974EBD5E01C83791.ll'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p:20:32-i1:8:32-i8:8:32-i16:16:32-i32:32:32-f32:32:32-i64:32-f64:32-a:0:32-n32"
target triple = "aie2p"

@__aiecc_canon_0 = external global [4096 x i8]
@__aiecc_canon_1 = external global [4096 x i8]
@__aiecc_canon_2 = external global [4096 x i8]
@__aiecc_canon_3 = external global [4096 x i8]
@__aiecc_canon_4 = external global [2304 x i8]

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn
declare void @llvm.aie2p.acquire(i32, i32) #0

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn
declare void @llvm.aie2p.release(i32, i32) #0

declare void @autosr_conv3x3_relu_i8(ptr, ptr, ptr) local_unnamed_addr

; Function Attrs: noreturn
define void @__aiecc_canon_5() local_unnamed_addr #1 {
  br label %1

1:                                                ; preds = %1, %0
  tail call void @llvm.aie2p.acquire(i32 49, i32 -1)
  tail call void @llvm.aie2p.acquire(i32 53, i32 -1)
  tail call void @llvm.aie2p.acquire(i32 50, i32 -1)
  tail call void @autosr_conv3x3_relu_i8(ptr nonnull @__aiecc_canon_1, ptr nonnull @__aiecc_canon_4, ptr nonnull @__aiecc_canon_3)
  tail call void @llvm.aie2p.release(i32 52, i32 1)
  tail call void @llvm.aie2p.release(i32 51, i32 1)
  tail call void @llvm.aie2p.acquire(i32 53, i32 -1)
  tail call void @llvm.aie2p.acquire(i32 50, i32 -1)
  tail call void @autosr_conv3x3_relu_i8(ptr nonnull @__aiecc_canon_0, ptr nonnull @__aiecc_canon_4, ptr nonnull @__aiecc_canon_2)
  tail call void @llvm.aie2p.release(i32 52, i32 1)
  tail call void @llvm.aie2p.release(i32 51, i32 1)
  tail call void @llvm.aie2p.acquire(i32 53, i32 -1)
  tail call void @llvm.aie2p.acquire(i32 50, i32 -1)
  tail call void @autosr_conv3x3_relu_i8(ptr nonnull @__aiecc_canon_1, ptr nonnull @__aiecc_canon_4, ptr nonnull @__aiecc_canon_3)
  tail call void @llvm.aie2p.release(i32 52, i32 1)
  tail call void @llvm.aie2p.release(i32 51, i32 1)
  tail call void @llvm.aie2p.acquire(i32 53, i32 -1)
  tail call void @llvm.aie2p.acquire(i32 50, i32 -1)
  tail call void @autosr_conv3x3_relu_i8(ptr nonnull @__aiecc_canon_0, ptr nonnull @__aiecc_canon_4, ptr nonnull @__aiecc_canon_2)
  tail call void @llvm.aie2p.release(i32 52, i32 1)
  tail call void @llvm.aie2p.release(i32 51, i32 1)
  tail call void @llvm.aie2p.acquire(i32 53, i32 -1)
  tail call void @llvm.aie2p.acquire(i32 50, i32 -1)
  tail call void @autosr_conv3x3_relu_i8(ptr nonnull @__aiecc_canon_1, ptr nonnull @__aiecc_canon_4, ptr nonnull @__aiecc_canon_3)
  tail call void @llvm.aie2p.release(i32 52, i32 1)
  tail call void @llvm.aie2p.release(i32 51, i32 1)
  tail call void @llvm.aie2p.acquire(i32 53, i32 -1)
  tail call void @llvm.aie2p.acquire(i32 50, i32 -1)
  tail call void @autosr_conv3x3_relu_i8(ptr nonnull @__aiecc_canon_0, ptr nonnull @__aiecc_canon_4, ptr nonnull @__aiecc_canon_2)
  tail call void @llvm.aie2p.release(i32 52, i32 1)
  tail call void @llvm.aie2p.release(i32 51, i32 1)
  tail call void @llvm.aie2p.acquire(i32 53, i32 -1)
  tail call void @llvm.aie2p.acquire(i32 50, i32 -1)
  tail call void @autosr_conv3x3_relu_i8(ptr nonnull @__aiecc_canon_1, ptr nonnull @__aiecc_canon_4, ptr nonnull @__aiecc_canon_3)
  tail call void @llvm.aie2p.release(i32 52, i32 1)
  tail call void @llvm.aie2p.release(i32 51, i32 1)
  tail call void @llvm.aie2p.acquire(i32 53, i32 -1)
  tail call void @llvm.aie2p.acquire(i32 50, i32 -1)
  tail call void @autosr_conv3x3_relu_i8(ptr nonnull @__aiecc_canon_0, ptr nonnull @__aiecc_canon_4, ptr nonnull @__aiecc_canon_2)
  tail call void @llvm.aie2p.release(i32 52, i32 1)
  tail call void @llvm.aie2p.release(i32 51, i32 1)
  tail call void @llvm.aie2p.release(i32 48, i32 1)
  br label %1
}

attributes #0 = { mustprogress nocallback nofree nosync nounwind willreturn }
attributes #1 = { noreturn }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
