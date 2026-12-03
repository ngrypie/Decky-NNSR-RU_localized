module {
  aie.device(npu2) {
    %logical_core = aie.logical_tile<CoreTile>(?, ?)
    %logical_shim_noc = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_shim_noc_0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_shim_noc_1 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in_col0(%logical_shim_noc, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<4096xi8>>  
    aie.objectfifo @w_col0(%logical_shim_noc_0, {%logical_core}, 1 : i32) : !aie.objectfifo<memref<2304xi8>>  
    aie.objectfifo @out_col0(%logical_core, {%logical_shim_noc_1}, 2 : i32) : !aie.objectfifo<memref<4096xi8>>  
    func.func private @autosr_conv3x3_relu_i8(memref<4096xi8>, memref<2304xi8>, memref<4096xi8>) attributes {link_with = "/mnt/d/Bazzite-NPU/deployment/compile_xdna2/artifacts/autosr_conv3x3_relu_i8.o"}
    %0 = aie.core(%logical_core) {
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        %1 = aie.objectfifo.acquire @w_col0(Consume, 1) : memref<2304xi8>
        %c0 = arith.constant 0 : index
        %c8 = arith.constant 8 : index
        %c1 = arith.constant 1 : index
        scf.for %arg0 = %c0 to %c8 step %c1 {
          %2 = aie.objectfifo.acquire @in_col0(Consume, 1) : memref<4096xi8>
          %3 = aie.objectfifo.acquire @out_col0(Produce, 1) : memref<4096xi8>
          func.call @autosr_conv3x3_relu_i8(%2, %1, %3) : (memref<4096xi8>, memref<2304xi8>, memref<4096xi8>) -> ()
          aie.objectfifo.release @in_col0(Consume, 1)
          aie.objectfifo.release @out_col0(Produce, 1)
        }
        aie.objectfifo.release @w_col0(Consume, 1)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<32768xi8>, %arg1: memref<2304xi8>, %arg2: memref<32768xi8>) {
      %1 = aiex.dma_configure_task_for @w_col0 {
        aie.dma_bd(%arg1 : memref<2304xi8> offset = 0 len = 2304 sizes = [1, 1, 1, 2304] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%1)
      %2 = aiex.dma_configure_task_for @in_col0 {
        aie.dma_bd(%arg0 : memref<32768xi8> offset = 0 len = 32768 sizes = [1, 1, 1, 32768] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%2)
      %3 = aiex.dma_configure_task_for @out_col0 {
        aie.dma_bd(%arg2 : memref<32768xi8> offset = 0 len = 32768 sizes = [1, 1, 1, 32768] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%3)
      aiex.dma_await_task(%3)
      aiex.dma_free_task(%1)
      aiex.dma_free_task(%2)
      aiex.dma_free_task(%3)
    }
  }
}
