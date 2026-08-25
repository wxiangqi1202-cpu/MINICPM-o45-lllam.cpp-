if(NOT SOC_VERSION STREQUAL "ascend910b2")
    message(FATAL_ERROR "Token2Wav AscendC kernels require SOC_TYPE=Ascend910B2")
endif()

set(ASCEND_CANN_PACKAGE_PATH "${CANN_INSTALL_DIR}")
set(RUN_MODE "npu")

if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    include("${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
else()
    message(FATAL_ERROR "AscendC CMake modules are unavailable under ${ASCEND_CANN_PACKAGE_PATH}")
endif()

ascendc_library(ggml_cann_t2w_kernels STATIC
    im2col_f32.cpp
    dit_fusion_f32.cpp
)
