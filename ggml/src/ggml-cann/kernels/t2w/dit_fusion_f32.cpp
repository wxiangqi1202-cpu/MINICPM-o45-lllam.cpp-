#include "kernel_operator.h"

namespace {
constexpr uint32_t kChannels = 512;
constexpr uint32_t kTime = 50;
constexpr uint32_t kBatch = 2;
constexpr uint32_t kTasks = kTime * kBatch;

class T2wModulateF32Kernel {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR scale, GM_ADDR shift, GM_ADDR output,
                                uint32_t scaleBatchStride, uint32_t shiftBatchStride) {
        scaleBatchStride_ = scaleBatchStride;
        shiftBatchStride_ = shiftBatchStride;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), kChannels * kTasks);
        scale_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale), scaleBatchStride_ + kChannels);
        shift_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(shift), shiftBatchStride_ + kChannels);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), kChannels * kTasks);
        pipe_.InitBuffer(inputQueue_, 1, kChannels * sizeof(float));
        pipe_.InitBuffer(scaleQueue_, 1, kChannels * sizeof(float));
        pipe_.InitBuffer(shiftQueue_, 1, kChannels * sizeof(float));
        pipe_.InitBuffer(outputQueue_, 1, kChannels * sizeof(float));
    }

    __aicore__ inline void Process() {
        for (uint32_t task = AscendC::GetBlockIdx(); task < kTasks; task += AscendC::GetBlockNum()) {
            const uint32_t batch = task / kTime;
            auto inputLocal = inputQueue_.AllocTensor<float>();
            auto scaleLocal = scaleQueue_.AllocTensor<float>();
            auto shiftLocal = shiftQueue_.AllocTensor<float>();
            AscendC::DataCopy(inputLocal, input_[task * kChannels], kChannels);
            AscendC::DataCopy(scaleLocal, scale_[batch * scaleBatchStride_], kChannels);
            AscendC::DataCopy(shiftLocal, shift_[batch * shiftBatchStride_], kChannels);
            inputQueue_.EnQue(inputLocal);
            scaleQueue_.EnQue(scaleLocal);
            shiftQueue_.EnQue(shiftLocal);
            inputLocal = inputQueue_.DeQue<float>();
            scaleLocal = scaleQueue_.DeQue<float>();
            shiftLocal = shiftQueue_.DeQue<float>();
            auto outputLocal = outputQueue_.AllocTensor<float>();
            AscendC::Mul(outputLocal, inputLocal, scaleLocal, kChannels);
            AscendC::Add(outputLocal, outputLocal, inputLocal, kChannels);
            AscendC::Add(outputLocal, outputLocal, shiftLocal, kChannels);
            outputQueue_.EnQue(outputLocal);
            inputQueue_.FreeTensor(inputLocal);
            scaleQueue_.FreeTensor(scaleLocal);
            shiftQueue_.FreeTensor(shiftLocal);
            outputLocal = outputQueue_.DeQue<float>();
            AscendC::DataCopy(output_[task * kChannels], outputLocal, kChannels);
            outputQueue_.FreeTensor(outputLocal);
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> scaleQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> shiftQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue_;
    AscendC::GlobalTensor<float> input_;
    AscendC::GlobalTensor<float> scale_;
    AscendC::GlobalTensor<float> shift_;
    AscendC::GlobalTensor<float> output_;
    uint32_t scaleBatchStride_;
    uint32_t shiftBatchStride_;
};

class T2wGateResidualF32Kernel {
public:
    __aicore__ inline void Init(GM_ADDR branch, GM_ADDR gate, GM_ADDR residual, GM_ADDR output,
                                uint32_t gateBatchStride) {
        gateBatchStride_ = gateBatchStride;
        branch_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(branch), kChannels * kTasks);
        gate_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gate), gateBatchStride_ + kChannels);
        residual_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(residual), kChannels * kTasks);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), kChannels * kTasks);
        pipe_.InitBuffer(branchQueue_, 1, kChannels * sizeof(float));
        pipe_.InitBuffer(gateQueue_, 1, kChannels * sizeof(float));
        pipe_.InitBuffer(residualQueue_, 1, kChannels * sizeof(float));
        pipe_.InitBuffer(outputQueue_, 1, kChannels * sizeof(float));
    }

    __aicore__ inline void Process() {
        for (uint32_t task = AscendC::GetBlockIdx(); task < kTasks; task += AscendC::GetBlockNum()) {
            const uint32_t batch = task / kTime;
            auto branchLocal = branchQueue_.AllocTensor<float>();
            auto gateLocal = gateQueue_.AllocTensor<float>();
            auto residualLocal = residualQueue_.AllocTensor<float>();
            AscendC::DataCopy(branchLocal, branch_[task * kChannels], kChannels);
            AscendC::DataCopy(gateLocal, gate_[batch * gateBatchStride_], kChannels);
            AscendC::DataCopy(residualLocal, residual_[task * kChannels], kChannels);
            branchQueue_.EnQue(branchLocal);
            gateQueue_.EnQue(gateLocal);
            residualQueue_.EnQue(residualLocal);
            branchLocal = branchQueue_.DeQue<float>();
            gateLocal = gateQueue_.DeQue<float>();
            residualLocal = residualQueue_.DeQue<float>();
            auto outputLocal = outputQueue_.AllocTensor<float>();
            AscendC::Mul(outputLocal, branchLocal, gateLocal, kChannels);
            AscendC::Add(outputLocal, outputLocal, residualLocal, kChannels);
            outputQueue_.EnQue(outputLocal);
            branchQueue_.FreeTensor(branchLocal);
            gateQueue_.FreeTensor(gateLocal);
            residualQueue_.FreeTensor(residualLocal);
            outputLocal = outputQueue_.DeQue<float>();
            AscendC::DataCopy(output_[task * kChannels], outputLocal, kChannels);
            outputQueue_.FreeTensor(outputLocal);
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> branchQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> gateQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> residualQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue_;
    AscendC::GlobalTensor<float> branch_;
    AscendC::GlobalTensor<float> gate_;
    AscendC::GlobalTensor<float> residual_;
    AscendC::GlobalTensor<float> output_;
    uint32_t gateBatchStride_;
};
}

extern "C" __global__ __aicore__ void t2w_modulate_f32(GM_ADDR input, GM_ADDR scale, GM_ADDR shift, GM_ADDR output,
                                                          uint32_t scaleBatchStride, uint32_t shiftBatchStride) {
    T2wModulateF32Kernel kernel;
    kernel.Init(input, scale, shift, output, scaleBatchStride, shiftBatchStride);
    kernel.Process();
}

extern "C" __global__ __aicore__ void t2w_gate_residual_f32(GM_ADDR branch, GM_ADDR gate, GM_ADDR residual,
                                                              GM_ADDR output, uint32_t gateBatchStride) {
    T2wGateResidualF32Kernel kernel;
    kernel.Init(branch, gate, residual, output, gateBatchStride);
    kernel.Process();
}
