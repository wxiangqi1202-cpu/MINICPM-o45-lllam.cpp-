#include "kernel_operator.h"

namespace {
constexpr uint32_t kInputTime = 52;
constexpr uint32_t kOutputTime = 50;
constexpr uint32_t kChannels = 512;
constexpr uint32_t kKernel = 3;
constexpr uint32_t kBatch = 2;
constexpr uint32_t kAlignedKernel = 8;
constexpr uint32_t kChannelTile = 8;
constexpr uint32_t kTasks = kBatch * kOutputTime;

class T2wIm2colF32Kernel {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output) {
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), kInputTime * kChannels * kBatch);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), kKernel * kChannels * kOutputTime * kBatch);
        pipe_.InitBuffer(inputQueue_, 1, kChannelTile * kAlignedKernel * sizeof(float));
        pipe_.InitBuffer(outputQueue_, 1, kChannelTile * kKernel * sizeof(float));
    }

    __aicore__ inline void Process() {
        const uint32_t block = AscendC::GetBlockIdx();
        const uint32_t blocks = AscendC::GetBlockNum();
        for (uint32_t task = block; task < kTasks; task += blocks) {
            const uint32_t batch = task / kOutputTime;
            const uint32_t time = task - batch * kOutputTime;
            CopyTask(batch, time);
        }
    }

private:
    __aicore__ inline void CopyTask(uint32_t batch, uint32_t time) {
        const uint32_t inputBase = batch * kInputTime * kChannels + time;
        const uint32_t outputBase = batch * kOutputTime * kKernel * kChannels + time * kKernel * kChannels;
        AscendC::DataCopyExtParams inputParams = {1, kKernel * sizeof(float), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padParams = {false, 0, kAlignedKernel - kKernel, 0};
        for (uint32_t channelBase = 0; channelBase < kChannels; channelBase += kChannelTile) {
            AscendC::LocalTensor<float> inputLocal = inputQueue_.AllocTensor<float>();
            for (uint32_t channel = 0; channel < kChannelTile; ++channel) {
                AscendC::DataCopyPad<float>(inputLocal[channel * kAlignedKernel],
                    input_[inputBase + (channelBase + channel) * kInputTime], inputParams, padParams);
            }
            inputQueue_.EnQue(inputLocal);
            inputLocal = inputQueue_.DeQue<float>();

            AscendC::LocalTensor<float> outputLocal = outputQueue_.AllocTensor<float>();
            for (uint32_t channel = 0; channel < kChannelTile; ++channel) {
                for (uint32_t kernel = 0; kernel < kKernel; ++kernel) {
                    outputLocal.SetValue(channel * kKernel + kernel,
                                         inputLocal.GetValue(channel * kAlignedKernel + kernel));
                }
            }
            outputQueue_.EnQue(outputLocal);
            inputQueue_.FreeTensor(inputLocal);
            outputLocal = outputQueue_.DeQue<float>();
            AscendC::DataCopy<float>(output_[outputBase + channelBase * kKernel], outputLocal,
                                     kChannelTile * kKernel);
            outputQueue_.FreeTensor(outputLocal);
        }
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue_;
    AscendC::GlobalTensor<float> input_;
    AscendC::GlobalTensor<float> output_;
};
}

extern "C" __global__ __aicore__ void t2w_im2col_f32(GM_ADDR input, GM_ADDR output) {
    T2wIm2colF32Kernel kernel;
    kernel.Init(input, output);
    kernel.Process();
}
