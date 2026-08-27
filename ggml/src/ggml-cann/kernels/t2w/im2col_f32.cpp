#include "kernel_operator.h"

namespace {
constexpr uint32_t kInputTime = 52;
constexpr uint32_t kOutputTime = 50;
constexpr uint32_t kChannels = 512;
constexpr uint32_t kKernel = 3;
constexpr uint32_t kBatch = 2;
constexpr uint32_t kAlignedKernel = 8;
constexpr uint32_t kScalarChannelTile = 8;
constexpr uint32_t kMaxGatherChannelTile = 64;
constexpr uint32_t kCopyChannelsPerCall = 32;
constexpr uint32_t kGatherChannelsPerCall = 16;
constexpr uint32_t kGatherOutputPadding = 16;
constexpr uint32_t kTasks = kBatch * kOutputTime;
constexpr uint32_t kGatherMaskPattern = 0x07070707U;

class T2wIm2colF32ScalarKernel {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output) {
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), kInputTime * kChannels * kBatch);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), kKernel * kChannels * kOutputTime * kBatch);
        pipe_.InitBuffer(inputQueue_, 1, kScalarChannelTile * kAlignedKernel * sizeof(float));
        pipe_.InitBuffer(outputQueue_, 1, kScalarChannelTile * kKernel * sizeof(float));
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
        for (uint32_t channelBase = 0; channelBase < kChannels; channelBase += kScalarChannelTile) {
            AscendC::LocalTensor<float> inputLocal = inputQueue_.AllocTensor<float>();
            for (uint32_t channel = 0; channel < kScalarChannelTile; ++channel) {
                AscendC::DataCopyPad<float>(inputLocal[channel * kAlignedKernel],
                    input_[inputBase + (channelBase + channel) * kInputTime], inputParams, padParams);
            }
            inputQueue_.EnQue(inputLocal);
            inputLocal = inputQueue_.DeQue<float>();

            AscendC::LocalTensor<float> outputLocal = outputQueue_.AllocTensor<float>();
            for (uint32_t channel = 0; channel < kScalarChannelTile; ++channel) {
                for (uint32_t kernel = 0; kernel < kKernel; ++kernel) {
                    outputLocal.SetValue(channel * kKernel + kernel,
                                         inputLocal.GetValue(channel * kAlignedKernel + kernel));
                }
            }
            outputQueue_.EnQue(outputLocal);
            inputQueue_.FreeTensor(inputLocal);
            outputLocal = outputQueue_.DeQue<float>();
            AscendC::DataCopy<float>(output_[outputBase + channelBase * kKernel], outputLocal,
                                     kScalarChannelTile * kKernel);
            outputQueue_.FreeTensor(outputLocal);
        }
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue_;
    AscendC::GlobalTensor<float> input_;
    AscendC::GlobalTensor<float> output_;
};

class T2wIm2colF32GatherKernel {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, uint32_t channelTile) {
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), kInputTime * kChannels * kBatch);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), kKernel * kChannels * kOutputTime * kBatch);
        channelTile_ = channelTile;
        pipe_.InitBuffer(inputQueue_, 2, kMaxGatherChannelTile * kAlignedKernel * sizeof(float));
        pipe_.InitBuffer(outputQueue_, 2,
                         (kMaxGatherChannelTile * kKernel + kGatherOutputPadding) * sizeof(float));
        pipe_.InitBuffer(maskBuffer_, 32);
        AscendC::LocalTensor<uint32_t> maskLocal = maskBuffer_.Get<uint32_t>();
        AscendC::Duplicate<uint32_t>(maskLocal, kGatherMaskPattern, 8);
    }

    __aicore__ inline void Process() {
        const uint32_t block = AscendC::GetBlockIdx();
        const uint32_t blocks = AscendC::GetBlockNum();
        for (uint32_t task = block; task < kTasks; task += blocks) {
            const uint32_t batch = task / kOutputTime;
            const uint32_t time = task - batch * kOutputTime;
            ProcessTask(batch, time);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t inputBase, uint32_t channelBase) {
        AscendC::LocalTensor<float> inputLocal = inputQueue_.AllocTensor<float>();
        AscendC::DataCopyPadExtParams<float> padParams = {true, 0, kAlignedKernel - kKernel, 0};
        for (uint32_t channel = 0; channel < channelTile_; channel += kCopyChannelsPerCall) {
            const uint32_t channels = channelTile_ - channel < kCopyChannelsPerCall ?
                channelTile_ - channel : kCopyChannelsPerCall;
            AscendC::DataCopyExtParams inputParams = {
                static_cast<uint16_t>(channels), kKernel * sizeof(float),
                (kInputTime - kKernel) * sizeof(float), 0, 0};
            AscendC::DataCopyPad<float>(inputLocal[channel * kAlignedKernel],
                input_[inputBase + (channelBase + channel) * kInputTime], inputParams, padParams);
        }
        inputQueue_.EnQue(inputLocal);
    }

    __aicore__ inline void Compute() {
        AscendC::LocalTensor<float> inputLocal = inputQueue_.DeQue<float>();
        AscendC::LocalTensor<float> outputLocal = outputQueue_.AllocTensor<float>();
        AscendC::LocalTensor<uint32_t> maskLocal = maskBuffer_.Get<uint32_t>();
        for (uint32_t channel = 0; channel < channelTile_; channel += kGatherChannelsPerCall) {
            const uint32_t channels = channelTile_ - channel < kGatherChannelsPerCall ?
                channelTile_ - channel : kGatherChannelsPerCall;
            uint64_t gatheredCount = 0;
            AscendC::GatherMask(outputLocal[channel * kKernel], inputLocal[channel * kAlignedKernel], maskLocal, true,
                                channels * kAlignedKernel,
                                {1, static_cast<uint16_t>(channels / kScalarChannelTile), 8, 0}, gatheredCount);
        }
        outputQueue_.EnQue(outputLocal);
        inputQueue_.FreeTensor(inputLocal);
    }

    __aicore__ inline void CopyOut(uint32_t outputBase, uint32_t channelBase) {
        AscendC::LocalTensor<float> outputLocal = outputQueue_.DeQue<float>();
        AscendC::DataCopyExtParams outputParams = {
            1, static_cast<uint32_t>(channelTile_ * kKernel * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad<float>(output_[outputBase + channelBase * kKernel], outputLocal, outputParams);
        outputQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline void ProcessTask(uint32_t batch, uint32_t time) {
        const uint32_t inputBase = batch * kInputTime * kChannels + time;
        const uint32_t outputBase = batch * kOutputTime * kKernel * kChannels + time * kKernel * kChannels;
        const uint32_t tileCount = kChannels / channelTile_;
        CopyIn(inputBase, 0);
        for (uint32_t tile = 0; tile < tileCount; ++tile) {
            if (tile + 1 < tileCount) {
                CopyIn(inputBase, (tile + 1) * channelTile_);
            }
            Compute();
            CopyOut(outputBase, tile * channelTile_);
        }
    }

    uint32_t channelTile_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outputQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuffer_;
    AscendC::GlobalTensor<float> input_;
    AscendC::GlobalTensor<float> output_;
};
}

extern "C" __global__ __aicore__ void t2w_im2col_f32(GM_ADDR input, GM_ADDR output) {
    T2wIm2colF32ScalarKernel kernel;
    kernel.Init(input, output);
    kernel.Process();
}

extern "C" __global__ __aicore__ void t2w_im2col_gather_f32(GM_ADDR input, GM_ADDR output, uint32_t channelTile) {
    T2wIm2colF32GatherKernel kernel;
    kernel.Init(input, output, channelTile);
    kernel.Process();
}
