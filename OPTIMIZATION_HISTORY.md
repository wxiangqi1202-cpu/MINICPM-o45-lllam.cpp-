# MiniCPM-o 4.5 昇腾优化过程与性能总结

## 1. 文档范围

本文梳理 MiniCPM-o 4.5 在 Ascend 910B2 上的 TTS、VPM、Token2Wav（T2W）优化过程，覆盖两条真实 Git 历史：

- `legacy/minicpm-llama`：2026-08-01 至 08-20 的第一轮模块级优化，最终提交 `052897e`。
- `optimize/rtf-performance`：基于官方 `bench/huawei@b06198f` 的 19 个线性提交，最终提交 `6c00aa7`，与 `final-packagev8/llama.cpp-omni.zip` 源码逐文件一致。

两条历史没有共同 Git 祖先。第一轮成果在第二轮提交 `b064a8c` 中迁移到官方基线，不能通过伪造 merge 或 graft 串接。本仓库因此保留独立 legacy 分支，并在主线保持官方上游的真实祖先关系。

## 2. 最终版本与性能口径

- 最终源码：`6c00aa7a5dd8373ed1a5977c5fc0886f432c19ad`。
- 源码树：`d7afbbb64997bf88a5e3ab0e699d8c2ef3c3f745`。
- v8 源码包 SHA-256：`bf4a19a5a7f93afd8753bbe52272425b57a0559332e0cedb98956adace8a16d2`。
- v8 干净复现：Core pooled RTF `0.3768`，Full RTF `0.4453`，SPEAK→WAV `595.2 ms`。
- 同配置三轮 Core RTF：`0.3768–0.3855`。
- 历史优化 A/B 最优中位数：Core RTF `0.3595`，Full RTF `0.4098`，T2W stage RTF `0.0825`。

历史最佳 A/B 与最终干净复现来自不同运行批次。v8 性能与历史结果处于同一档位，但不能把 `0.3595` 当作每次干净复现都应达到的固定值。

## 3. TTS 优化过程

- 优化动作：`181f45b` 将 `head_code` 的 `6562×768` 矩阵计算从 CPU 移到 CANN，并调整 TTS 设备位置与上下文；量化结果：单 token 从 `10.36 ms` 降至 `0.17 ms`，约 61 倍加速；TTS 单 token 从 `20.2 ms` 降至 `8.9 ms`，26 token 从 `506 ms` 降至 `315 ms`。
- 优化动作：`b50cabc` 将图捕获期间的同步 H2D 改为 `aclrtMemcpyAsync`，并预热常用 batch 图；量化结果：TTS 单 token 从 `9.3 ms` 降至 `3.8–4.9 ms`，最高下降约 58%；`audio_gen` 从 `250 ms` 降至 `99–143 ms`。
- 优化动作：`9fa8dce` 恢复生产环境 ACL Graph，并将 6562 token 全排序改为 Top-25 局部排序；量化结果：TTS chunk 从 `245–277 ms` 降至 `104–114 ms`，热态约 `90 ms`。
- 优化动作：`cfec446` 增加模型级 `no_logits`，跳过未使用的 158626 维 LM Head；量化结果：图节点从 665 减至 544，chunk 从 `104–114 ms` 进一步降至 `83–85 ms`。
- 优化动作：`f8ca111`、`837c352` 将 TTS 固定到 CANN1 并调整 `n_ctx`，避免跨后端 ACL Graph capture 冲突；量化结果：主要收益为稳定性，没有独立性能数字。
- 优化动作：第一轮合并 NPU 放置、ACL Graph、局部采样和跳过 LM Head；量化结果：阶段汇总从 `310 ms` 降至 `102 ms`，下降约 67%，后续热态复测均值为 `81.29 ms`。
- 优化动作：v8 保留 TTS head 预构建 GGML graph、CANN1 放置和线程 `processing` 状态；量化结果：v8 干净复现以 stage RTF `0.0844` 记录 TTS，包内没有与第一轮 `81–102 ms` 完全同口径的独立毫秒结果。

## 4. VPM 优化过程

- 优化动作：`d0a6873` 将手工 `KQ→Softmax→KQV` 替换为 `ggml_flash_attn_ext`，K/V 转 F16，head dimension 从 72 补齐至 80；量化结果：forward 从 `232 ms` 降至 `203 ms`，下降 12.5%，并消除约 1.7 GB 中间张量。
- 优化动作：`a4653aa` 为 VPM 启用 CANN ACL Graph；量化结果：`graph_compute` 从 `160 ms` 降至 `41 ms`，下降 74%；总耗时从 `232 ms` 降至 `134 ms`，下降 42%。
- 优化动作：`ec674b9` 将 Graph 作用域限定为 VPM 后端；量化结果：解决 LLM/TTS 流 capture memcpy 崩溃，无独立性能数字。
- 优化动作：`f769aa1` 缓存二维 sin/cos position embedding，并使用 4 个任务并行 bicubic resize；量化结果：均值从 `207.04 ms` 降至 `67.67 ms`，下降 67.3%、约 3.06 倍加速，embedding bit-exact。
- 优化动作：尝试并行 normalization；量化结果：耗时回退至 `100.24 ms`，未进入最终代码。
- 优化动作：`f252526`/`dac9a21` 在 CANN 后端融合 affine LayerNorm；量化结果：Core RTF 从 `0.5044` 降至 `0.4513`，改善 10.53%；每帧 kernel 从 1522 降至 1290。
- 优化动作：`ca81702` 增加最多 8 种 shape 的设备侧 position embedding 缓存，避免每帧约 16 MiB 同步 H2D；量化结果：VPM Encode RTF 从 `0.0864` 降至 `0.0654`，Core RTF 从 `0.4208` 降至 `0.4133`；L0 wall time 从 `79.667 ms` 降至 `44.176 ms`。
- 优化动作：`2140570` 曾尝试在编码前执行 VPM 1-in-3 帧准入；量化结果：最终 `6c00aa7` 恢复逐帧编码，该实验不计入最终收益。
- 优化动作：v8 最终保留 Flash Attention、并行 resize 和设备缓存；量化结果：same-process VPM 从 `81.989 ms` 降至 `59.397 ms`，与第一轮约 `43–63 ms` 的热态结果基本一致。

## 5. Token2Wav 优化过程

- 优化动作：`ef0f4fe` 增加算子级 profiling；量化结果：定位 `MUL_MAT` 约 `0.41 ms×378=155 ms`，占稳态 T2W 约 67%，并定位 RMSNorm 首次 JIT 约 `1270 ms`。
- 优化动作：`f2c1063` 持久化 STFT/正弦常量并删除冗余同步与 cache 导出；量化结果：T2W 从 `272 ms` 降至 `261 ms`，改善约 4%。其中 vocoder 常量持久化因跨 session 异常音频被 `456dca7` 回退。
- 优化动作：`ad6d500` 使用 CANN Muls+Adds 实现带 bias 的 `ggml_scale_bias`，消除 Snake activation 每轮 54 次 CPU fallback；量化结果：VOC 从 `114 ms` 降至 `103 ms`，改善约 10%。
- 优化动作：`7ba48eb` 为 T2W 启用 ACL Graph；量化结果：T2M 从 `148 ms` 降至 `110 ms`，改善 26%；总耗时从 `272 ms` 降至 `231 ms`，RTF 从 `0.27` 降至 `0.23`。
- 优化动作：尝试将 ODE steps 从 5 减至 3；量化结果：与 prompt cache shape 不兼容，无法正常输出音频，未采用。
- 优化动作：`3bf8a23` 使用 `aclnnConvolution` 原生 Conv2D 替代 HiFi-GAN2 的 Im2col 长链；量化结果：vocoder 从 `120.96 ms` 降至 `15.48 ms`，约 7.81 倍加速；T2W 从 `244.66 ms` 降至 `134.23 ms`，下降 45.14%；相关系数 `0.999996`、SNR `51.42 dB`。
- 优化动作：`9c4a0d4`、`44fe8e8`、`2a4d413`、`92d57ce`、`8ba9fe8` 依次减少 layout copy，引入 910B2 AscendC causal-im2col，融合 DiT 边界并优化 gather/view 匹配；量化结果：这些提交构成后续收益基础，但没有全部保存严格隔离的单提交 A/B 数字。
- 优化动作：`03d26eb` 在加载期预捕获稳态 vocoder shape；量化结果：T2W stage RTF 从 `0.1014` 降至 `0.0869`，Core RTF 从 `0.4716` 降至 `0.4382`，首个稳态帧从 `129.5 ms` 降至 `86.6 ms`，慢帧从 `100/100` 降至 `0/100`。
- 优化动作：`2140570` 使用原生 attention cache 布局，减少 permute/copy；量化结果：standalone P50 从 `86.559 ms` 降至 `80.776 ms`，改善 6.68%；T2W RTF 从 `0.0878` 降至 `0.0830`。
- 优化动作：`1c90830` 仅对稳态 T2W 尾部选择性启用 CANN Graph，动态和 final tail 回退 eager；量化结果：T2W RTF 从 `0.0915` 降至 `0.0825`，Core RTF 从 `0.3685` 降至 `0.3595`，Full RTF 从 `0.4203` 降至 `0.4098`。
- 优化动作：尝试无条件启用完整 T2W Graph；量化结果：Full RTF 从 `0.4203` 回退至 `0.4322`，尾延迟从 `175 ms` 增至 `352 ms`，因此改为选择性 Graph。

## 6. 最终代码中的关键位置

- TTS 与流水线：`tools/omni/omni.cpp`、`tools/omni/omni.h`。
- VPM：`tools/omni/vision.cpp`。
- T2W：`tools/omni/token2wav/token2wav-impl.cpp`、`token2wav-profile.h`。
- CANN 与 AscendC：`ggml/src/ggml-cann/ggml-cann.cpp`、`aclnn_ops.cpp`、`kernels/t2w/`。
- 性能证据：`evidence_db/`。
- 正式评测口径：`evaluation/README.md`。
- 编排与有效性校验：`tools/omni/perf/`。

## 7. 总结

第一轮采用“消除 CPU fallback → 启用 ACL Graph → 重写热点 NPU 算子”的路线，建立 TTS、VPM、T2W 的主要加速基础。第二轮在官方基线上进一步减少 H2D、布局转换和小 kernel，加入设备缓存、原生 attention cache、AscendC 特化与选择性 Graph，并保留逐提交性能证据。

从第二轮起始记录到历史最佳 A/B，Core RTF 从 `0.5044` 降至 `0.3595`，累计改善约 28.7%；该结果同时包含 VPM、T2W、LLM 融合和调度收益，不能全部归因于单一模块。最终 v8 干净复现 Core RTF `0.3768`，与历史优化结果处于同一性能区间，并通过正式有效性门槛。
