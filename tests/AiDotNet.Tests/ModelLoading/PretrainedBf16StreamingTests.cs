using System;
using System.Collections.Generic;
using System.IO;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.Deployment.Configuration;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelLoading;

/// <summary>
/// A pretrained checkpoint loaded through a model builder (outside <c>AiModelBuilder</c>) can be put into a bf16
/// streaming store for inference: a bf16 checkpoint then needs half its fp32 size, with no loss. Before, a network
/// built this way had no public way to stream, and a bf16 store on the CPU engine threw on the first forward
/// (FusedLinear read the bias through the write-intent accessor). The weights here are exact in bf16, so the
/// streamed logits equal the resident ones.
/// </summary>
[Collection("WeightStreaming-Singleton")]
public sealed class PretrainedBf16StreamingTests : IDisposable
{
    public PretrainedBf16StreamingTests() => NeuralNetworkBase<double>.ResetWeightStreamingForTests();
    public void Dispose() => NeuralNetworkBase<double>.ResetWeightStreamingForTests();

    private static double[] Fill(int n, int seed)
    {
        var a = new double[n];
        for (int i = 0; i < n; i++) a[i] = (((i + seed) % 7) - 3) / 64.0;   // exact in bf16
        return a;
    }

    private sealed class InMemorySource : INamedTensorSource
    {
        private readonly Dictionary<string, double[]> _tensors;
        public InMemorySource(Dictionary<string, double[]> tensors) => _tensors = tensors;
        public IReadOnlyCollection<string> TensorNames => _tensors.Keys;
        public double[] ReadAsDouble(string name) => _tensors[name];
        public void Remove(string name) => _tensors.Remove(name);
    }

    /// <summary>Records, at the first read of each block's weights, how many tensors the store already holds.</summary>
    private sealed class ObservingSource : INamedTensorSource
    {
        private readonly InMemorySource _inner;
        public readonly Dictionary<int, int> RegisteredAtFirstRead = new();
        public ObservingSource(Dictionary<string, double[]> t) => _inner = new InMemorySource(t);
        public IReadOnlyCollection<string> TensorNames => _inner.TensorNames;
        public double[] ReadAsDouble(string name)
        {
            var m = System.Text.RegularExpressions.Regex.Match(name, @"^model\.layers\.(\d+)\.");
            if (m.Success && !RegisteredAtFirstRead.ContainsKey(int.Parse(m.Groups[1].Value)))
                RegisteredAtFirstRead[int.Parse(m.Groups[1].Value)] = WeightRegistry.GetStreamingReport().RegisteredEntryCount;
            return _inner.ReadAsDouble(name);
        }
        public void Remove(string name) => _inner.Remove(name);
    }

    private static (HuggingFaceConfig Config, Dictionary<string, double[]> Weights) Checkpoint(int layers)
    {
        var config = HuggingFaceConfig.Parse(@"{ ""architectures"": [""MixtralForCausalLM""],
            ""model_type"": ""mixtral"", ""hidden_size"": 8, ""intermediate_size"": 16,
            ""num_hidden_layers"": " + layers + @", ""num_attention_heads"": 2, ""num_key_value_heads"": 2,
            ""vocab_size"": 6, ""num_local_experts"": 4, ""num_experts_per_tok"": 2,
            ""tie_word_embeddings"": false }");
        int h = 8, ffn = 16, vocab = 6, heads = 2, headDim = 4, E = 4;
        var t = new Dictionary<string, double[]>
        {
            ["model.embed_tokens.weight"] = Fill(vocab * h, 50),
            ["model.norm.weight"] = Fill(h, 90),
            ["lm_head.weight"] = Fill(vocab * h, 91),
        };
        for (int l = 0; l < layers; l++)
        {
            string p = $"model.layers.{l}.";
            t[p + "input_layernorm.weight"] = Fill(h, 51 + l);
            t[p + "post_attention_layernorm.weight"] = Fill(h, 52 + l);
            t[p + "self_attn.q_proj.weight"] = Fill(heads * headDim * h, 53 + l);
            t[p + "self_attn.k_proj.weight"] = Fill(heads * headDim * h, 54 + l);
            t[p + "self_attn.v_proj.weight"] = Fill(heads * headDim * h, 55 + l);
            t[p + "self_attn.o_proj.weight"] = Fill(h * heads * headDim, 56 + l);
            t[p + "block_sparse_moe.gate.weight"] = Fill(E * h, 57 + l);
            for (int e = 0; e < E; e++)
            {
                string ep = p + $"block_sparse_moe.experts.{e}.";
                t[ep + "w1.weight"] = Fill(ffn * h, 60 + e + l);
                t[ep + "w3.weight"] = Fill(ffn * h, 70 + e + l);
                t[ep + "w2.weight"] = Fill(h * ffn, 80 + e + l);
            }
        }
        return (config, t);
    }

    /// <summary>Throws at the first read of one block's weights, after the blocks before it were stored.</summary>
    private sealed class FailingSource : INamedTensorSource
    {
        private readonly InMemorySource _inner;
        private readonly string _failAt;
        public FailingSource(Dictionary<string, double[]> t, int failingBlock)
        {
            _inner = new InMemorySource(t);
            _failAt = $"model.layers.{failingBlock}.";
        }
        public IReadOnlyCollection<string> TensorNames => _inner.TensorNames;
        public double[] ReadAsDouble(string name)
            => name.StartsWith(_failAt, StringComparison.Ordinal) ? throw new IOException("truncated shard") : _inner.ReadAsDouble(name);
        public void Remove(string name) => _inner.Remove(name);
    }

    /// <summary>
    /// The streaming store is process-global. A streamed load that fails partway leaves it as it was before the load:
    /// none of the blocks already loaded stays registered, and the options and the training/inference hint are the
    /// previous ones, so the process can
    /// configure the store again. Before, the store kept the abandoned network's blocks and its bf16 options, and the
    /// next Configure threw on the live handles.
    /// </summary>
    [Fact]
    public void A_streamed_load_that_fails_partway_leaves_the_store_as_it_was()
    {
        var before = WeightRegistry.CurrentOptions;
        bool? hintBefore = WeightRegistry.StreamingExecutionTraining;   // null (unknown) after the reset
        var (config, t) = Checkpoint(layers: 2);
        Assert.Throws<IOException>(() =>
            MoEModelBuilder<double>.BuildStreamed(config, new FailingSource(t, failingBlock: 1), StreamingStoreDtype.Bf16));

        Assert.Equal(0, WeightRegistry.GetStreamingReport().RegisteredEntryCount);
        Assert.Same(before, WeightRegistry.CurrentOptions);
        Assert.Equal(hintBefore, WeightRegistry.StreamingExecutionTraining);   // the load had set it
        WeightRegistry.Configure(new GpuOffloadOptions());   // threw "live registered handles" before
    }

    /// <summary>
    /// Loading straight into a bf16 store: a block's weights are encoded (and their full-precision storage released)
    /// before the next block is read, so the load never holds the whole model at full precision. Loading resident and
    /// streaming afterwards (the only route before) held every block at full precision until the end. The logits equal
    /// the resident model's, and every parameter ends up in the store at 2 bytes.
    /// </summary>
    [Fact]
    public void A_MoE_checkpoint_loads_block_by_block_into_a_bf16_store()
    {
        var (config, t) = Checkpoint(layers: 2);
        var ids = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < 4; i++) ids[0, i] = i + 1;
        var residentNet = MoEModelBuilder<double>.Build(config, new InMemorySource(t));
        residentNet.SetTrainingMode(false);
        var resident = residentNet.Predict(ids).ToVector();

        var source = new ObservingSource(Checkpoint(layers: 2).Weights);
        var net = MoEModelBuilder<double>.BuildStreamed(config, source, StreamingStoreDtype.Bf16);
        net.SetTrainingMode(false);
        Assert.True(source.RegisteredAtFirstRead[1] > source.RegisteredAtFirstRead[0],
            $"store entries at block 1's first read {source.RegisteredAtFirstRead[1]}, at block 0's {source.RegisteredAtFirstRead[0]}: block 0 was not stored before block 1 loaded");
        // Every packed expert was written by the loader, so none was random-filled first.
        foreach (var layer in net.Layers)
            if (layer is MoEDecoderBlock<double> block)
                Assert.Equal(0, block.Moe.PackedRandomFillValues);
        var streamed = net.Predict(ids).ToVector();
        Assert.Equal(2L * net.ParameterCount, WeightRegistry.GetStreamingReport().ResidentBytes);
        for (int i = 0; i < resident.Length; i++)
            Assert.True(Math.Abs(resident[i] - streamed[i]) <= 1e-12, $"[{i}] {streamed[i]} vs {resident[i]}");
    }

    /// <summary>
    /// A layer forward on a GPU engine reads each bf16-streamed weight from the engine's bf16 device copy, so it restores
    /// no fp32 host copy. Before, every layer forward restored one for each weight it reached (LayerBase.Forward called
    /// Materialize): a 6.9B-parameter mixture of experts grew the host by a full fp32 copy of the model (27.6 GB) beside
    /// its 13.8 GB bf16 store, and its forward ran at host speed. The logits still match the resident CPU model's.
    /// </summary>
    [SkippableFact]
    public void A_bf16_streamed_MoE_forward_on_the_gpu_restores_no_fp32_host_copies()
    {
        DirectGpuTensorEngine gpu;
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is not OutOfMemoryException) { Skip.If(true, "No GPU backend"); return; }
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        try
        {
            var (config, t) = Checkpoint(layers: 2);
            var ids = new Tensor<float>(new[] { 1, 4 });
            for (int i = 0; i < 4; i++) ids[0, i] = i + 1;
            float[] resident;
            using (AiDotNetEngine.UseInCurrentContext(new CpuEngine()))
            {
                var residentNet = MoEModelBuilder<float>.Build(config, new InMemorySource(t));
                residentNet.SetTrainingMode(false);
                resident = residentNet.Predict(ids).ToArray();
            }
            using var scope = AiDotNetEngine.UseInCurrentContext(gpu);
            var net = MoEModelBuilder<float>.BuildStreamed(config, new InMemorySource(Checkpoint(layers: 2).Weights), StreamingStoreDtype.Bf16);
            net.SetTrainingMode(false);
            var streamed = net.Predict(ids).ToArray();

            int checkedWeights = 0;
            var visited = new HashSet<object>();
            void Check(AiDotNet.Interfaces.ILayer<float> layer)
            {
                if (layer is not LayerBase<float> lb || !visited.Add(lb)) return;
                foreach (var w in lb.GetTrainableParametersWithoutMaterialization())
                {
                    // The weight matrices: a bias or norm gain a layer reshapes is a view, which pages its vector back in
                    // by design (one row of floats, not a copy of the model).
                    if (w.Rank < 2 || w.StreamingPoolHandle < 0 || w.StreamingStoreEncoding != StreamingEncoding.Bf16 || !w.IsContiguous) continue;
                    checkedWeights++;
                    Assert.True(w.DataVector.Length != w.Length,
                        $"{lb.GetType().Name}: the forward restored an fp32 host copy of a [{string.Join(", ", w.Shape.ToArray())}] bf16 weight");
                }
                foreach (var sub in lb.GetSubLayers()) Check(sub);
            }
            foreach (var layer in net.Layers) Check(layer);
            Assert.True(checkedWeights > 0, "no bf16-streamed weights were found");
            Assert.Equal(resident.Length, streamed.Length);
            for (int i = 0; i < resident.Length; i++)
                Assert.True(Math.Abs(resident[i] - streamed[i]) <= 1e-3f * (1f + Math.Abs(resident[i])), $"[{i}] {streamed[i]} vs {resident[i]}");
        }
        finally { gpu.Dispose(); }
    }

    [Fact]
    public void A_loaded_MoE_checkpoint_streams_in_bf16_and_gives_the_resident_logits()
    {
        var config = HuggingFaceConfig.Parse(@"{ ""architectures"": [""MixtralForCausalLM""],
            ""model_type"": ""mixtral"", ""hidden_size"": 8, ""intermediate_size"": 16,
            ""num_hidden_layers"": 1, ""num_attention_heads"": 2, ""num_key_value_heads"": 2,
            ""vocab_size"": 6, ""num_local_experts"": 4, ""num_experts_per_tok"": 2,
            ""tie_word_embeddings"": false }");
        int h = 8, ffn = 16, vocab = 6, heads = 2, headDim = 4, E = 4;
        var t = new Dictionary<string, double[]>
        {
            ["model.embed_tokens.weight"] = Fill(vocab * h, 50),
            ["model.layers.0.input_layernorm.weight"] = Fill(h, 51),
            ["model.layers.0.post_attention_layernorm.weight"] = Fill(h, 52),
            ["model.layers.0.self_attn.q_proj.weight"] = Fill(heads * headDim * h, 53),
            ["model.layers.0.self_attn.k_proj.weight"] = Fill(heads * headDim * h, 54),
            ["model.layers.0.self_attn.v_proj.weight"] = Fill(heads * headDim * h, 55),
            ["model.layers.0.self_attn.o_proj.weight"] = Fill(h * heads * headDim, 56),
            ["model.layers.0.block_sparse_moe.gate.weight"] = Fill(E * h, 57),
            ["model.norm.weight"] = Fill(h, 90),
            ["lm_head.weight"] = Fill(vocab * h, 91),
        };
        for (int e = 0; e < E; e++)
        {
            string ep = $"model.layers.0.block_sparse_moe.experts.{e}.";
            t[ep + "w1.weight"] = Fill(ffn * h, 60 + e);
            t[ep + "w3.weight"] = Fill(ffn * h, 70 + e);
            t[ep + "w2.weight"] = Fill(h * ffn, 80 + e);
        }
        var net = MoEModelBuilder<double>.Build(config, new InMemorySource(t));
        net.SetTrainingMode(false);
        var ids = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < 4; i++) ids[0, i] = i + 1;
        var resident = net.Predict(ids).ToVector();

        net.ConfigureWeightStreaming(new WeightStreamingConfig { Enabled = true, StoreDtype = StreamingStoreDtype.Bf16 });
        var streamed = net.Predict(ids).ToVector();

        var report = WeightRegistry.GetStreamingReport();
        Assert.True(report.RegisteredEntryCount > 0, "no weights registered with the streaming store");
        // Every parameter is in the store (the experts and attention inside the decoder blocks included), at 2 bytes
        // each (bf16; fp32 would be 4).
        Assert.Equal(2L * net.ParameterCount, report.ResidentBytes);
        Assert.Equal(resident.Length, streamed.Length);
        for (int i = 0; i < resident.Length; i++)
            Assert.True(Math.Abs(resident[i] - streamed[i]) <= 1e-12, $"[{i}] {streamed[i]} vs {resident[i]}");
    }
}
