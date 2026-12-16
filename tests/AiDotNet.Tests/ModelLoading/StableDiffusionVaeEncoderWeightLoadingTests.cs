using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.Diffusion.VAE;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelLoading
{
    /// <summary>
    /// Regression tests for issue #2951: a diffusers <c>AutoencoderKL</c> safetensors file loads every encoder tensor
    /// into <see cref="VAEEncoder{T}"/> (the documented <c>HuggingFaceModelLoader.LoadWeights(vae, path)</c> path),
    /// <c>encoder.conv_out</c> is split into the mean and log-variance convolutions, the encoder then computes diffusers'
    /// <c>encode(x).latent_dist</c> (checked against an independent reference written from diffusers' modules), and
    /// a load that maps nothing reports failure instead of success.
    /// </summary>
    public class StableDiffusionVaeEncoderWeightLoadingTests
    {
        // hf-internal-testing/tiny-stable-diffusion-torch's VAE: block_out_channels [32, 64], 1 layer per block,
        // 32 groups, 4 latent channels.
        private const int InChannels = 3;
        private const int LatentChannels = 4;
        private static readonly int[] Widths = { 32, 64 };
        private const int LayersPerBlock = 1;
        private const int Groups = 32;
        private const int Spatial = 8;

        private static VAEEncoder<double> CreateEncoder() =>
            new VAEEncoder<double>(InChannels, LatentChannels, Widths[0], new[] { 1, 2 }, LayersPerBlock, Groups, Spatial);

        [Fact]
        public void DiffusersSafetensors_LoadsEveryEncoderTensor_ThroughDocumentedLoader()
        {
            var tensors = DiffusersEncoderTensors(seed: 11);
            var withDecoder = new List<(string Name, int[] Shape, float[] Values)>(tensors)
            {
                ("decoder.conv_in.weight", new[] { 64, 4, 3, 3 }, new float[64 * 4 * 9]),
                ("post_quant_conv.bias", new[] { 4 }, new float[4]),
            };

            var path = WriteSafetensors(withDecoder);
            var cache = Path.Combine(Path.GetTempPath(), "aidotnet-vae-load-" + Guid.NewGuid().ToString("N"));
            try
            {
                var encoder = CreateEncoder();
                var registered = encoder.GetParameterNames().ToList();
                Assert.Equal(tensors.Count, registered.Count);
                Assert.Equal(
                    tensors.Select(t => t.Name).OrderBy(n => n, StringComparer.Ordinal),
                    registered.OrderBy(n => n, StringComparer.Ordinal));

                using (var loader = new HuggingFaceModelLoader<double>(cacheDir: cache))
                {
                    var result = loader.LoadWeights(encoder, path);

                    Assert.True(result.Success, result.ErrorMessage);
                    Assert.True(result.WeightsApplied);
                    Assert.Equal(withDecoder.Count, result.TotalTensors);
                    Assert.Equal(tensors.Count, result.MappedTensors);
                }

                foreach (var (name, shape, values) in tensors)
                {
                    Assert.True(encoder.TryGetParameter(name, out var actual), name);
                    Assert.NotNull(actual);
                    if (actual is null) continue;
                    Assert.Equal(shape, actual.Shape.ToArray());
                    var span = actual.AsSpan();
                    Assert.Equal(values.Length, span.Length);
                    for (int i = 0; i < values.Length; i++)
                    {
                        Assert.Equal((double)values[i], span[i]);
                    }
                }
            }
            finally
            {
                File.Delete(path);
                if (Directory.Exists(cache)) Directory.Delete(cache, recursive: true);
            }
        }

        [Fact]
        public void LoadedEncoder_MatchesDiffusersAutoencoderKlEncode()
        {
            var tensors = DiffusersEncoderTensors(seed: 23);
            var path = WriteSafetensors(tensors);
            try
            {
                var encoder = CreateEncoder();
                var result = new PretrainedModelLoader<double>().LoadWeights(encoder, path);
                Assert.True(result.Success, result.ErrorMessage);
                Assert.Equal(tensors.Count, result.MappedTensors);

                var image = RandomImage(seed: 5);
                var (mean, logVariance) = encoder.EncodeWithDistribution(image);

                var weights = tensors.ToDictionary(t => t.Name, t => t.Values.Select(v => (double)v).ToArray());
                var moments = ReferenceEncode(ToMap(image), weights);
                int half = LatentChannels * moments.H * moments.W;

                Assert.Equal(new[] { 1, LatentChannels, Spatial / 2, Spatial / 2 }, mean.Shape.ToArray());
                AssertClose(moments.D.Take(half).ToArray(), mean.AsSpan().ToArray());
                AssertClose(moments.D.Skip(half).ToArray(), logVariance.AsSpan().ToArray());
            }
            finally
            {
                File.Delete(path);
            }
        }

        [Fact]
        public void LatentDiffusionCheckpointNames_LoadWithoutMapping_AndGiveTheSameEncoder()
        {
            var tensors = DiffusersEncoderTensors(seed: 37);
            var ldm = tensors
                .Select(t => (Name: "first_stage_model." + ToLatentDiffusionName(t.Name), Shape: LatentDiffusionShape(t.Name, t.Shape), t.Values))
                .ToList();
            var diffusersPath = WriteSafetensors(tensors);
            var ldmPath = WriteSafetensors(ldm);
            try
            {
                var fromDiffusers = CreateEncoder();
                var fromLdm = CreateEncoder();
                var loader = new PretrainedModelLoader<double>();
                Assert.Equal(tensors.Count, loader.LoadWeights(fromDiffusers, diffusersPath).MappedTensors);

                var result = loader.LoadWeights(fromLdm, ldmPath);
                Assert.True(result.Success, result.ErrorMessage);
                Assert.Equal(tensors.Count, result.MappedTensors);

                // The explicit mapping gives the same names.
                var mapped = CreateEncoder();
                Assert.Equal(tensors.Count, loader.LoadWeights(mapped, ldmPath, WeightMapping.CreateStableDiffusionV1VAE()).MappedTensors);

                var image = RandomImage(seed: 9);
                var expected = fromDiffusers.Forward(image).AsSpan().ToArray();
                AssertClose(expected, fromLdm.Forward(image).AsSpan().ToArray());
                AssertClose(expected, mapped.Forward(image).AsSpan().ToArray());
            }
            finally
            {
                File.Delete(diffusersPath);
                File.Delete(ldmPath);
            }
        }

        [Fact]
        public void LoadWeights_ReportsFailure_WhenNoTensorMaps()
        {
            var path = WriteSafetensors(new List<(string, int[], float[])>
            {
                ("model.embed_tokens.weight", new[] { 2, 3 }, new float[6]),
                ("lm_head.bias", new[] { 2 }, new float[2]),
            });
            try
            {
                var result = new PretrainedModelLoader<double>().LoadWeights(CreateEncoder(), path);

                Assert.False(result.Success);
                Assert.False(result.WeightsApplied);
                Assert.Equal(0, result.MappedTensors);
                Assert.Equal(2, result.TotalTensors);
                Assert.False(string.IsNullOrWhiteSpace(result.ErrorMessage));
            }
            finally
            {
                File.Delete(path);
            }
        }

        // ---------------------------------------------------------------------------------------------------------
        // Checkpoint construction.
        // ---------------------------------------------------------------------------------------------------------

        // Every tensor of diffusers' AutoencoderKL encoder plus quant_conv, in state-dict order, with seeded values
        // scaled like PyTorch's default initialization (and non-trivial GroupNorm affines).
        private static List<(string Name, int[] Shape, float[] Values)> DiffusersEncoderTensors(int seed)
        {
            var shapes = new List<(string Name, int[] Shape)>();
            void Conv(string prefix, int outC, int inC, int k)
            {
                shapes.Add((prefix + ".weight", new[] { outC, inC, k, k }));
                shapes.Add((prefix + ".bias", new[] { outC }));
            }
            void Norm(string prefix, int c)
            {
                shapes.Add((prefix + ".weight", new[] { c }));
                shapes.Add((prefix + ".bias", new[] { c }));
            }
            void Linear(string prefix, int c)
            {
                shapes.Add((prefix + ".weight", new[] { c, c }));
                shapes.Add((prefix + ".bias", new[] { c }));
            }
            void Resnet(string prefix, int inC, int outC)
            {
                Norm(prefix + ".norm1", inC);
                Conv(prefix + ".conv1", outC, inC, 3);
                Norm(prefix + ".norm2", outC);
                Conv(prefix + ".conv2", outC, outC, 3);
                if (inC != outC) Conv(prefix + ".conv_shortcut", outC, inC, 1);
            }

            Conv("encoder.conv_in", Widths[0], InChannels, 3);
            int previous = Widths[0];
            for (int i = 0; i < Widths.Length; i++)
            {
                for (int j = 0; j < LayersPerBlock; j++)
                    Resnet($"encoder.down_blocks.{i}.resnets.{j}", j == 0 ? previous : Widths[i], Widths[i]);
                if (i < Widths.Length - 1) Conv($"encoder.down_blocks.{i}.downsamplers.0.conv", Widths[i], Widths[i], 3);
                previous = Widths[i];
            }
            int c = previous;
            Resnet("encoder.mid_block.resnets.0", c, c);
            Norm("encoder.mid_block.attentions.0.group_norm", c);
            Linear("encoder.mid_block.attentions.0.to_q", c);
            Linear("encoder.mid_block.attentions.0.to_k", c);
            Linear("encoder.mid_block.attentions.0.to_v", c);
            Linear("encoder.mid_block.attentions.0.to_out.0", c);
            Resnet("encoder.mid_block.resnets.1", c, c);
            Norm("encoder.conv_norm_out", c);
            Conv("encoder.conv_out", 2 * LatentChannels, c, 3);
            Conv("quant_conv", 2 * LatentChannels, 2 * LatentChannels, 1);

            var rng = new Random(seed);
            var result = new List<(string, int[], float[])>();
            foreach (var (name, shape) in shapes)
            {
                int count = shape.Aggregate(1, (a, b) => a * b);
                int fanIn = shape.Skip(1).Aggregate(1, (a, b) => a * b);
                bool isNorm = shape.Length == 1 && name.Contains("norm");
                bool isWeight = name.EndsWith(".weight", StringComparison.Ordinal);
                var values = new float[count];
                for (int i = 0; i < count; i++)
                {
                    double u = rng.NextDouble() * 2 - 1;
                    values[i] = (float)(isNorm
                        ? (isWeight ? 1 + 0.2 * u : 0.2 * u)
                        : (isWeight ? u / Math.Sqrt(fanIn) : 0.1 * u));
                }
                result.Add((name, shape, values));
            }
            return result;
        }

        private static string ToLatentDiffusionName(string name) => name
            .Replace("mid_block.resnets.0.", "mid.block_1.")
            .Replace("mid_block.resnets.1.", "mid.block_2.")
            .Replace("mid_block.attentions.0.group_norm.", "mid.attn_1.norm.")
            .Replace("mid_block.attentions.0.to_q.", "mid.attn_1.q.")
            .Replace("mid_block.attentions.0.to_k.", "mid.attn_1.k.")
            .Replace("mid_block.attentions.0.to_v.", "mid.attn_1.v.")
            .Replace("mid_block.attentions.0.to_out.0.", "mid.attn_1.proj_out.")
            .Replace("down_blocks.", "down.")
            .Replace(".resnets.", ".block.")
            .Replace("conv_shortcut", "nin_shortcut")
            .Replace("downsamplers.0.conv", "downsample.conv")
            .Replace("conv_norm_out", "norm_out");

        // Latent diffusion's attention projections are 1x1 convolutions: [C, C, 1, 1] where diffusers has [C, C].
        private static int[] LatentDiffusionShape(string name, int[] shape) =>
            name.Contains(".attentions.0.to_") && shape.Length == 2 ? new[] { shape[0], shape[1], 1, 1 } : shape;

        private static string WriteSafetensors(IList<(string Name, int[] Shape, float[] Values)> tensors)
        {
            var header = new StringBuilder("{");
            long offset = 0;
            for (int t = 0; t < tensors.Count; t++)
            {
                var (name, shape, values) = tensors[t];
                if (t > 0) header.Append(',');
                long end = offset + values.Length * 4L;
                header.Append('"').Append(name).Append("\":{\"dtype\":\"F32\",\"shape\":[")
                    .Append(string.Join(",", shape)).Append("],\"data_offsets\":[")
                    .Append(offset).Append(',').Append(end).Append("]}");
                offset = end;
            }
            header.Append('}');
            var json = Encoding.UTF8.GetBytes(header.ToString());

            var path = Path.Combine(Path.GetTempPath(), "aidotnet-vae-" + Guid.NewGuid().ToString("N") + ".safetensors");
            using (var stream = File.Create(path))
            {
                stream.Write(BitConverter.GetBytes((ulong)json.Length), 0, 8);
                stream.Write(json, 0, json.Length);
                foreach (var (_, _, values) in tensors)
                {
                    foreach (var v in values)
                    {
                        stream.Write(BitConverter.GetBytes(v), 0, 4);
                    }
                }
            }
            return path;
        }

        private static Tensor<double> RandomImage(int seed)
        {
            var rng = new Random(seed);
            var image = new Tensor<double>(new[] { 1, InChannels, Spatial, Spatial });
            var span = image.AsWritableSpan();
            for (int i = 0; i < span.Length; i++) span[i] = rng.NextDouble() * 2 - 1;
            return image;
        }

        private static void AssertClose(double[] expected, double[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-8 * (1 + Math.Abs(expected[i])),
                    $"element {i}: expected {expected[i]:R}, got {actual[i]:R}");
            }
        }

        // ---------------------------------------------------------------------------------------------------------
        // Independent reference: diffusers' Encoder (DownEncoderBlock2D, Downsample2D, UNetMidBlock2D with one
        // attention head, GroupNorm eps 1e-6) followed by AutoencoderKL.quant_conv, written with plain loops.
        // Returns the moments [mean; logvar] of DiagonalGaussianDistribution (before its logvar clamp).
        // ---------------------------------------------------------------------------------------------------------

        private sealed class Map
        {
            public Map(int c, int h, int w) { C = c; H = h; W = w; D = new double[c * h * w]; }
            public int C { get; }
            public int H { get; }
            public int W { get; }
            public double[] D { get; }
            public double this[int c, int y, int x]
            {
                get => D[(c * H + y) * W + x];
                set => D[(c * H + y) * W + x] = value;
            }
        }

        private static Map ToMap(Tensor<double> image)
        {
            var map = new Map(InChannels, Spatial, Spatial);
            image.AsSpan().CopyTo(map.D);
            return map;
        }

        private static Map ReferenceEncode(Map x, Dictionary<string, double[]> w)
        {
            var h = Conv(x, w, "encoder.conv_in", 3, 1, 1, 1, 1, 1);
            for (int i = 0; i < Widths.Length; i++)
            {
                for (int j = 0; j < LayersPerBlock; j++) h = Resnet(h, w, $"encoder.down_blocks.{i}.resnets.{j}");
                // Downsample2D: F.pad(x, (0, 1, 0, 1)), then a 3x3 stride-2 convolution with no padding.
                if (i < Widths.Length - 1) h = Conv(h, w, $"encoder.down_blocks.{i}.downsamplers.0.conv", 3, 2, 0, 0, 1, 1);
            }
            h = Resnet(h, w, "encoder.mid_block.resnets.0");
            h = Attention(h, w, "encoder.mid_block.attentions.0");
            h = Resnet(h, w, "encoder.mid_block.resnets.1");
            h = Silu(GroupNorm(h, w, "encoder.conv_norm_out"));
            h = Conv(h, w, "encoder.conv_out", 3, 1, 1, 1, 1, 1);
            return Conv(h, w, "quant_conv", 1, 1, 0, 0, 0, 0);
        }

        private static Map Conv(Map x, Dictionary<string, double[]> w, string prefix, int k, int stride,
            int padTop, int padLeft, int padBottom, int padRight)
        {
            var weight = w[prefix + ".weight"];
            var bias = w[prefix + ".bias"];
            int outC = bias.Length;
            int outH = (x.H + padTop + padBottom - k) / stride + 1;
            int outW = (x.W + padLeft + padRight - k) / stride + 1;
            var y = new Map(outC, outH, outW);
            for (int o = 0; o < outC; o++)
                for (int oy = 0; oy < outH; oy++)
                    for (int ox = 0; ox < outW; ox++)
                    {
                        double sum = bias[o];
                        for (int i = 0; i < x.C; i++)
                            for (int ky = 0; ky < k; ky++)
                            {
                                int iy = oy * stride + ky - padTop;
                                if (iy < 0 || iy >= x.H) continue;
                                for (int kx = 0; kx < k; kx++)
                                {
                                    int ix = ox * stride + kx - padLeft;
                                    if (ix < 0 || ix >= x.W) continue;
                                    sum += weight[((o * x.C + i) * k + ky) * k + kx] * x[i, iy, ix];
                                }
                            }
                        y[o, oy, ox] = sum;
                    }
            return y;
        }

        private static Map GroupNorm(Map x, Dictionary<string, double[]> w, string prefix)
        {
            var gamma = w[prefix + ".weight"];
            var beta = w[prefix + ".bias"];
            int perGroup = x.C / Groups, area = x.H * x.W;
            var y = new Map(x.C, x.H, x.W);
            for (int g = 0; g < Groups; g++)
            {
                int start = g * perGroup * area, count = perGroup * area;
                double mean = 0;
                for (int i = 0; i < count; i++) mean += x.D[start + i];
                mean /= count;
                double variance = 0;
                for (int i = 0; i < count; i++) variance += (x.D[start + i] - mean) * (x.D[start + i] - mean);
                variance /= count;
                double inv = 1.0 / Math.Sqrt(variance + 1e-6);
                for (int i = 0; i < count; i++)
                {
                    int channel = (start + i) / area;
                    y.D[start + i] = (x.D[start + i] - mean) * inv * gamma[channel] + beta[channel];
                }
            }
            return y;
        }

        private static Map Silu(Map x)
        {
            var y = new Map(x.C, x.H, x.W);
            for (int i = 0; i < x.D.Length; i++) y.D[i] = x.D[i] / (1 + Math.Exp(-x.D[i]));
            return y;
        }

        private static Map Add(Map a, Map b)
        {
            var y = new Map(a.C, a.H, a.W);
            for (int i = 0; i < a.D.Length; i++) y.D[i] = a.D[i] + b.D[i];
            return y;
        }

        // ResnetBlock2D (no time embedding, output_scale_factor 1).
        private static Map Resnet(Map x, Dictionary<string, double[]> w, string prefix)
        {
            var h = Conv(Silu(GroupNorm(x, w, prefix + ".norm1")), w, prefix + ".conv1", 3, 1, 1, 1, 1, 1);
            h = Conv(Silu(GroupNorm(h, w, prefix + ".norm2")), w, prefix + ".conv2", 3, 1, 1, 1, 1, 1);
            var shortcut = w.ContainsKey(prefix + ".conv_shortcut.weight")
                ? Conv(x, w, prefix + ".conv_shortcut", 1, 1, 0, 0, 0, 0)
                : x;
            return Add(shortcut, h);
        }

        // diffusers Attention with heads = 1, residual_connection = True, rescale_output_factor = 1.
        private static Map Attention(Map x, Dictionary<string, double[]> w, string prefix)
        {
            var n = GroupNorm(x, w, prefix + ".group_norm");
            int c = x.C, positions = x.H * x.W;
            double[,] Project(Map input, string linear)
            {
                var weight = w[prefix + "." + linear + ".weight"];
                var bias = w[prefix + "." + linear + ".bias"];
                var output = new double[positions, c];
                for (int p = 0; p < positions; p++)
                    for (int o = 0; o < c; o++)
                    {
                        double sum = bias[o];
                        for (int i = 0; i < c; i++) sum += weight[o * c + i] * input.D[i * positions + p];
                        output[p, o] = sum;
                    }
                return output;
            }
            var q = Project(n, "to_q");
            var k = Project(n, "to_k");
            var v = Project(n, "to_v");
            double scale = 1.0 / Math.Sqrt(c);

            var attended = new Map(c, x.H, x.W);
            var row = new double[positions];
            for (int i = 0; i < positions; i++)
            {
                double max = double.NegativeInfinity;
                for (int j = 0; j < positions; j++)
                {
                    double dot = 0;
                    for (int d = 0; d < c; d++) dot += q[i, d] * k[j, d];
                    row[j] = dot * scale;
                    max = Math.Max(max, row[j]);
                }
                double total = 0;
                for (int j = 0; j < positions; j++) { row[j] = Math.Exp(row[j] - max); total += row[j]; }
                for (int d = 0; d < c; d++)
                {
                    double sum = 0;
                    for (int j = 0; j < positions; j++) sum += row[j] / total * v[j, d];
                    attended.D[d * positions + i] = sum;
                }
            }

            var outWeight = w[prefix + ".to_out.0.weight"];
            var outBias = w[prefix + ".to_out.0.bias"];
            var y = new Map(c, x.H, x.W);
            for (int p = 0; p < positions; p++)
                for (int o = 0; o < c; o++)
                {
                    double sum = outBias[o];
                    for (int i = 0; i < c; i++) sum += outWeight[o * c + i] * attended.D[i * positions + p];
                    y.D[o * positions + p] = sum + x.D[o * positions + p];
                }
            return y;
        }
    }
}
