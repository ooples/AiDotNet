using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.Video;

/// <summary>
/// Zhuang et al. 2025, FlashVSR (arXiv 2510.12747), Sec. 3-4, and the release (OpenImagingLab/FlashVSR) on Wan 2.1-1.3B:
/// the configuration, the flow-matching schedule, the 3D rotary embedding, the streamed block-sparse attention, the four
/// training stages and the one-step pipeline (#2397).
/// </summary>
public class FlashVSRPaperTests
{
    private const int Low = 8;

    internal static FlashVSR<double> Small(int decoderIterations = 20000, int teacherIterations = 20000, int sparseIterations = 10000,
        double lpips = 0) =>
        new(new NeuralNetworkArchitecture<double>(inputType: InputType.FourDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputFrames: 2, inputDepth: 3, inputHeight: Low, inputWidth: Low, outputSize: 3 * 16 * Low * Low),
            new FlashVSROptions
            {
                Seed = 1, ModelDim = 24, FfnDim = 32, NumHeads = 2, NumLayers = 1, FrequencyDim = 8, TextDim = 8, TextLength = 4,
                LoraRank = 4, LqHiddenDim1 = 8, LqHiddenDim2 = 8, DecoderChannels = new[] { 4, 4, 4, 4 }, VaeDim = 4,
                VaeDimMultipliers = new[] { 1, 1, 1, 1 }, VaeResidualBlocks = 1, ScaleFactor = 4, NumFrames = 2, LpipsWeight = lpips,
                DecoderIterations = decoderIterations, TeacherIterations = teacherIterations, SparseIterations = sparseIterations,
            });

    private static Tensor<double> Pixels(int[] shape, int seed)
    {
        var t = new Tensor<double>(shape);
        var random = new System.Random(seed);
        for (int i = 0; i < t.Length; i++) t[i] = 255.0 * random.NextDouble();
        return t;
    }

    private static Tensor<double> Input() => Pixels(new[] { 2, 3, Low, Low }, 3);

    private static Tensor<double> Target() => Pixels(new[] { 2, 3, 4 * Low, 4 * Low }, 4);

    private static List<double[]> Snapshot(IReadOnlyList<Tensor<double>> parameters)
        => parameters.Select(p => Enumerable.Range(0, p.Length).Select(i => p[i]).ToArray()).ToList();

    private static bool Changed(List<double[]> before, IReadOnlyList<Tensor<double>> after)
        => before.Select((values, k) => values.Where((v, i) => v != after[k][i]).Any()).Any(changed => changed);

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreThePaperConfiguration()
    {
        await Task.Yield();
        var o = new FlashVSROptions();
        Assert.Equal((1536, 8960, 12, 30, 256), (o.ModelDim, o.FfnDim, o.NumHeads, o.NumLayers, o.FrequencyDim));
        Assert.Equal((4096, 512, 1e-6, 384), (o.TextDim, o.TextLength, o.NormEpsilon, o.LoraRank));
        Assert.Equal((2048, 3072, 1), (o.LqHiddenDim1, o.LqHiddenDim2, o.LqProjectionLayers));
        Assert.Equal((2.0, 3, 11), (o.SparseRatio, o.KvCacheChunks, o.LocalRange));
        Assert.Equal(new[] { 512, 256, 128, 128 }, o.DecoderChannels);
        Assert.Equal((96, 2), (o.VaeDim, o.VaeResidualBlocks));
        Assert.Equal(new[] { 1, 2, 4, 4 }, o.VaeDimMultipliers);
        Assert.Equal((4, 89, true), (o.ScaleFactor, o.NumFrames, o.ColorFix));
        Assert.Equal((1e-5, 0.01, 2.0, 5.0, 1000), (o.LearningRate, o.WeightDecay, o.LpipsWeight, o.SigmaShift, o.NumTrainTimesteps));
    }

    // DiffSynth's FlowMatchScheduler(shift = 5, extra_one_step = True): σ starts at 1 and each σ is shifted to 5σ / (1 + 4σ).
    [Fact(Timeout = 60000)]
    public async Task Sigmas_AreWansShiftedFlowSchedule()
    {
        await Task.Yield();
        var sigmas = FlashVSR<double>.Sigmas(new FlashVSROptions());
        Assert.Equal(1000, sigmas.Length);
        Assert.Equal(1.0, sigmas[0], 12);
        Assert.Equal(5 * 0.5 / (1 + 4 * 0.5), sigmas[500], 12);
        Assert.Equal(5 * 0.001 / (1 + 4 * 0.001), sigmas[999], 12);
    }

    // precompute_freqs_cis_3d: of a 12-wide head, 12 - 2·4 = 4 for time, then 4 for height and 4 for width; a token's
    // time part rotates by its frame index and leaves the spatial parts at their own positions.
    [Fact(Timeout = 60000)]
    public async Task Rope_SplitsTheHeadAcrossTimeHeightAndWidth()
    {
        await Task.Yield();
        var (cos, sin) = WanRope.Build<double>(12, 2, 1, 1);
        // Token 1 is frame 1: its first pair turns by 1 radian and its second by 10000^(-2/4) = 0.01 radians.
        Assert.Equal(Math.Cos(1.0), cos[12 + 0], 12);
        Assert.Equal(Math.Sin(1.0), sin[12 + 1], 12);
        Assert.Equal(Math.Cos(0.01), cos[12 + 2], 12);
        // Its height and width parts sit at position 0.
        for (int d = 4; d < 12; d++) Assert.Equal(1.0, cos[12 + d], 12);
    }

    // The streamed attention as one mask: with one 8x8-token block a frame pair, the first three chunks see each other but
    // no later chunk, chunk 4 sees chunks 1 to 4 (the three-chunk cache), and each chunk keeps at most all but one of its
    // visible blocks (topk ≤ n − 1).
    [Fact(Timeout = 60000)]
    public async Task SparseMask_FollowsTheStreamedCacheAndTopK()
    {
        await Task.Yield();
        int frames = 10, side = 8, tokens = frames * side * side, hd = 4;
        var random = new System.Random(5);
        var q = new Tensor<double>(new[] { 1, tokens, hd });
        var k = new Tensor<double>(new[] { 1, tokens, hd });
        for (int i = 0; i < q.Length; i++)
        {
            q[i] = random.NextDouble() - 0.5;
            k[i] = random.NextDouble() - 0.5;
        }
        var mask = WanSparseMask.Build(q, k, new WanSparsePlan(frames, side, side, 1000.0, 3, 11));
        int perChunk = 2 * side * side;
        bool Sees(int queryChunk, int keyChunk) => mask[queryChunk * perChunk * tokens + keyChunk * perChunk] > 0;
        int Kept(int queryChunk) => Enumerable.Range(0, frames / 2).Count(c => Sees(queryChunk, c));
        for (int i = 0; i < 3; i++)
        {
            Assert.False(Sees(i, 3));
            Assert.False(Sees(i, 4));
            Assert.Equal(2, Kept(i));
        }
        Assert.False(Sees(4, 0));
        Assert.Equal(3, Kept(4));
        Assert.Equal(3, Kept(3));
    }

    [Fact(Timeout = 60000)]
    public async Task SparseMask_SelectsEachHeadIndependentlyAndDropsTies()
    {
        await Task.Yield();
        const int window = 2 * 8 * 8, tokens = 3 * window;
        var plan = new WanSparsePlan(6, 8, 8, 2.0, 3, 11);
        var q = new Tensor<float>(new[] { 2, tokens, 1 });
        var k = new Tensor<float>(new[] { 2, tokens, 1 });
        for (int i = 0; i < tokens; i++)
        {
            q[i] = 1;
            q[tokens + i] = -1;
            k[i] = k[tokens + i] = i / window;
        }

        using var cache = new CompiledModelCache<float>();
        Tensor<float> Replay(Tensor<float> keys) => cache.GetOrCompileInference(
            new[] { q, keys }, inputs => WanSparseMask.Build(inputs[0], inputs[1], plan)).Execute();

        // Opposite queries select opposite ends of the same cache. Each chunk keeps one block.
        var mask = Replay(k);
        Assert.Equal(WanSparseMask.Build(q, k, plan).ToArray(), mask.ToArray());
        for (int head = 0; head < 2; head++)
            for (int row = 0; row < tokens; row += window)
                for (int col = 0; col < tokens; col++)
                    Assert.Equal(col / window == (head == 0 ? 2 : 0) ? 1f : 0f, mask[(head * tokens + row) * tokens + col]);

        // No preferred block when the two largest scores tie at the cutoff.
        var changed = new Tensor<float>(k.ToArray(), new[] { 2, tokens, 1 });
        for (int i = window; i < 2 * window; i++) changed[i] = 2;
        var tied = Replay(changed);
        Assert.Equal(1, cache.InferencePlanCount);
        Assert.Equal(WanSparseMask.Build(q, changed, plan).ToArray(), tied.ToArray());
        for (int col = 0; col < tokens; col++) Assert.Equal(0f, tied[col]);
    }

    [Fact(Timeout = 60000)]
    public async Task DecoderPrefix_MatchesEveryRetainedFrameOfTheFullDecode()
    {
        await Task.Yield();
        const int batch = 2, side = 16;
        var decoder = new FlashVsrTcDecoder<double>(new[] { 4, 4, 4, 4 }, 16);
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(13);
        var latents = new Tensor<double>(new[] { batch, 16, 6, side / 8, side / 8 });
        var clip = new Tensor<double>(new[] { batch, 3, 21, side, side });
        for (int i = 0; i < latents.Length; i++) latents[i] = random.NextDouble() * 2 - 1;
        for (int i = 0; i < clip.Length; i++) clip[i] = random.NextDouble() * 2 - 1;

        var full = decoder.Forward(latents, clip).ToArray();
        foreach (var (requested, retained) in new[] { (1, 5), (2, 5), (5, 5), (6, 9), (10, 13), (21, 21) })
        {
            var prefix = decoder.ForwardPrefix(latents, clip, requested);
            Assert.Equal(new[] { batch, 3, retained, side, side }, prefix.Shape.ToArray());
            var actual = prefix.ToArray();
            for (int plane = 0; plane < batch * 3; plane++)
            {
                int length = retained * side * side;
                for (int i = 0; i < length; i++)
                {
                    double expected = full[plane * 21 * side * side + i];
                    Assert.InRange(expected, double.MinValue, double.MaxValue);
                    Assert.Equal(BitConverter.DoubleToInt64Bits(expected),
                        BitConverter.DoubleToInt64Bits(actual[plane * length + i]));
                }
            }
        }
    }

    private static (Tensor<double> Q, Tensor<double> K) SparseQueriesAndKeys(int tokens, int headDim)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        var q = new Tensor<double>(new[] { 1, tokens, headDim });
        var k = new Tensor<double>(new[] { 1, tokens, headDim });
        for (int i = 0; i < q.Length; i++)
        {
            q[i] = random.NextDouble() - 0.5;
            k[i] = random.NextDouble() - 0.5;
        }
        return (q, k);
    }

    // kv_ratio and topk_ratio on five frame pairs of one block each: the fifth pair sees itself and the cached pairs
    // before it, and keeps the entries above its (topk + 1)-th largest (topk = int(ratio) - 1 with one block a pair).
    [Fact(Timeout = 60000)]
    public async Task SparseMask_KeepsWhatTheCacheAndTheRatioAllow()
    {
        await Task.Yield();
        int frames = 10, side = 8, tokens = frames * side * side, perChunk = 2 * side * side;
        var (q, k) = SparseQueriesAndKeys(tokens, 4);
        int Kept(double ratio, int kvChunks)
        {
            var mask = WanSparseMask.Build(q, k, new WanSparsePlan(frames, side, side, ratio, kvChunks, 11));
            return Enumerable.Range(0, frames / 2).Count(c => mask[4 * perChunk * tokens + c * perChunk] > 0);
        }

        Assert.Equal(3, Kept(1000.0, 3));   // four visible pairs, all but the smallest
        Assert.Equal(1, Kept(1000.0, 1));   // two visible pairs
        Assert.Equal(2, Kept(3.0, 3));      // topk 2
        Assert.Equal(1, Kept(2.0, 3));      // topk 1
    }

    // local_range on one frame pair of 2 x 2 blocks: a window of one block leaves each block itself alone, and a window
    // that spans the grid leaves all sixteen block pairs to the top-k, which drops the smallest.
    [Fact(Timeout = 60000)]
    public async Task SparseMask_KeepsOnlyBlocksInsideTheLocalRange()
    {
        await Task.Yield();
        int frames = 2, side = 16, tokens = frames * side * side;
        var (q, k) = SparseQueriesAndKeys(tokens, 4);
        int FirstToken(int block) => (block / 2) * 8 * side + (block % 2) * 8;
        int Kept(int localRange, bool sameBlock)
        {
            var mask = WanSparseMask.Build(q, k, new WanSparsePlan(frames, side, side, 1000.0, 3, localRange));
            return Enumerable.Range(0, 16).Count(pair => (pair / 4 == pair % 4) == sameBlock
                && mask[FirstToken(pair / 4) * tokens + FirstToken(pair % 4)] > 0);
        }

        Assert.Equal(4, Kept(1, sameBlock: true));
        Assert.Equal(0, Kept(1, sameBlock: false));
        Assert.Equal(15, Kept(11, sameBlock: true) + Kept(11, sameBlock: false));
    }

    // Sec. 3-4: the tiny decoder alone, then full-attention flow matching, then sparse causal flow matching with the
    // previous network frozen as the teacher, then distillation with the critic starting from the teacher.
    [Fact(Timeout = 600000)]
    public async Task Training_RunsThePapersFourStagesInTurn()
    {
        await Task.Yield();
        var model = Small(decoderIterations: 1, teacherIterations: 1, sparseIterations: 1);
        var (input, target) = (Input(), Target());
        model.Predict(input);

        Assert.Equal(0, model.TrainingStage);
        var (decoder, generator, teacher, critic) = (Snapshot(model.DecoderParameters), Snapshot(model.GeneratorParameters),
            Snapshot(model.TeacherParameters), Snapshot(model.CriticParameters));
        model.Train(input, target);
        Assert.True(Changed(decoder, model.DecoderParameters));
        Assert.False(Changed(generator, model.GeneratorParameters));

        Assert.Equal(1, model.TrainingStage);
        decoder = Snapshot(model.DecoderParameters);
        model.Train(input, target);
        Assert.True(Changed(generator, model.GeneratorParameters));
        Assert.False(Changed(decoder, model.DecoderParameters));
        Assert.False(Changed(teacher, model.TeacherParameters));
        Assert.False(Changed(critic, model.CriticParameters));

        Assert.Equal(2, model.TrainingStage);
        var trainedTeacher = Snapshot(model.GeneratorParameters);
        model.Train(input, target);
        Assert.False(Changed(trainedTeacher, model.TeacherParameters));
        Assert.True(Changed(trainedTeacher, model.GeneratorParameters));
        Assert.False(Changed(critic, model.CriticParameters));

        Assert.Equal(3, model.TrainingStage);
        generator = Snapshot(model.GeneratorParameters);
        model.Train(input, target);
        Assert.True(Changed(generator, model.GeneratorParameters));
        Assert.True(Changed(trainedTeacher, model.CriticParameters));
        Assert.False(Changed(trainedTeacher, model.TeacherParameters));
        Assert.False(Changed(decoder, model.DecoderParameters));
    }

    [Fact(Timeout = 300000)]
    public async Task Predict_ReturnsTheUpscaledClip()
    {
        await Task.Yield();
        var output = Small().Predict(Input());
        Assert.Equal(new[] { 2, 3, 4 * Low, 4 * Low }, output.Shape.ToArray());
        for (int i = 0; i < output.Length; i++) Assert.True(output[i] >= 0 && output[i] <= 255, $"value {output[i]} at {i}");
    }

    [Fact(Timeout = 600000)]
    public async Task Training_ReducesTheDecoderObjective()
    {
        await Task.Yield();
        var model = Small();
        var (input, target) = (Input(), Target());
        var provider = (ITrainingObjectiveProvider<double>)model;
        double before = provider.EvaluateTrainingObjective(input, target);
        for (int step = 0; step < 10; step++) model.Train(input, target);
        double after = provider.EvaluateTrainingObjective(input, target);
        Assert.Equal(0, model.TrainingStage);
        Assert.True(after < before, $"objective {before} -> {after}");
    }
}
