using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using AiDotNet.Data.Sampling;
using AiDotNet.Evaluation;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave3HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave3HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private sealed class SimpleVocabulary : IVocabulary
    {
        private readonly Dictionary<string, int> _tokenToId = new(StringComparer.Ordinal);
        private readonly Dictionary<int, string> _idToToken = new();
        private readonly int _unkId;

        public SimpleVocabulary(IEnumerable<string> tokens, string unkToken = "[UNK]")
        {
            foreach (var token in tokens)
            {
                AddToken(token);
            }

            _unkId = AddToken(unkToken);
        }

        public int Size => _tokenToId.Count;
        public IReadOnlyDictionary<string, int> TokenToId => _tokenToId;
        public IReadOnlyDictionary<int, string> IdToToken => _idToToken;

        public int AddToken(string token)
        {
            if (!_tokenToId.TryGetValue(token, out int id))
            {
                id = _tokenToId.Count;
                _tokenToId[token] = id;
                _idToToken[id] = token;
            }
            return id;
        }

        public void AddTokens(IEnumerable<string> tokens)
        {
            foreach (var t in tokens) AddToken(t);
        }

        public int GetTokenId(string token) => _tokenToId.TryGetValue(token, out int id) ? id : _unkId;
        public string? GetToken(int id) => _idToToken.TryGetValue(id, out var token) ? token : null;
        public bool ContainsToken(string token) => _tokenToId.ContainsKey(token);
        public bool ContainsId(int id) => _idToToken.ContainsKey(id);
        public IEnumerable<string> GetAllTokens() => _tokenToId.Keys;

        public void Clear()
        {
            _tokenToId.Clear();
            _idToToken.Clear();
        }
    }

    private sealed class WhitespaceTestTokenizer : TokenizerBase
    {
        public WhitespaceTestTokenizer(IVocabulary vocab, SpecialTokens specialTokens)
            : base(vocab, specialTokens)
        {
        }

        public override List<string> Tokenize(string text)
        {
            var parts = text.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            return new List<string>(parts);
        }

        protected override string CleanupTokens(List<string> tokens)
        {
            return string.Join(" ", tokens);
        }
    }

    private sealed class FlatVectorModel<T> : ModelBase<T, Vector<T>, Vector<T>>
    {
        private Vector<T> _weights;
        private readonly ILossFunction<T> _loss = new MeanSquaredErrorLoss<T>();

        public FlatVectorModel(Vector<T> weights)
        {
            _weights = weights.Clone();
        }

        public override ILossFunction<T> DefaultLossFunction => _loss;
        public override Vector<T> Predict(Vector<T> input) => input;
        public override void Train(Vector<T> input, Vector<T> expectedOutput) { }

        public override Vector<T> GetParameters() => _weights.Clone();

        public override void SetParameters(Vector<T> parameters)
        {
            _weights = parameters.Clone();
        }

        public override IFullModel<T, Vector<T>, Vector<T>> WithParameters(Vector<T> parameters)
            => new FlatVectorModel<T>(parameters);
    }

    private sealed class TestWeightedSampler<T> : WeightedSamplerBase<T>
    {
        public TestWeightedSampler(IEnumerable<T> weights, int? seed = 42)
            : base(weights, numSamples: null, replacement: true, seed: seed)
        {
        }

        protected override IEnumerable<int> GetIndicesCore()
        {
            for (int i = 0; i < Length; i++)
            {
                yield return SampleWeightedIndex();
            }
        }

        public Tensor<double> ExposedCumulative => CumulativeProbabilities;
        public int DrawOne() => SampleWeightedIndex();
    }

    private sealed class TestTeacher<T> : TeacherModelBase<Vector<T>, Vector<T>, T>
    {
        public override int OutputDimension => 16;
        public override Vector<T> GetLogits(Vector<T> input) => input;

        public Vector<T> InvokeSoftmax(Vector<T> logits, double temperature)
            => Softmax(logits, temperature);

        public Vector<T> InvokeApplyTemperatureSoftmax(Vector<T> logits, double temperature)
            => ApplyTemperatureSoftmax(logits, temperature);
    }

    private static (double MedianMs, long AllocBytes) Measure(Action action, int warmup = 2, int runs = 7)
    {
        for (int i = 0; i < warmup; i++)
        {
            action();
        }

        var times = new double[runs];
        var allocs = new long[runs];
        for (int r = 0; r < runs; r++)
        {
            long a0 = GetThreadAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            long a1 = GetThreadAllocatedBytes();
            times[r] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[r] = a1 - a0;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        return (times[runs / 2], allocs[runs / 2]);
    }

    private static long GetThreadAllocatedBytes()
    {
#if NET5_0_OR_GREATER
        return GC.GetAllocatedBytesForCurrentThread();
#else
        return 0;
#endif
    }

    [Fact]
    public void TokenizerBase_Parity_EncodePadTruncateDecodeAndBatch()
    {
        var special = SpecialTokens.Bert();
        var vocab = new SimpleVocabulary(new[] { "[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]", "hello", "world", "foo", "bar", "baz" });
        var tok = new WhitespaceTestTokenizer(vocab, special);

        // Default options (null)
        var def = tok.Encode("hello world");
        Assert.Equal(new[] { "[CLS]", "hello", "world", "[SEP]" }, def.Tokens);
        Assert.Equal(new[] { 1, 1, 1, 1 }, def.AttentionMask);

        // ReturnAttentionMask = false + right padding + token type & position ids
        var rightPadOpts = new EncodingOptions
        {
            AddSpecialTokens = true,
            Padding = true,
            MaxLength = 6,
            PaddingSide = "right",
            ReturnAttentionMask = false,
            ReturnTokenTypeIds = true,
            ReturnPositionIds = true
        };
        var rp = tok.Encode("hello world", rightPadOpts);
        Assert.Equal(new[] { "[CLS]", "hello", "world", "[SEP]", "[PAD]", "[PAD]" }, rp.Tokens);
        Assert.Empty(rp.AttentionMask);
        Assert.Equal(new[] { 0, 0, 0, 0, 0, 0 }, rp.TokenTypeIds);
        Assert.Equal(new[] { 0, 1, 2, 3, 4, 5 }, rp.PositionIds);

        // Left padding with attention mask
        var leftPadOpts = new EncodingOptions
        {
            AddSpecialTokens = true,
            Padding = true,
            MaxLength = 6,
            PaddingSide = "left",
            ReturnAttentionMask = true
        };
        var lp = tok.Encode("hello world", leftPadOpts);
        Assert.Equal(new[] { "[PAD]", "[PAD]", "[CLS]", "hello", "world", "[SEP]" }, lp.Tokens);
        Assert.Equal(new[] { 0, 0, 1, 1, 1, 1 }, lp.AttentionMask);
        Assert.Equal(vocab.GetTokenId("[PAD]"), lp.TokenIds[0]);
        Assert.Equal(vocab.GetTokenId("[CLS]"), lp.TokenIds[2]);

        // Truncation right and left, plus maxLength <= special tokens
        var truncRight = tok.Encode("hello world foo bar baz", new EncodingOptions { Truncation = true, MaxLength = 4, TruncationSide = "right" });
        Assert.Equal(new[] { "[CLS]", "hello", "world", "[SEP]" }, truncRight.Tokens);

        var truncLeft = tok.Encode("hello world foo bar baz", new EncodingOptions { Truncation = true, MaxLength = 4, TruncationSide = "left" });
        Assert.Equal(new[] { "[CLS]", "bar", "baz", "[SEP]" }, truncLeft.Tokens);

        Assert.Throws<ArgumentException>(() => tok.Encode("hello world", new EncodingOptions { Truncation = true, MaxLength = 1, AddSpecialTokens = true }));
        var truncTiny = tok.Encode("hello world", new EncodingOptions { Truncation = true, MaxLength = 2, AddSpecialTokens = true });
        Assert.Equal(new[] { "[CLS]", "[SEP]" }, truncTiny.Tokens);

        // Decode with core special tokens
        Assert.Equal("hello world", tok.Decode(lp.TokenIds, skipSpecialTokens: true));
        Assert.Equal("[PAD] [PAD] [CLS] hello world [SEP]", tok.Decode(lp.TokenIds, skipSpecialTokens: false));

        // Decode after mutating AdditionalSpecialTokens in place
        special.AdditionalSpecialTokens.Add("foo");
        var withFoo = tok.Encode("hello foo world");
        Assert.Equal("hello world", tok.Decode(withFoo.TokenIds, skipSpecialTokens: true));
        special.AdditionalSpecialTokens.Clear();

        // Batch encode & decode
        var batch = tok.EncodeBatch(new List<string> { "hello", "world bar" });
        Assert.Equal(2, batch.Count);
        var decodedBatch = tok.DecodeBatch(new List<List<int>> { batch[0].TokenIds, batch[1].TokenIds });
        Assert.Equal(new[] { "hello", "world bar" }, decodedBatch);

        // ConvertIdsToTokens with unknown ID
        var ids = tok.ConvertIdsToTokens(new List<int> { vocab.GetTokenId("hello"), 999999 });
        Assert.Equal(new[] { "hello", "[UNK]" }, ids);
    }

    [Fact]
    public void ModelBase_Parity_SerializeDeserializeAndApplyGradients()
    {
        var rng = new Random(123);
        int n = 4096;
        var dWeights = new double[n];
        var dGrads = new double[n];
        var fWeights = new float[n];
        var fGrads = new float[n];
        for (int i = 0; i < n; i++)
        {
            dWeights[i] = rng.NextDouble() * 20.0 - 10.0;
            dGrads[i] = rng.NextDouble() * 2.0 - 1.0;
            fWeights[i] = (float)dWeights[i];
            fGrads[i] = (float)dGrads[i];
        }

        // Double round-trip
        var dModel = new FlatVectorModel<double>(new Vector<double>(dWeights));
        byte[] dBytes;
        using (ModelPersistenceGuard.InternalOperation())
        {
            dBytes = dModel.Serialize();
        }

        var dRestored = new FlatVectorModel<double>(new Vector<double>(n));
        using (ModelPersistenceGuard.InternalOperation())
        {
            dRestored.Deserialize(dBytes);
        }

        Assert.Equal(dWeights, dRestored.GetParameters().ToArray());

        // Float round-trip
        var fModel = new FlatVectorModel<float>(new Vector<float>(fWeights));
        byte[] fBytes;
        using (ModelPersistenceGuard.InternalOperation())
        {
            fBytes = fModel.Serialize();
        }

        var fRestored = new FlatVectorModel<float>(new Vector<float>(n));
        using (ModelPersistenceGuard.InternalOperation())
        {
            fRestored.Deserialize(fBytes);
        }

        Assert.Equal(fWeights, fRestored.GetParameters().ToArray());

        // Truncated payload throws EndOfStreamException
        var truncated = new byte[dBytes.Length - 16];
        Array.Copy(dBytes, truncated, truncated.Length);
        using (ModelPersistenceGuard.InternalOperation())
        {
            Assert.Throws<EndOfStreamException>(() => dRestored.Deserialize(truncated));
        }

        // ApplyGradients parity (double & float)
        double dLr = 0.05;
        dModel.ApplyGradients(new Vector<double>(dGrads), dLr);
        var dUpdated = dModel.GetParameters();
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(dWeights[i] - dLr * dGrads[i], dUpdated[i], precision: 12);
        }

        float fLr = 0.05f;
        fModel.ApplyGradients(new Vector<float>(fGrads), fLr);
        var fUpdated = fModel.GetParameters();
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(fWeights[i] - fLr * fGrads[i], fUpdated[i], precision: 5);
        }
    }

    [Fact]
    public void WeightedSamplerBase_Parity_CumulativeProbabilitiesAndValidation()
    {
        var weights = new double[] { 1.0, 2.0, 3.0, 4.0 };
        var sampler = new TestWeightedSampler<double>(weights, seed: 7);
        var cdf = sampler.ExposedCumulative.AsSpan();
        Assert.Equal(4, cdf.Length);
        Assert.Equal(0.1, cdf[0], precision: 12);
        Assert.Equal(0.3, cdf[1], precision: 12);
        Assert.Equal(0.6, cdf[2], precision: 12);
        Assert.Equal(1.0, cdf[3], precision: 12);

        // Float weights
        var fSampler = new TestWeightedSampler<float>(new float[] { 0.5f, 1.5f }, seed: 7);
        Assert.Equal(0.25, fSampler.ExposedCumulative[0], precision: 12);
        Assert.Equal(1.0, fSampler.ExposedCumulative[1], precision: 12);

        // Updating weights updates CDF
        sampler.Weights = new double[] { 3.0, 1.0 };
        Assert.Equal(0.75, sampler.ExposedCumulative[0], precision: 12);
        Assert.Equal(1.0, sampler.ExposedCumulative[1], precision: 12);

        // Validation errors
        Assert.Throws<ArgumentException>(() => new TestWeightedSampler<double>(new double[] { 1.0, -0.5, 2.0 }));
        Assert.Throws<ArgumentException>(() => new TestWeightedSampler<double>(new double[] { 0.0, 0.0 }));
        Assert.Throws<ArgumentException>(() => new TestWeightedSampler<double>(Array.Empty<double>()));

        // CumulativeSearch boundary behavior
        var searchCdf = new double[] { 0.25, 0.5, 0.75, 1.0 };
        Assert.Equal(0, CumulativeSearch.FirstAtOrAbove(searchCdf.AsSpan(), 0.0));
        Assert.Equal(0, CumulativeSearch.FirstAtOrAbove(searchCdf.AsSpan(), 0.25));
        Assert.Equal(1, CumulativeSearch.FirstAtOrAbove(searchCdf.AsSpan(), 0.26));
        Assert.Equal(3, CumulativeSearch.FirstAtOrAbove(searchCdf.AsSpan(), 1.0));
        Assert.Equal(3, CumulativeSearch.FirstAtOrAbove(searchCdf.AsSpan(), 1.5));
    }

    [Fact]
    public void EvaluationTensorOps_Parity_ConfusionFiniteFirstIndexAndOrderStats()
    {
        var preds = new double[] { 1.0, 0.0, 1.0, 0.0, -0.0, double.NaN, 1.0 };
        var actuals = new double[] { 1.0, 1.0, 0.0, 0.0, 0.0, double.NaN, 1.0 };

        var (tp, tn, fp, fn) = EvaluationTensorOps<double>.BinaryConfusion(preds, actuals, 1.0);
        Assert.Equal((2, 3, 1, 1), (tp, tn, fp, fn));

        // NaN positive label compares equal to NaN
        var nanConf = EvaluationTensorOps<double>.BinaryConfusion(preds, actuals, double.NaN);
        Assert.Equal((1, 6, 0, 0), nanConf);

        // -0.0 equals +0.0
        var zeroConf = EvaluationTensorOps<double>.BinaryConfusion(preds, actuals, 0.0);
        Assert.Equal((2, 3, 1, 1), zeroConf);

        // ThresholdConfusion (NaN >= threshold is false)
        var thrConf = EvaluationTensorOps<double>.ThresholdConfusion(preds, actuals, 0.5);
        Assert.Equal((2, 3, 1, 1), thrConf);

        // FiniteSumAndCount
        var withNonFinite = new Tensor<double>(new double[] { 1.5, double.NaN, 2.5, double.PositiveInfinity, -1.0, double.NegativeInfinity }, new[] { 6 });
        var (sum, count) = EvaluationTensorOps<double>.FiniteSumAndCount(withNonFinite);
        Assert.Equal(3.0, sum, precision: 12);
        Assert.Equal(3, count);

        // FirstIndexOf
        Assert.Equal(2, EvaluationTensorOps<double>.FirstIndexOf(withNonFinite, 2.5));
        Assert.Equal(1, EvaluationTensorOps<double>.FirstIndexOf(withNonFinite, double.NaN));
        Assert.Equal(-1, EvaluationTensorOps<double>.FirstIndexOf(withNonFinite, 99.0));

        // OrderStatistics (NaN first, matching Array.Sort)
        var list = new List<double> { 5.0, 1.0, double.NaN, 3.0, 2.0 };
        var (lo, hi) = EvaluationTensorOps<double>.OrderStatistics(list, 0, 4);
        Assert.True(double.IsNaN(lo));
        Assert.Equal(5.0, hi);
        var (lo2, hi2) = EvaluationTensorOps<double>.OrderStatistics(list, 1, 3);
        Assert.Equal(1.0, lo2);
        Assert.Equal(3.0, hi2);
    }

    [Fact]
    public void TeacherModelBase_Parity_SoftmaxAndApplyTemperatureSoftmax()
    {
        var dTeacher = new TestTeacher<double>();
        var dLogits = new Vector<double>(new double[] { 100.0, 102.0, 99.0, 101.0 });
        var dP1 = dTeacher.InvokeSoftmax(dLogits, 2.0);
        var dP2 = dTeacher.InvokeApplyTemperatureSoftmax(dLogits, 2.0);

        double sum = 0;
        for (int i = 0; i < dLogits.Length; i++)
        {
            Assert.Equal(dP1[i], dP2[i], precision: 12);
            sum += dP1[i];
        }
        Assert.Equal(1.0, sum, precision: 12);

        // Independent reference: logits / T = [50, 51, 49.5, 50.5]; shifted by the max (51) the unnormalized
        // weights are [exp(-1), 1, exp(-1.5), exp(-0.5)]. The float logits [10, 12, 9, 11] / 2 give the same weights.
        var refWeights = new[] { Math.Exp(-1.0), 1.0, Math.Exp(-1.5), Math.Exp(-0.5) };
        double refTotal = refWeights[0] + refWeights[1] + refWeights[2] + refWeights[3];
        var refProbs = new double[4];
        for (int i = 0; i < 4; i++)
        {
            refProbs[i] = refWeights[i] / refTotal;
            Assert.Equal(refProbs[i], dP1[i], 1e-12);
            Assert.Equal(refProbs[i], dP2[i], 1e-12);
        }

        // Float parity
        var fTeacher = new TestTeacher<float>();
        var fLogits = new Vector<float>(new float[] { 10.0f, 12.0f, 9.0f, 11.0f });
        var fP1 = fTeacher.InvokeSoftmax(fLogits, 2.0);
        var fP2 = fTeacher.InvokeApplyTemperatureSoftmax(fLogits, 2.0);
        float fSum = 0;
        for (int i = 0; i < fLogits.Length; i++)
        {
            Assert.Equal((double)fP1[i], dP1[i], precision: 6);
            Assert.Equal(fP1[i], fP2[i], precision: 6);
            Assert.Equal(refProbs[i], (double)fP1[i], 1e-6);
            Assert.Equal(refProbs[i], (double)fP2[i], 1e-6);
            fSum += fP1[i];
        }
        Assert.Equal(1.0f, fSum, precision: 5);

        Assert.Throws<ArgumentOutOfRangeException>(() => dTeacher.InvokeSoftmax(dLogits, 0.0));
#pragma warning disable CS8625
        Assert.Throws<ArgumentNullException>(() => dTeacher.InvokeSoftmax(null, 1.0));
#pragma warning restore CS8625
    }

    [Fact]
    public void Benchmark_Wave3BaseClassHotpaths()
    {
        // 1. TokenizerBase (Encode w/ padding + Decode)
        var vocabWords = new List<string> { "[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]" };
        for (int i = 0; i < 200; i++) vocabWords.Add($"tok{i}");
        var tok = new WhitespaceTestTokenizer(new SimpleVocabulary(vocabWords), SpecialTokens.Bert());
        var text = string.Join(" ", vocabWords.GetRange(5, 64));
        var encOpts = new EncodingOptions
        {
            AddSpecialTokens = true,
            Padding = true,
            MaxLength = 128,
            PaddingSide = "right",
            ReturnAttentionMask = true,
            ReturnTokenTypeIds = true,
            ReturnPositionIds = true
        };
        var encoded = tok.Encode(text, encOpts);
        var tokEnc = Measure(() =>
        {
            for (int i = 0; i < 500; i++) _ = tok.Encode(text, encOpts);
        });
        var tokDec = Measure(() =>
        {
            for (int i = 0; i < 2000; i++) _ = tok.Decode(encoded.TokenIds, skipSpecialTokens: true);
        });

        // 2. ModelBase (Serialize, Deserialize, ApplyGradients on 65,536 doubles)
        var rng = new Random(42);
        int paramCount = 65536;
        var wArr = new double[paramCount];
        var gArr = new double[paramCount];
        for (int i = 0; i < paramCount; i++)
        {
            wArr[i] = rng.NextDouble();
            gArr[i] = rng.NextDouble() * 0.01;
        }
        var model = new FlatVectorModel<double>(new Vector<double>(wArr));
        var gradVec = new Vector<double>(gArr);
        byte[] serialized;
        using (ModelPersistenceGuard.InternalOperation())
        {
            serialized = model.Serialize();
        }
        var modSer = Measure(() =>
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                for (int i = 0; i < 10; i++) _ = model.Serialize();
            }
        });
        var modDes = Measure(() =>
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                for (int i = 0; i < 10; i++) model.Deserialize(serialized);
            }
        });
        var modGrad = Measure(() =>
        {
            for (int i = 0; i < 50; i++) model.ApplyGradients(gradVec, 0.01);
        });

        // 3. WeightedSamplerBase (CDF recomputation on 65,536 doubles)
        var samplerWeights = new double[65536];
        for (int i = 0; i < samplerWeights.Length; i++) samplerWeights[i] = rng.NextDouble() + 0.01;
        var sampler = new TestWeightedSampler<double>(samplerWeights, seed: 42);
        var sampCdf = Measure(() =>
        {
            for (int i = 0; i < 20; i++) sampler.Weights = samplerWeights;
        });

        // 4. EvaluationTensorOps (BinaryConfusion, ThresholdConfusion, FiniteSumAndCount, OrderStatistics)
        int evalN = 65536;
        var ePred = new double[evalN];
        var eAct = new double[evalN];
        for (int i = 0; i < evalN; i++)
        {
            ePred[i] = (i & 3) == 0 ? 1.0 : 0.0;
            eAct[i] = (i % 5) == 0 ? 1.0 : 0.0;
        }
        var eTensor = new Tensor<double>(ePred, new[] { evalN });
        var bootList = new List<double>(1000);
        for (int i = 0; i < 1000; i++) bootList.Add(rng.NextDouble());

        var evalBin = Measure(() =>
        {
            for (int i = 0; i < 50; i++) _ = EvaluationTensorOps<double>.BinaryConfusion(ePred, eAct, 1.0);
        });
        var evalThr = Measure(() =>
        {
            for (int i = 0; i < 50; i++) _ = EvaluationTensorOps<double>.ThresholdConfusion(ePred, eAct, 0.5);
        });
        var evalFin = Measure(() =>
        {
            for (int i = 0; i < 50; i++) _ = EvaluationTensorOps<double>.FiniteSumAndCount(eTensor);
        });
        var evalOrd = Measure(() =>
        {
            for (int i = 0; i < 200; i++) _ = EvaluationTensorOps<double>.OrderStatistics(bootList, 25, 975);
        });

        // 5. TeacherModelBase (Softmax & ApplyTemperatureSoftmax on 32,768 floats)
        var fTeacher = new TestTeacher<float>();
        var logitArr = new float[32768];
        for (int i = 0; i < logitArr.Length; i++) logitArr[i] = (float)(rng.NextDouble() * 10.0 - 5.0);
        var logitVec = new Vector<float>(logitArr);
        var teachSoft = Measure(() =>
        {
            for (int i = 0; i < 50; i++) _ = fTeacher.InvokeSoftmax(logitVec, 2.0);
        });
        var teachApply = Measure(() =>
        {
            for (int i = 0; i < 20; i++) _ = fTeacher.InvokeApplyTemperatureSoftmax(logitVec, 2.0);
        });

        // Untimed validation of every benchmarked workload against independent references.
        // 1. Tokenizer: [CLS] tok0..tok63 [SEP] then 62 [PAD]; mask 1 for the 66 real tokens; decode skips specials.
        var expectedTokens = new List<string> { "[CLS]" };
        for (int i = 0; i < 64; i++) expectedTokens.Add($"tok{i}");
        expectedTokens.Add("[SEP]");
        while (expectedTokens.Count < 128) expectedTokens.Add("[PAD]");
        var reEncoded = tok.Encode(text, encOpts);
        Assert.Equal(expectedTokens, reEncoded.Tokens);
        Assert.Equal(128, reEncoded.TokenIds.Count);
        for (int i = 0; i < 128; i++)
        {
            Assert.Equal(i < 66 ? 1 : 0, reEncoded.AttentionMask[i]);
            Assert.Equal(i, reEncoded.PositionIds[i]);
            Assert.Equal(0, reEncoded.TokenTypeIds[i]);
        }
        Assert.Equal(5, reEncoded.TokenIds[1]);
        Assert.Equal(5 + 63, reEncoded.TokenIds[64]);
        Assert.Equal(text, tok.Decode(reEncoded.TokenIds, skipSpecialTokens: true));

        // 2. ModelBase: deserialize restores the serialized weights bit-for-bit; one gradient step is w - lr * g.
        var checkModel = new FlatVectorModel<double>(new Vector<double>(paramCount));
        using (ModelPersistenceGuard.InternalOperation())
        {
            checkModel.Deserialize(serialized);
        }
        Assert.Equal(wArr, checkModel.GetParameters().ToArray());
        checkModel.ApplyGradients(gradVec, 0.01);
        var stepped = checkModel.GetParameters();
        for (int i = 0; i < paramCount; i++)
        {
            Assert.Equal(wArr[i] - 0.01 * gArr[i], stepped[i], 1e-12);
        }

        // 3. Weighted sampler CDF: brute-force running sum / total.
        double wTotal = 0;
        for (int i = 0; i < samplerWeights.Length; i++) wTotal += samplerWeights[i];
        var benchCdf = sampler.ExposedCumulative;
        Assert.Equal(samplerWeights.Length, benchCdf.Length);
        double running = 0;
        for (int i = 0; i < samplerWeights.Length; i++)
        {
            running += samplerWeights[i];
            Assert.Equal(running / wTotal, benchCdf[i], 1e-9);
        }
        Assert.Equal(1.0, benchCdf[samplerWeights.Length - 1], 1e-12);

        // 4. Evaluation ops: brute-force confusion counts, finite sum/count, and sorted order statistics.
        int refTp = 0, refTn = 0, refFp = 0, refFn = 0;
        for (int i = 0; i < evalN; i++)
        {
            bool p = ePred[i] == 1.0;
            bool a = eAct[i] == 1.0;
            if (p && a) refTp++;
            else if (!p && !a) refTn++;
            else if (p) refFp++;
            else refFn++;
        }
        Assert.True(refTp > 0 && refTn > 0 && refFp > 0 && refFn > 0);
        Assert.Equal((refTp, refTn, refFp, refFn), EvaluationTensorOps<double>.BinaryConfusion(ePred, eAct, 1.0));
        Assert.Equal((refTp, refTn, refFp, refFn), EvaluationTensorOps<double>.ThresholdConfusion(ePred, eAct, 0.5));
        var (benchSum, benchCount) = EvaluationTensorOps<double>.FiniteSumAndCount(eTensor);
        Assert.Equal(evalN / 4.0, benchSum, 1e-9);
        Assert.Equal(evalN, benchCount);
        var sortedBoot = bootList.ToArray();
        Array.Sort(sortedBoot);
        var (benchLo, benchHi) = EvaluationTensorOps<double>.OrderStatistics(bootList, 25, 975);
        Assert.Equal(sortedBoot[25], benchLo);
        Assert.Equal(sortedBoot[975], benchHi);

        // 5. Teacher softmax: double-precision reference exp((x - max) / T) / sum.
        double logitMax = double.NegativeInfinity;
        for (int i = 0; i < logitArr.Length; i++) logitMax = Math.Max(logitMax, logitArr[i]);
        var refSoft = new double[logitArr.Length];
        double refSoftSum = 0;
        for (int i = 0; i < logitArr.Length; i++)
        {
            refSoft[i] = Math.Exp((logitArr[i] - logitMax) / 2.0);
            refSoftSum += refSoft[i];
        }
        var benchSoft = fTeacher.InvokeSoftmax(logitVec, 2.0);
        var benchApply = fTeacher.InvokeApplyTemperatureSoftmax(logitVec, 2.0);
        for (int i = 0; i < logitArr.Length; i++)
        {
            double expected = refSoft[i] / refSoftSum;
            Assert.Equal(expected, benchSoft[i], 1e-8);
            Assert.Equal(expected, benchApply[i], 1e-8);
        }

        _output.WriteLine($"BENCH_RESULT|TokenizerEncodePad(500x,128)|{tokEnc.MedianMs:F3} ms|{tokEnc.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TokenizerDecode(2000x,128)|{tokDec.MedianMs:F3} ms|{tokDec.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ModelBaseSerialize(10x,64K)|{modSer.MedianMs:F3} ms|{modSer.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ModelBaseDeserialize(10x,64K)|{modDes.MedianMs:F3} ms|{modDes.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ModelBaseApplyGradients(50x,64K)|{modGrad.MedianMs:F3} ms|{modGrad.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|WeightedSamplerCdf(20x,64K)|{sampCdf.MedianMs:F3} ms|{sampCdf.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|EvalBinaryConfusion(50x,64K)|{evalBin.MedianMs:F3} ms|{evalBin.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|EvalThresholdConfusion(50x,64K)|{evalThr.MedianMs:F3} ms|{evalThr.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|EvalFiniteSumAndCount(50x,64K)|{evalFin.MedianMs:F3} ms|{evalFin.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|EvalOrderStatistics(200x,1K)|{evalOrd.MedianMs:F3} ms|{evalOrd.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TeacherSoftmaxFloat(50x,32K)|{teachSoft.MedianMs:F3} ms|{teachSoft.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TeacherApplyTempSoftmax(20x,32K)|{teachApply.MedianMs:F3} ms|{teachApply.AllocBytes:N0} B");
    }
}
