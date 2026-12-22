using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

/// <summary>
/// The eager (tape) moment state of a gradient-based optimizer: written at the element type's own width, and carried
/// beside the optimizer payload when it is too large for one array (AdamW's two moments pass 2 GB at a few hundred
/// million parameters). The inline limit is lowered for the test's own flow so a small optimizer takes the same path.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class OptimizerMomentStateCheckpointTests
{
    private const int Length = 1000;
    private const string V1Marker = "AiDotNet.GradientTapeOptimizerState.v1";
    private const string V2Marker = "AiDotNet.GradientTapeOptimizerState.v2";
    private const string V3Marker = "AiDotNet.GradientTapeOptimizerState.v3";

    [Fact]
    public void MomentStateOverTheInlineLimit_TravelsOutOfBand_AndRestoresBitExactly()
    {
        RunOnCpu(() =>
        {
            var (original, param) = Trained<float>(steps: 3);
            byte[] reference = original.Serialize();

            Checkpoint<float, Matrix<float>, Vector<float>> checkpoint;
            using (OutOfBandFusedPlanState.OverrideInlineLimit(1024))
                checkpoint = new Checkpoint<float, Matrix<float>, Vector<float>>(
                    new object(), original, epoch: 0, step: 3, new Dictionary<string, float>());

            var blocks = checkpoint.OutOfBandOptimizerBlocks;
            Assert.NotNull(blocks);
            Assert.Single(blocks);
            // Two float moments of Length elements left the payload; what stayed inline is smaller than either.
            Assert.True(blocks[0].Length > 2L * Length * sizeof(float));
            Assert.True(checkpoint.OptimizerData.Length <= reference.Length - 2 * Length * sizeof(float),
                $"the inline payload kept {checkpoint.OptimizerData.Length} of {reference.Length} bytes");
            Assert.Equal(blocks[0].Length,
                Convert.ToInt64(checkpoint.OptimizerState[Checkpoint<float, Matrix<float>, Vector<float>>.OutOfBandFusedStateLengthKey]));

            var restored = Optimizer<float>();
            checkpoint.RestoreOptimizer(restored);
            Assert.Equal(reference, restored.Serialize());

            // And it carries on exactly where the original would have.
            var restoredParam = new Tensor<float>(new[] { Length }, new Vector<float>(param.ToArray()));
            for (int step = 4; step <= 5; step++)
            {
                Step(original, param, Grad<float>(step));
                Step(restored, restoredParam, Grad<float>(step));
            }
            Assert.Equal(param.ToArray(), restoredParam.ToArray());
        });
    }

    [Fact]
    public void OutOfBandMomentState_WithoutItsBlock_IsRefused()
    {
        RunOnCpu(() =>
        {
            var (original, _) = Trained<float>(steps: 2);
            byte[] payload;
            using (OutOfBandFusedPlanState.OverrideInlineLimit(1024))
            using (OutOfBandFusedPlanState.BeginCapture())
                payload = original.Serialize();

            var target = Optimizer<float>();
            byte[] before = target.Serialize();
            var ex = Assert.Throws<InvalidOperationException>(() => target.Deserialize(payload));
            Assert.Contains("outside this payload", ex.Message);
            Assert.Equal(before, target.Serialize());
        });
    }

    [Fact]
    public void SerializeWithoutACaptureScope_KeepsTheMomentStateInline()
    {
        RunOnCpu(() =>
        {
            var (original, _) = Trained<float>(steps: 2);
            using (OutOfBandFusedPlanState.OverrideInlineLimit(1))
            {
                byte[] payload = original.Serialize();
                Assert.True(payload.Length > 2 * Length * sizeof(float));
                var restored = Optimizer<float>();
                restored.Deserialize(payload);
                Assert.Equal(payload, restored.Serialize());
            }
        });
    }

    [Fact]
    public void NativeWidth_Float_IsFourBytesPerElement_AndRoundTripsBitExactly()
    {
        RunOnCpu(() =>
        {
            var (original, param) = Trained<float>(steps: 3);
            byte[] payload = original.Serialize();
            var table = ParseTapeSection(payload);
            Assert.Equal(V3Marker, table.Marker);
            Assert.Equal(sizeof(float), table.ElementWidth);

            // The two moments at 4 bytes each, not 8: the table is under 2 x Length x 8 bytes.
            Assert.InRange(table.Table.Length, 2 * Length * sizeof(float), 2 * Length * sizeof(double) - 1);

            var restored = Optimizer<float>();
            restored.Deserialize(payload);
            Assert.Equal(payload, restored.Serialize());
            AssertSameTrajectory(original, param, restored);
        });
    }

    [Fact]
    public void NativeWidth_Double_IsEightBytesPerElement_AndRoundTripsBitExactly()
    {
        RunOnCpu(() =>
        {
            var (original, param) = Trained<double>(steps: 3);
            byte[] payload = original.Serialize();
            var table = ParseTapeSection(payload);
            Assert.Equal(V3Marker, table.Marker);
            Assert.Equal(sizeof(double), table.ElementWidth);

            var restored = Optimizer<double>();
            restored.Deserialize(payload);
            Assert.Equal(payload, restored.Serialize());
            AssertSameTrajectory(original, param, restored);
        });
    }

    [Theory]
    [InlineData(V1Marker)]
    [InlineData(V2Marker)]
    public void OldFormatPayload_StillRestores(string marker)
    {
        RunOnCpu(() =>
        {
            var (original, param) = Trained<float>(steps: 3);
            byte[] current = original.Serialize();
            byte[] legacy = ToLegacyFormat(current, marker);
            Assert.NotEqual(current, legacy);
            Assert.Equal(marker, ParseTapeSectionMarker(legacy));

            var restored = Optimizer<float>();
            restored.Deserialize(legacy);
            // float -> double -> float is exact, so all the old format carries comes back bit for bit. It has no
            // per-parameter step counts, which the current format would add.
            Assert.Equal(legacy, ToLegacyFormat(restored.Serialize(), marker));
            AssertSameTrajectory(original, param, restored);
        });
    }

    [Fact]
    public void OldFormatPayload_ThroughACheckpointWithNoOutOfBandBlocks_StillRestores()
    {
        RunOnCpu(() =>
        {
            var (original, param) = Trained<float>(steps: 2);
            byte[] legacy = ToLegacyFormat(original.Serialize(), V1Marker);
            var checkpoint = new Checkpoint<float, Matrix<float>, Vector<float>>(
                new object(), Optimizer<float>(), epoch: 0, step: 0, new Dictionary<string, float>())
            {
                OptimizerData = legacy,
            };
            checkpoint.OutOfBandOptimizerBlocks = null;

            var restored = Optimizer<float>();
            checkpoint.RestoreOptimizer(restored);
            Assert.Equal(legacy, ToLegacyFormat(restored.Serialize(), V1Marker));
            AssertSameTrajectory(original, param, restored);
        });
    }

    [Fact]
    public void CaptureScope_NumbersSeveralBlocks_AndASupplyScopeReturnsThemByIndex()
    {
        var first = FusedPlanStateBuffer.FromBytes(Enumerable.Range(0, 40).Select(i => (byte)i).ToArray());
        var second = FusedPlanStateBuffer.FromBytes(Enumerable.Range(0, 70).Select(i => (byte)(255 - i)).ToArray());
        var small = FusedPlanStateBuffer.FromBytes(new byte[8]);

        IReadOnlyList<FusedPlanStateBuffer> captured;
        using (OutOfBandFusedPlanState.OverrideInlineLimit(16))
        using (var capture = OutOfBandFusedPlanState.BeginCapture())
        {
            Assert.True(OutOfBandFusedPlanState.TryDivert(first, out int a));
            Assert.False(OutOfBandFusedPlanState.TryDivert(small, out int skipped));
            Assert.True(OutOfBandFusedPlanState.TryDivert(second, out int b));
            Assert.Equal(0, a);
            Assert.Equal(-1, skipped);
            Assert.Equal(1, b);
            captured = capture.CapturedBlocks.ToArray();
        }
        Assert.Equal(new[] { first, second }, captured);

        using (OutOfBandFusedPlanState.BeginSupplyBlocks(captured))
        {
            Assert.Same(first, OutOfBandFusedPlanState.TakeSupplied());
            Assert.Same(first, OutOfBandFusedPlanState.TakeSupplied(0));
            Assert.Same(second, OutOfBandFusedPlanState.TakeSupplied(1));
            Assert.Null(OutOfBandFusedPlanState.TakeSupplied(2));
            Assert.Null(OutOfBandFusedPlanState.TakeSupplied(-1));
        }

        // A single supplied block (what a checkpoint written before blocks could be several carries) is block 0.
        using (OutOfBandFusedPlanState.BeginSupply(second))
        {
            Assert.Same(second, OutOfBandFusedPlanState.TakeSupplied(0));
            Assert.Null(OutOfBandFusedPlanState.TakeSupplied(1));
        }
        Assert.Null(OutOfBandFusedPlanState.TakeSupplied(0));
    }

    private static void RunOnCpu(Action body)
    {
        var saved = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try { body(); }
        finally { AiDotNetEngine.Current = saved; }
    }

    [Fact]
    public void ParameterThatMissedSteps_KeepsItsOwnStepCountAcrossACheckpoint()
    {
        RunOnCpu(() =>
        {
            var (original, original2, both) = TrainedWithMissedSteps();
            byte[] payload = both.Serialize();
            var restored = Optimizer<double>();
            restored.Deserialize(payload);
            Assert.Equal(payload, restored.Serialize());

            var copies = new[] { Copy(original), Copy(original2) };
            for (int step = 5; step <= 8; step++)
            {
                // Step 6 misses the first parameter this time.
                StepBoth(both, new[] { original, original2 }, step, step == 6 ? 0 : -1);
                StepBoth(restored, copies, step, step == 6 ? 0 : -1);
            }

            Assert.Equal(original.ToArray(), copies[0].ToArray());
            Assert.Equal(original2.ToArray(), copies[1].ToArray());
            Assert.Equal(both.Serialize(), restored.Serialize());
        });
    }

    [Theory]
    [InlineData(V1Marker)]
    [InlineData(V2Marker)]
    public void OldFormatPayload_GivesEveryParameterTheSavedStep(string marker)
    {
        RunOnCpu(() =>
        {
            // The payload was written after 4 steps, two of which the second parameter missed. An old one has only the 4.
            var (first, second, both) = TrainedWithMissedSteps();
            double m = 0, v = 0, w = second[0];
            for (int step = 1; step <= 4; step++)
            {
                if (step is 2 or 3) continue;
                double past = Grad<double>(step + 50)[0];
                m = 0.9 * m + 0.1 * past;
                v = 0.999 * v + 0.001 * past * past;
            }

            var restored = Optimizer<double>();
            restored.Deserialize(ToLegacyFormat(both.Serialize(), marker));
            StepBoth(restored, new[] { first, second }, step: 5, missing: -1);

            double g = Grad<double>(55)[0];
            m = 0.9 * m + 0.1 * g;
            v = 0.999 * v + 0.001 * g * g;
            w -= 1e-2 * 0.05 * w;
            w -= 1e-2 * (m / (1 - Math.Pow(0.9, 5))) / (Math.Sqrt(v / (1 - Math.Pow(0.999, 5))) + 1e-8);
            Assert.Equal(w, second[0], 12);
        });
    }

    private static Tensor<double> Copy(Tensor<double> source) => new(new[] { Length }, new Vector<double>(source.ToArray()));

    // Steps 1 to 4 over two parameters; the second gets no gradient on steps 2 and 3.
    private static (Tensor<double> First, Tensor<double> Second, AdamWOptimizer<double, Matrix<double>, Vector<double>> Optimizer)
        TrainedWithMissedSteps()
    {
        var first = Grad<double>(1000);
        var second = Grad<double>(1001);
        var optimizer = Optimizer<double>();
        for (int step = 1; step <= 4; step++) StepBoth(optimizer, new[] { first, second }, step, step is 2 or 3 ? 1 : -1);
        return (first, second, optimizer);
    }

    private static void StepBoth(
        AdamWOptimizer<double, Matrix<double>, Vector<double>> optimizer, Tensor<double>[] parameters, int step, int missing)
    {
        var gradients = new Dictionary<Tensor<double>, Tensor<double>>();
        for (int i = 0; i < parameters.Length; i++)
            if (i != missing) gradients[parameters[i]] = Grad<double>(step + 50 * i);
        optimizer.Step(new TapeStepContext<double>(parameters, gradients, 0.0));
    }

    private static AdamWOptimizer<T, Matrix<T>, Vector<T>> Optimizer<T>()
        => new(null, new AdamWOptimizerOptions<T, Matrix<T>, Vector<T>>
        {
            InitialLearningRate = 1e-2,
            WeightDecay = 0.05,
            EnableGradientClipping = false,
        });

    private static Tensor<T> Grad<T>(int step)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var rng = new Random(100 + step);
        var values = new T[Length];
        for (int i = 0; i < Length; i++) values[i] = ops.FromDouble((rng.NextDouble() * 2 - 1) * 0.5);
        return new Tensor<T>(new[] { Length }, new Vector<T>(values));
    }

    private static void Step<T>(AdamWOptimizer<T, Matrix<T>, Vector<T>> optimizer, Tensor<T> param, Tensor<T> grad)
        => optimizer.Step(new TapeStepContext<T>(
            parameters: new[] { param },
            gradients: new Dictionary<Tensor<T>, Tensor<T>> { [param] = grad },
            loss: AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>().Zero));

    private static (AdamWOptimizer<T, Matrix<T>, Vector<T>> Optimizer, Tensor<T> Param) Trained<T>(int steps)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var rng = new Random(1);
        var values = new T[Length];
        for (int i = 0; i < Length; i++) values[i] = ops.FromDouble(rng.NextDouble() * 2 - 1);
        var param = new Tensor<T>(new[] { Length }, new Vector<T>(values));
        var optimizer = Optimizer<T>();
        for (int step = 1; step <= steps; step++) Step(optimizer, param, Grad<T>(step));
        return (optimizer, param);
    }

    private static void AssertSameTrajectory<T>(
        AdamWOptimizer<T, Matrix<T>, Vector<T>> original, Tensor<T> param, AdamWOptimizer<T, Matrix<T>, Vector<T>> restored)
    {
        var restoredParam = new Tensor<T>(new[] { Length }, new Vector<T>(param.ToArray()));
        for (int step = 10; step <= 11; step++)
        {
            Step(original, param, Grad<T>(step));
            Step(restored, restoredParam, Grad<T>(step));
        }
        Assert.Equal(param.ToArray(), restoredParam.ToArray());
    }

    /// <summary>The v3 tape section of a payload: where it starts, its element width and its inline table.</summary>
    private sealed class TapeSection
    {
        public string Marker = string.Empty;
        public int MarkerStart;
        public byte[] TapeStepBytes = Array.Empty<byte>();
        public int ElementWidth;
        public byte[] Table = Array.Empty<byte>();
        public int End;
    }

    private static int FindMarker(byte[] payload, out string marker)
    {
        foreach (var candidate in new[] { V3Marker, V2Marker, V1Marker })
        {
            var needle = new byte[candidate.Length + 1];
            needle[0] = (byte)candidate.Length;
            Encoding.UTF8.GetBytes(candidate, 0, candidate.Length, needle, 1);
            for (int i = 0; i + needle.Length <= payload.Length; i++)
            {
                int j = 0;
                while (j < needle.Length && payload[i + j] == needle[j]) j++;
                if (j == needle.Length)
                {
                    marker = candidate;
                    return i;
                }
            }
        }
        throw new InvalidOperationException("No tape-state section in the payload.");
    }

    private static string ParseTapeSectionMarker(byte[] payload)
    {
        FindMarker(payload, out string marker);
        return marker;
    }

    private static TapeSection ParseTapeSection(byte[] payload)
    {
        var section = new TapeSection { MarkerStart = FindMarker(payload, out string marker), Marker = marker };
        Assert.Equal(V3Marker, marker);
        using var stream = new MemoryStream(payload);
        using var reader = new BinaryReader(stream);
        stream.Position = section.MarkerStart;
        reader.ReadString();
        long tapeStart = stream.Position;
        int tapeSteps = reader.ReadInt32();
        for (int i = 0; i < tapeSteps; i++)
        {
            reader.ReadString();
            reader.ReadInt32();
        }
        section.TapeStepBytes = payload.Skip((int)tapeStart).Take((int)(stream.Position - tapeStart)).ToArray();
        reader.ReadInt32();                                     // steps missed by a parameter not listed
        int counts = reader.ReadInt32();
        for (int i = 0; i < 2 * counts; i++) reader.ReadInt32(); // parameter index, missed steps
        section.ElementWidth = reader.ReadInt32();
        int tableLength = reader.ReadInt32();
        Assert.True(tableLength >= 0, "the table is out of band");
        section.Table = reader.ReadBytes(tableLength);
        section.End = (int)stream.Position;
        return section;
    }

    /// <summary>
    /// Rewrites a current payload the way earlier versions wrote it, without the per-parameter step counts. v2 is
    /// otherwise the same; v1 has the tensor table inline with no width or length prefix and every element an 8-byte
    /// double. Everything around the section is kept.
    /// </summary>
    private static byte[] ToLegacyFormat(byte[] payload, string marker)
    {
        var section = ParseTapeSection(payload);

        using var output = new MemoryStream();
        using (var writer = new BinaryWriter(output, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(payload, 0, section.MarkerStart);
            writer.Write(marker);
            writer.Write(section.TapeStepBytes);
            if (marker == V2Marker)
            {
                int counts = section.End - sizeof(int) - sizeof(int) - section.Table.Length;
                writer.Write(payload, counts, payload.Length - counts);
                writer.Flush();
                return output.ToArray();
            }

            using var tableStream = new MemoryStream(section.Table);
            using var table = new BinaryReader(tableStream);
            int fields = table.ReadInt32();
            writer.Write(fields);
            for (int f = 0; f < fields; f++)
            {
                writer.Write(table.ReadString());
                int entries = table.ReadInt32();
                writer.Write(entries);
                for (int e = 0; e < entries; e++)
                {
                    writer.Write(table.ReadInt32());            // parameter index
                    int rank = table.ReadInt32();
                    writer.Write(rank);
                    for (int d = 0; d < rank; d++) writer.Write(table.ReadInt32());
                    int length = table.ReadInt32();
                    writer.Write(length);
                    for (int i = 0; i < length; i++) writer.Write(section.ElementWidth == sizeof(float) ? table.ReadSingle() : table.ReadDouble());
                }
            }
            Assert.Equal(tableStream.Length, tableStream.Position);

            writer.Write(payload, section.End, payload.Length - section.End);
        }
        return output.ToArray();
    }
}
