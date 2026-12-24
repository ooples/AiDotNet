using System;
using System.Linq;
using AiDotNet.Audio.Speaker;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>pyannote's segmentation network, loss and pipeline against the authors' code.</summary>
public class PyAnnotePaperTests
{
    private static double[] Weights(string name, int[] shape)
    {
        var values = BandSplitRNNReference.Weight(name, shape.Aggregate(1, (a, b) => a * b), name.Contains("norm") && name.EndsWith("weight", StringComparison.Ordinal));
        return name.Contains("_hz_") ? values.Select(v => (v * 1000) + 400).ToArray() : values;
    }

    [Fact]
    public void Network_MatchesTheAuthorsOutputAndGradients()
    {
        var layer = new PyanNetLayer<double>(16000, 8, 5, 2, 6, 7, 0);
        layer.LoadTorchWeights(new TorchStateDictLoader<double>((name, shape) => Weights(name.Replace("0.filterbank.", "0."), shape), AiDotNetEngine.Current));
        var x = new Tensor<double>(new[] { 2, 2600 });
        for (int t = 0; t < 2600; t++)
        {
            x[0, t] = (.4 * Math.Sin(.05 * t)) + (.2 * Math.Sin((.7 * t) + 1) * Math.Cos(.01 * t));
            x[1, t] = (.3 * Math.Sin((.11 * t) + .2)) + (.2 * Math.Sin(1.3 * t));
        }

        double[] expected =
        {
            -2.01592913409727, -1.9117668918554445, -1.8401148622558317, -1.836167167019053, -1.935487543803129, -2.011125090276424, -2.0991051837852805,
            -2.015862830192022, -1.9114355044609337, -1.8398636558288286, -1.8360952190145634, -1.935923925967527, -2.011205574258378, -2.09939438715604,
            -2.015909793598127, -1.911703255454215, -1.8400691218812217, -1.8361472282491125, -1.935568374523423, -2.0111551282991393, -2.0991601570604446,
            -2.0158704240833196, -1.9114591228857674, -1.8398804252766587, -1.8361029256811547, -1.9358941936924239, -2.011193333872041, -2.0993742454399085,
        };
        using var tape = new GradientTape<double>();
        var y = layer.Forward(x);
        Assert.Equal(new[] { 2, 6, 7 }, y.Shape.ToArray());
        Assert.Equal(6, PyanNetLayer<double>.Frames(2600));
        for (int i = 0; i < expected.Length; i++) Assert.InRange(y[i / 14, i / 7 % 2 * 5, i % 7] - expected[i], -1e-11, 1e-11);

        var shares = new Tensor<double>(new[] { 2, 6, 7 });
        for (int i = 0; i < shares.Length; i++) shares[i / 42, i / 7 % 6, i % 7] = Math.Pow(Math.Sin(1 + (.7 * (i / 7 % 6)) + (1.3 * (i % 7)) + (i / 42)), 2);
        var loss = new PowersetDiarizationLoss<double>(new SpeakerPowerset(3)).ComputeTapeLoss(y, shares);
        Assert.InRange(loss.ToArray()[0] - 6.815668031742274, -1e-10, 1e-10);

        // By the authors' names, in the order the layer registers them: two filter tensors, four gains and four offsets, two kernels
        // and their biases, then four each of the LSTMs' weights and biases, three dense weights and biases.
        var parameters = layer.GetTrainableParameters().ToArray();
        Assert.Equal(36, parameters.Length);
        var gradients = tape.ComputeGradients(loss, sources: parameters);
        void Norm(int at, double norm) => Assert.InRange(Math.Sqrt(gradients[parameters[at]].ToArray().Sum(g => g * g)) / norm, 1 - 1e-6, 1 + 1e-6);
        Norm(0, 3.4562702866907034e-07);
        Norm(1, 8.090608406078419e-07);
        Norm(2, 1.7977207301469917e-06);
        Norm(9, 6.841452070091278e-06);
        Norm(10, 0.0002622585596742286);
        Norm(14, 8.953842636046737e-05);
        Norm(21, 2.073315830971128e-05);
        Norm(27, 1.1845419660214124e-05);
        Norm(30, 0.0004339227342459041);
        Norm(35, 0.16277204831967299);
    }

    [Fact]
    public void Loss_PutsTheSpeakersInTheBestOrder()
    {
        var powerset = new SpeakerPowerset(3);
        Assert.Equal(new[] { "", "0", "1", "2", "01", "02", "12" }, powerset.Sets.Select(set => string.Concat(set)));
        Assert.Equal(new[] { 0, 2, 6, 4 }, new[] { new double[] { 0, 0, 0 }, new double[] { 0, 1, 0 }, new double[] { 0, 1, 1 }, new double[] { 1, 1, 1 } }
            .Select(row => powerset.Encode(s => row[s])));
        const int frames = 12;
        var y = new Tensor<double>(new[] { 2, frames, 7 });
        var labels = new Tensor<double>(new[] { 2, frames, 3 });
        for (int b = 0; b < 2; b++)
        {
            for (int f = 0; f < frames; f++)
            {
                var scores = Enumerable.Range(0, 7).Select(c => 2 * Math.Sin((1.7 * f * (c + 1)) + (.9 * c) + b)).ToArray();
                double all = Math.Log(scores.Sum(Math.Exp));
                for (int c = 0; c < 7; c++) y[b, f, c] = scores[c] - all;
                var talking = powerset.Decode(scores)[0];
                for (int s = 0; s < 3; s++) labels[b, f, (s + 1 + b) % 3] = talking[s] == ((f + s) % 5 != 0) ? 1 : 0;
            }
        }

        var loss = new PowersetDiarizationLoss<double>(powerset);
        Assert.InRange(loss.ComputeTapeLoss(y, labels).ToArray()[0] - 2.0421438826259037, -1e-12, 1e-12);
        Assert.Throws<ArgumentException>(() => loss.ComputeTapeLoss(y, new Tensor<double>(new[] { 2, 3 })));
    }

    // 42 chunks of 40 frames, 8 apart; every chunk numbers the three voices in its own order, and one of them is rare.
    private static (bool[][][] Active, double[]?[][] Voices) Chunks()
    {
        var active = Enumerable.Range(0, 42).Select(c => Enumerable.Range(0, 40).Select(f => Enumerable.Range(0, 3).Select(s =>
        {
            int voice = (s + (c * c)) % 3;
            return Math.Sin((.11 * ((c * 8) + f)) + (2.1 * voice)) > (voice < 2 ? .2 : .93);
        }).ToArray()).ToArray()).ToArray();
        var voices = active.Select((chunk, c) => Enumerable.Range(0, 3).Select(s => !chunk.Any(row => row[s]) ? null : Enumerable.Range(0, 8)
            .Select(i => Math.Cos((1.7 * ((s + (c * c)) % 3) * (i + 1)) + (.3 * i)) + (.35 * Math.Sin((12.9898 * ((c * 7) + s)) + (4.1 * i * i)))).ToArray()).ToArray()).ToArray();
        return (active, voices);
    }

    [Theory]
    [InlineData(0.7, 1, 10, "0121201200121201.001212012001212012001.1.01200121201200121.01.00121201200121201.001.1201200121201200121.01200121201200121201.0")]
    [InlineData(0.3, 1, 10, "0121201200121201.001202012000212012001.1.01200121201200121.01.00121201200121200.001.1201200121201200121.01200121201200121200.0")]
    [InlineData(0.3, 2, 2, "0010100100010100.000101001000101001000.0.00100010100100010.00.00010100100010100.000.0100100010100100010.00100010100100010100.0")]
    [InlineData(0.7, 4, 10, "0121231200121201.031212012301212312031.1.01230121231200121.01.33121201230121231.031.1201230121231203121.01233121231200121201.0")]
    public void Clusters_AreThoseOfTheAuthorsPipeline(double threshold, int fewest, int most, string expected)
    {
        var owners = PowersetDiarization.Cluster(Chunks().Voices, threshold, fewest, most).SelectMany(o => o).ToArray();
        var order = owners.Where(o => o >= 0).Distinct().ToList();
        Assert.Equal(expected, string.Concat(owners.Select(o => o < 0 ? "." : order.IndexOf(o).ToString())));
    }

    [Fact]
    public void Clusters_OfTwoVoicesStayTwo_WhenTwoSpeakersAreAskedFor()
    {
        var voices = new[] { new double[]?[] { new[] { 1.0, 0.0 }, new[] { 0.99, 0.141 } } };
        Assert.Equal(new[] { 0, 0 }, PowersetDiarization.Cluster(voices, 0.7, 1, 10)[0]);
        Assert.Equal(2, PowersetDiarization.Cluster(voices, 0.7, 2, 2)[0].Distinct().Count());
    }

    [Fact]
    public void Stitch_KeepsAllSpeech_WhenFewerSpeakersAreAllowed()
    {
        // One voice for ten frames, then another.
        var active = new[] { Enumerable.Range(0, 20).Select(f => new[] { f < 10, f >= 10, false }).ToArray() };
        var owners = PowersetDiarization.Stitch(active, new[] { 0 }, 1);
        var turn = Assert.Single(PowersetDiarization.Reconstruct(active, new[] { 0 }, owners, 20, 1));
        Assert.Equal((0, 0, 20), (turn.Speaker, turn.Start, turn.End));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Turns_AreThoseOfTheAuthorsPipeline(bool byVoice)
    {
        const string expected = "1:0-8 0:2-27 2:30-37 1:40-65 0:59-84 2:87-94 1:97-122 0:117-141 2:145-151 1:155-179 0:174-199 2:202-208 1:212-237 0:231-256 "
            + "2:259-266 1:269-294 0:288-313 2:316-323 1:326-351 0:345-368";
        var (active, voices) = Chunks();
        var starts = Enumerable.Range(0, 42).Select(c => 8 * c).ToArray();
        // Chunks that overlap by 32 frames also tell who is who without the voices, as long as nobody is silent for longer.
        var owners = byVoice ? PowersetDiarization.Cluster(voices, 0.7, 1, 10) : PowersetDiarization.Stitch(active, starts, 10);
        var turns = PowersetDiarization.Reconstruct(active, starts, owners, 368, 3);
        string Of(System.Collections.Generic.IEnumerable<PowersetDiarization.Turn> some) => string.Join(" ", some.Select(t => $"{t.Start}-{t.End}"));
        Assert.Equal(string.Join(" ", expected.Split(' ').Select(t => t.Split(':')[1])), Of(turns));
        if (byVoice)
            foreach (var speaker in turns.GroupBy(t => t.Speaker))
                Assert.Single(speaker.Select(t => expected.Split(' ').Single(e => e.EndsWith($":{t.Start}-{t.End}", StringComparison.Ordinal))[0]).Distinct());
        Assert.All(turns, t => Assert.InRange(t.Confidence, 0.4, 1));
    }

    [Fact]
    public void Pairs_AddUpToTheMost()
    {
        // Taking the largest first would give 9 + 1.
        Assert.Equal(new[] { 1, 0 }, SpeakerPowerset.Pair(new[] { new double[] { 9, 8 }, new double[] { 7, 1 } }, 2));
        Assert.Equal(new[] { -1, 0, -1 }, SpeakerPowerset.Pair(new[] { new double[] { 0, 3, 0 } }, 3));
        Assert.Equal(new[] { -1, -1 }, SpeakerPowerset.Pair(Array.Empty<double[]>(), 2));
    }

    internal static PyAnnote<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new PyAnnoteOptions
        {
            SincNetFilters = 8, LSTMHiddenSize = 6, NumLSTMLayers = 2, LinearDim = 8, ChunkDurationSeconds = 0.5, ChunkStepSeconds = 0.25, Seed = 5,
        }, changes);
        return new PyAnnote<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 8000, outputSize: 7), options);
    }

    private static Tensor<double> Voices(int samples, Func<int, (bool Low, bool High)> who)
    {
        var x = new Tensor<double>(new[] { samples });
        for (int n = 0; n < samples; n++)
        {
            var (low, high) = who(n);
            x[n] = (low ? .3 * Math.Sin(2 * Math.PI * 200 * n / 16000) : 0) + (high ? .3 * Math.Sin(2 * Math.PI * 2500 * n / 16000) : 0) + (.001 * Math.Sin(n * (n % 97)));
        }

        return x;
    }

    [Fact]
    public void Training_LearnsWhoTalks_AndDiarizeFindsTheTurns()
    {
        using var model = Create(("LearningRate", 0.01));
        // The low voice alone, both, the high voice alone, nobody: 2000 samples each.
        static (bool, bool) Who(int n) => (n / 2000 % 4 < 2, n / 2000 % 4 is 1 or 2);
        var x = Voices(8000, Who);
        int frames = PyanNetLayer<double>.Frames(8000);
        var labels = new Tensor<double>(new[] { 1, frames, 3 });
        for (int f = 0; f < frames; f++)
        {
            var (low, high) = Who((f * 270) + 495);
            // The labels' own numbering.
            labels[0, f, 2] = low ? 1 : 0;
            labels[0, f, 0] = high ? 1 : 0;
        }

        var batch = new Tensor<double>(x.ToArray(), new[] { 1, 8000 });
        Assert.Equal(new[] { 1, frames, 7 }, model.Predict(batch).Shape.ToArray());
        for (int i = 0; i < 400; i++) model.Train(batch, labels);
        var result = model.Diarize(x);
        Assert.Equal(2, result.NumSpeakers);
        Assert.Equal(2, result.Segments.Count);
        Assert.InRange(result.Segments[0].StartTime, 0, 0.05);
        Assert.InRange(result.Segments[0].EndTime, 0.22, 0.28);
        Assert.InRange(result.Segments[1].StartTime, 0.1, 0.15);
        Assert.InRange(result.Segments[1].EndTime, 0.35, 0.4);
        Assert.Single(result.OverlapRegions);

        using var copy = Assert.IsType<PyAnnote<double>>(model.DeepCopy());
        Assert.Equal(model.Predict(batch).ToArray(), copy.Predict(batch).ToArray());
        Assert.Empty(model.Diarize(new Tensor<double>(new[] { 0 })).Segments);

        // What each option of Diarize does to the same trained network.
        PyAnnote<double> With(string option, object value)
        {
            var other = Create((option, value));
            other.SetParameters(model.GetParameters());
            return other;
        }
        DiarizationResult<double> Changed(string option, object value)
        {
            using var other = With(option, value);
            return other.Diarize(x);
        }
        Assert.Equal(result.Segments.Select(s => s.EndTime), Changed("Seed", 6).Segments.Select(s => s.EndTime));
        Assert.Equal(1, Changed("MaxSpeakers", 1).NumSpeakers);
        Assert.Empty(Changed("MinSegmentDuration", 0.3).Segments);
        var alone = Changed("EnableOverlapDetection", false);
        Assert.Empty(alone.OverlapRegions);
        // One speaker at a time: nobody starts before the other has ended.
        for (int i = 1; i < alone.Segments.Count; i++) Assert.True(alone.Segments[i].StartTime >= alone.Segments[i - 1].EndTime - 0.02);
        double[] Times(DiarizationResult<double> r) => r.Segments.SelectMany(s => new[] { s.StartTime, s.EndTime }).ToArray();
        Assert.NotEqual(Times(result), Times(Changed("ChunkDurationSeconds", 0.3)));
        Assert.Throws<InvalidOperationException>(() => Changed("ChunkStepSeconds", 0.6));
        foreach (var (threshold, speakers) in new[] { (0.0, false), (2.0, true) })
        {
            // At a distance no two voices exceed everybody is one person, except those who talk at once.
            using var clustered = With("ClusteringThreshold", threshold);
            using var voices = new SpeakerEmbeddingExtractor<double>(new SpeakerEmbeddingOptions { SampleRate = 16000 });
            clustered.SetEmbedder(voices);
            var long1 = Voices(24000, Who);
            int count = clustered.Diarize(long1).NumSpeakers;
            Assert.True(speakers ? count <= 2 : count > 2, $"{count} speakers at threshold {threshold}");

            // Refining at that threshold does the same and leaves the settings alone.
            using var refined = With("ClusteringThreshold", 2.0 - threshold);
            refined.SetEmbedder(voices);
            string before = OptionsText.Of(refined.GetOptions());
            Assert.Equal(count, refined.RefineDiarization(long1, result, threshold).NumSpeakers);
            Assert.Equal(before, OptionsText.Of(refined.GetOptions()));
        }
        // Voices need a network that tells them apart.
        Assert.Throws<InvalidOperationException>(() => model.ExtractSpeakerEmbeddings(x, result));
        using var embedder = new SpeakerEmbeddingExtractor<double>(new SpeakerEmbeddingOptions { SampleRate = 16000 });
        model.SetEmbedder(embedder);
        Assert.Equal(1, model.Diarize(x, numSpeakers: 1).NumSpeakers);
        // Both talk for a quarter of a second only.
        Assert.Equal(result.SpeakerLabels.OrderBy(s => s), model.ExtractSpeakerEmbeddings(x, result).Keys.OrderBy(s => s));
    }
}
