using System;
using System.Linq;
using AiDotNet.Classification.TimeSeries;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// Reference checks for ROCKET (Dempster et al. 2020) and MiniRocket (Dempster et al. 2021) against the sktime /
/// scikit-learn implementations they are specified by.
/// </summary>
public class RocketReferenceTests
{
    private const double Tolerance = 1e-8;

    [Fact]
    [Trait("category", "unit")]
    public void Ridge_head_matches_scikit_learn_binary()
    {
        // make_pipeline(StandardScaler(with_mean=False), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))),
        // coefficients mapped back to the raw features (coef_ / scale_). n > p: the covariance route.
        var x = new Matrix<double>(new[,]
        {
            { 1.0, 2.0, 0.5, 3.0 }, { 2.0, 1.0, 1.5, 2.5 }, { 0.5, 0.3, 2.0, 1.0 }, { 3.0, 2.5, 0.1, 0.2 },
            { 1.5, 1.8, 1.1, 2.2 }, { 2.2, 0.4, 2.6, 0.9 }, { 0.9, 2.9, 0.7, 1.6 }
        });
        var y = new Vector<double>(new[] { 0.0, 1, 0, 1, 1, 0, 1 });
        var classes = new Vector<double>(new[] { 0.0, 1.0 });

        var parameters = RidgeClassifierCv<double>.Fit(x, y, classes, RidgeClassifierCv<double>.DefaultAlphas);

        // alpha_ = 46.41588833612773
        double[] expected =
        {
            0.05834184275130455, 0.07570114855018902, -0.07071358796360958, 0.0003449503151781822,
            0.017770870051587034
        };
        Assert.Equal(expected.Length, parameters.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], parameters[i], Tolerance);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Ridge_head_breaks_a_zero_score_toward_the_first_class()
    {
        // Constant features and balanced labels fit zero coefficients and a zero intercept; scikit-learn's
        // LinearClassifierMixin predicts classes_[scores > 0], so every row is the first class.
        var x = new Matrix<double>(new[,] { { 1.0, 2.0 }, { 1.0, 2.0 }, { 1.0, 2.0 }, { 1.0, 2.0 } });
        var y = new Vector<double>(new[] { 0.0, 1, 0, 1 });
        var classes = new Vector<double>(new[] { 0.0, 1.0 });

        var parameters = RidgeClassifierCv<double>.Fit(x, y, classes, RidgeClassifierCv<double>.DefaultAlphas);

        Assert.Equal(new[] { 0.0, 0, 0, 0 }, RidgeClassifierCv<double>.Predict(x, parameters, classes, 2).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void Ridge_head_gives_a_constant_half_feature_unit_scale()
    {
        // Half rounds the zero-scale threshold (10 * double epsilon) to zero, so a strict "below the threshold" test
        // left a constant feature with scale zero and every fitted value NaN.
        var x = new Matrix<Half>(new[,]
        {
            { (Half)1, (Half)0.5 }, { (Half)1, (Half)1.5 }, { (Half)1, (Half)0.25 }, { (Half)1, (Half)2 }
        });
        var y = new Vector<Half>(new[] { (Half)0, (Half)1, (Half)0, (Half)1 });
        var classes = new Vector<Half>(new[] { (Half)0, (Half)1 });

        var parameters = RidgeClassifierCv<Half>.Fit(x, y, classes, RidgeClassifierCv<Half>.DefaultAlphas);

        Assert.All(parameters.ToArray(), value => Assert.False(double.IsNaN((double)value) || double.IsInfinity((double)value), $"fitted value {value} is not finite"));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Ridge_head_matches_scikit_learn_multiclass()
    {
        // Three classes, n < p: the Gram route; one +1/-1 column per class.
        var x = new Matrix<double>(new[,]
        {
            { 1.0, 0.2, 0.3, 2.0, 1.1, 0.5, 0.9, 1.4 }, { 0.1, 1.5, 0.7, 0.2, 2.2, 1.0, 0.3, 0.8 },
            { 2.1, 0.4, 1.9, 0.6, 0.3, 1.7, 1.2, 0.2 }, { 0.6, 2.2, 0.1, 1.3, 0.9, 0.4, 2.0, 1.1 },
            { 1.4, 0.9, 1.0, 0.8, 1.6, 2.1, 0.5, 0.7 }
        });
        var y = new Vector<double>(new[] { 2.0, 0, 1, 0, 2 });
        var classes = new Vector<double>(new[] { 0.0, 1.0, 2.0 });

        var parameters = RidgeClassifierCv<double>.Fit(x, y, classes, RidgeClassifierCv<double>.DefaultAlphas);

        // alpha_ = 1000.0
        double[] expected =
        {
            -0.005826915894195859, 0.00594457729664273, -0.003913465462655213, -0.0023913706626579965,
            0.0031358797894707967, -0.003909878479848425, 0.0018824816411817827, 0.0026094285320358147,
            0.004458991998540872, -0.0023311712310544533, 0.00540224487754924, -0.0019341358482475035,
            -0.004388484072613503, 0.0024597452206045647, 0.001231376523556245, -0.007742155004967576,
            0.001367923895654986, -0.0036134060655882783, -0.001488779414894026, 0.0043255065109055,
            0.0012526042831427077, 0.0014501332592438611, -0.0031138581647380294, 0.005132726472931762,
            -0.19805331609041116, -0.5967927741407558, -0.20515390976883308
        };
        Assert.Equal(expected.Length, parameters.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], parameters[i], Tolerance);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Rocket_honors_the_inherited_Seed()
    {
        // Issue #3010: RocketOptions.Seed (ModelOptions.Seed) was ignored, so two Seed = 7 models drew different
        // kernels. RandomSeed ?? Seed: Seed = 7 must draw exactly the kernels RandomSeed = 7 draws.
        const int samples = 4, length = 24;
        var sequences = new Tensor<double>(new[] { samples, length });
        for (int s = 0; s < samples; s++)
            for (int t = 0; t < length; t++)
                sequences[s, t] = Math.Sin(0.4 * t + s) + (0.1 * s * t);
        var labels = new Vector<double>(new[] { 0.0, 1, 0, 1 });

        RocketClassifier<double> Fit(RocketOptions<double> options)
        {
            var classifier = new RocketClassifier<double>(options);
            classifier.TrainOnSequences(sequences, labels);
            return classifier;
        }

        var a = Fit(new RocketOptions<double> { NumKernels = 50, Seed = 7 }).KernelSpecifications;
        var b = Fit(new RocketOptions<double> { NumKernels = 50, Seed = 7 }).KernelSpecifications;
        var c = Fit(new RocketOptions<double> { NumKernels = 50, RandomSeed = 7 }).KernelSpecifications;
        Assert.Equal(50, a.Count);
        for (int k = 0; k < a.Count; k++)
        {
            Assert.Equal(a[k].Weights, b[k].Weights);
            Assert.Equal(a[k].Bias, b[k].Bias);
            Assert.Equal(a[k].Dilation, b[k].Dilation);
            Assert.Equal(a[k].Weights, c[k].Weights);
            Assert.Equal(a[k].Bias, c[k].Bias);
            Assert.Equal(a[k].Padding, c[k].Padding);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Rocket_features_match_the_reference_kernel_application()
    {
        const int samples = 4, length = 24;
        var sequences = new Tensor<double>(new[] { samples, length });
        for (int s = 0; s < samples; s++)
        {
            for (int t = 0; t < length; t++)
            {
                sequences[s, t] = Math.Sin(0.4 * t + s) + (0.1 * s * t);
            }
        }

        var classifier = new RocketClassifier<double>(new RocketOptions<double>
        {
            NumKernels = 40, KernelLengths = new[] { 3, 5 }, RandomSeed = 7
        });
        classifier.TrainOnSequences(sequences, new Vector<double>(new[] { 0.0, 1, 0, 1 }));
        var kernels = classifier.KernelSpecifications;
        var features = classifier.TransformSequences(sequences);

        // Dilations are floor(2^x), x ~ U(0, log2((L - 1) / (l - 1))); padding is 0 or ((l - 1) * d) / 2.
        Assert.Contains(kernels, k => k.Padding > 0);
        Assert.Contains(kernels, k => k.Padding == 0);
        foreach (var kernel in kernels)
        {
            int l = kernel.Weights.Length;
            Assert.InRange(kernel.Dilation, 1, (length - 1) / (l - 1));
            Assert.True(kernel.Padding == 0 || kernel.Padding == ((l - 1) * kernel.Dilation) / 2);
        }

        // The kernels see each series normalized first (sktime's Rocket(normalise=True)): (x - mean) / (std + 1e-8).
        var normalized = new Tensor<double>(new[] { samples, length });
        for (int s = 0; s < samples; s++)
        {
            double mean = 0, variance = 0;
            for (int t = 0; t < length; t++) mean += sequences[s, t] / length;
            for (int t = 0; t < length; t++) variance += (sequences[s, t] - mean) * (sequences[s, t] - mean) / length;
            for (int t = 0; t < length; t++) normalized[s, t] = (sequences[s, t] - mean) / (Math.Sqrt(variance) + 1e-8);
        }

        for (int s = 0; s < samples; s++)
        {
            for (int k = 0; k < kernels.Count; k++)
            {
                var (max, ppv) = ApplyKernelReference(normalized, s, length, kernels[k]);
                Assert.Equal(max, features[s, 2 * k], Tolerance);
                Assert.Equal(ppv, features[s, (2 * k) + 1], Tolerance);
            }
        }
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(50, 9996, new[] { 1, 2, 3, 4, 5, 6 }, new[] { 45, 27, 19, 14, 11, 3 })]
    [InlineData(20, 840, new[] { 1, 2 }, new[] { 8, 2 })]
    public void MiniRocket_dilations_match_the_reference_fit(int length, int numFeatures, int[] dilations, int[] perDilation)
    {
        const int samples = 6;
        var sequences = new Tensor<double>(new[] { samples, length });
        for (int s = 0; s < samples; s++)
        {
            for (int t = 0; t < length; t++)
            {
                sequences[s, t] = Math.Cos(0.3 * t * (s + 1)) + s;
            }
        }

        var classifier = new MiniRocketClassifier<double>(new MiniRocketOptions<double> { Seed = 3, NumFeatures = numFeatures });
        classifier.TrainOnSequences(sequences, new Vector<double>(new[] { 0.0, 1, 0, 1, 0, 1 }));

        var plan = classifier.DilationPlan;
        Assert.Equal(dilations, plan.Dilations);
        Assert.Equal(perDilation, plan.FeaturesPerDilation);
        Assert.Equal(84 * perDilation.Sum(), classifier.NumFeatures);
    }

    // The fitted biases come from the training convolutions, so a restored or copied model must carry them: before
    // they were declared state, a sequence-trained model lost them and PredictSequences threw "must be fitted".
    [Fact]
    public void MiniRocket_sequence_trained_model_round_trips()
    {
        const int samples = 8, length = 24;
        var sequences = new Tensor<double>(new[] { samples, length });
        var labels = new Vector<double>(samples);
        for (int s = 0; s < samples; s++)
        {
            labels[s] = s % 2;
            for (int t = 0; t < length; t++)
            {
                sequences[s, t] = Math.Sin(0.4 * t * (1 + s % 2)) + 0.1 * s;
            }
        }

        var options = new MiniRocketOptions<double> { Seed = 5, NumFeatures = 168 };
        var classifier = new MiniRocketClassifier<double>(options);
        classifier.TrainOnSequences(sequences, labels);
        var expected = classifier.PredictSequences(sequences);

        var restored = new MiniRocketClassifier<double>(options);
        restored.Deserialize(classifier.Serialize());
        var copy = (MiniRocketClassifier<double>)classifier.DeepCopy();

        Assert.Equal(expected.ToArray(), restored.PredictSequences(sequences).ToArray());
        Assert.Equal(expected.ToArray(), copy.PredictSequences(sequences).ToArray());
    }

    // Issue #3010: a [samples, length, channels] panel went through channel 0 only. The panel below is the issue's:
    // channel 0 is noise, channel 1 a sine whose frequency is the class (0.2 or 0.6). sktime 1.3.0
    // MiniRocketMultivariate + StandardScaler(with_mean=False) + RidgeClassifierCV(logspace(-3, 3, 10)), trained on the
    // first 60 series (num_kernels 840), classifies the last 20 with accuracy 1.0 for random_state 0..4, and MiniRocket
    // on channel 0 alone (what the classifier used before) with 0.40 to 0.50 (scratch script mr_multi.py, same panel).
    private static (Tensor<double> X, Vector<double> Y) TwoChannelPanel()
    {
        const int n = 80, length = 64;
        static double Noise(int i, int t, int c)
        {
            double v = Math.Sin((12.9898 * i) + (78.233 * t) + (37.719 * c)) * 43758.5453;
            return v - Math.Floor(v) - 0.5;
        }

        var x = new Tensor<double>(new[] { n, length, 2 });
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            y[i] = i % 2;
            double f = i % 2 == 0 ? 0.2 : 0.6;
            double phi = 2 * Math.PI * ((i * 0.6180339887498949) % 1.0);
            for (int t = 0; t < length; t++)
            {
                x[i, t, 0] = 2 * Noise(i, t, 0);
                x[i, t, 1] = Math.Sin((f * t) + phi) + (0.3 * Noise(i, t, 1));
            }
        }

        return (x, y);
    }

    private static Tensor<double> Rows(Tensor<double> x, int start, int count)
    {
        var rows = new Tensor<double>(new[] { count, x.Shape[1], x.Shape[2] });
        for (int i = 0; i < count; i++)
            for (int t = 0; t < x.Shape[1]; t++)
                for (int c = 0; c < x.Shape[2]; c++)
                    rows[i, t, c] = x[start + i, t, c];
        return rows;
    }

    [Fact]
    public void MiniRocket_multivariate_uses_every_channel()
    {
        var (x, y) = TwoChannelPanel();
        var train = Rows(x, 0, 60);
        var test = Rows(x, 60, 20);
        var trainY = new Vector<double>(Enumerable.Range(0, 60).Select(i => y[i]).ToArray());

        var classifier = new MiniRocketClassifier<double>(new MiniRocketOptions<double> { Seed = 3, NumFeatures = 840 });
        classifier.TrainOnSequences(train, trainY);
        var predicted = classifier.PredictSequences(test);
        double accuracy = Enumerable.Range(0, 20).Count(i => predicted[i] == y[60 + i]) / 20.0;
        Assert.Equal(1.0, accuracy);

        // The features depend on channel 1: changing it alone changes them (before the fix they were identical).
        var changed = Rows(x, 60, 20);
        for (int i = 0; i < 20; i++)
            for (int t = 0; t < 64; t++)
                changed[i, t, 1] = -changed[i, t, 1];
        var a = classifier.Transform(test);
        var b = classifier.Transform(changed);
        Assert.Contains(Enumerable.Range(0, a.Rows), r => Enumerable.Range(0, a.Columns).Any(c => a[r, c] != b[r, c]));

        // The channel subsets are fitted state: a restored model transforms identically.
        var restored = new MiniRocketClassifier<double>(new MiniRocketOptions<double> { Seed = 3, NumFeatures = 840 });
        restored.Deserialize(classifier.Serialize());
        Assert.Equal(predicted.ToArray(), restored.PredictSequences(test).ToArray());
    }

    [Fact]
    public void MiniRocket_single_channel_panel_matches_the_univariate_transform()
    {
        // One channel draws no channel subsets, so [n, L, 1] is MiniRocket on [n, L] exactly.
        var (x, y) = TwoChannelPanel();
        var oneChannel = new Tensor<double>(new[] { 40, 64, 1 });
        var flat = new Tensor<double>(new[] { 40, 64 });
        for (int i = 0; i < 40; i++)
            for (int t = 0; t < 64; t++)
            {
                oneChannel[i, t, 0] = x[i, t, 1];
                flat[i, t] = x[i, t, 1];
            }

        var labels = new Vector<double>(Enumerable.Range(0, 40).Select(i => y[i]).ToArray());
        var a = new MiniRocketClassifier<double>(new MiniRocketOptions<double> { Seed = 4, NumFeatures = 168 });
        var b = new MiniRocketClassifier<double>(new MiniRocketOptions<double> { Seed = 4, NumFeatures = 168 });
        a.TrainOnSequences(oneChannel, labels);
        b.TrainOnSequences(flat, labels);
        var fa = a.Transform(oneChannel);
        var fb = b.Transform(flat);
        for (int r = 0; r < fa.Rows; r++)
            for (int c = 0; c < fa.Columns; c++)
                Assert.Equal(fb[r, c], fa[r, c]);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Rocket_half_ppv_counts_outputs_longer_than_half_can_count()
    {
        // A zero series makes every kernel's output its bias, so the PPV is exactly 1 for a positive bias and 0 for a
        // negative one and the max is the bias. A 0/1 mean summed in Half stops at 2048, which reported about
        // 2048 / 3000 for every positive-bias kernel.
        const int samples = 2, length = 3000;
        var sequences = new Tensor<Half>(new[] { samples, length });
        var classifier = new RocketClassifier<Half>(new RocketOptions<Half>
        {
            NumKernels = 16, KernelLengths = new[] { 9 }, RandomSeed = 11
        });
        classifier.TrainOnSequences(sequences, new Vector<Half>(new[] { (Half)0, (Half)1 }));
        var kernels = classifier.KernelSpecifications;
        var features = classifier.TransformSequences(sequences);

        Assert.Contains(kernels, k => k.Bias > 0);
        for (int s = 0; s < samples; s++)
        {
            for (int k = 0; k < kernels.Count; k++)
            {
                Assert.Equal((double)(Half)kernels[k].Bias, (double)features[s, 2 * k]);
                Assert.Equal(kernels[k].Bias > 0 ? 1.0 : 0.0, (double)features[s, (2 * k) + 1]);
            }
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void MiniRocket_half_features_match_the_reference_transform()
    {
        // sktime's MiniRocket transform over the fitted biases: kernel k at dilation index d convolves the zero-padded
        // series ("same" length) and takes the PPV over the whole output when (d + k) is even, over the unpadded
        // middle otherwise. The series are small integers, so every Half output is exact and the reference sees the
        // same values; only the final count / length rounds in Half. Outputs here are 2600 long: a 0/1 mean summed
        // in Half stopped counting at 2048.
        const int samples = 2, length = 2600, numKernels = 84;
        var sequences = new Tensor<Half>(new[] { samples, length });
        for (int s = 0; s < samples; s++)
        {
            for (int t = 0; t < length; t++)
            {
                sequences[s, t] = (Half)((((7 * t) + (3 * s)) % 11) - 5);
            }
        }

        var classifier = new MiniRocketClassifier<Half>(new MiniRocketOptions<Half>
        {
            Seed = 3, NumFeatures = numKernels * 2, MaxDilationsPerKernel = 2
        });
        classifier.TrainOnSequences(sequences, new Vector<Half>(new[] { (Half)0, (Half)1 }));
        var features = classifier.Transform(sequences);
        var plan = classifier.DilationPlan;
        var biases = classifier.FittedBiases;

        var patterns = new List<int[]>();
        for (int a = 0; a < 7; a++)
            for (int b = a + 1; b < 8; b++)
                for (int c = b + 1; c < 9; c++)
                {
                    var weights = Enumerable.Repeat(-1, 9).ToArray();
                    weights[a] = 2;
                    weights[b] = 2;
                    weights[c] = 2;
                    patterns.Add(weights);
                }

        bool anyAboveHalfCount = false;
        for (int s = 0; s < samples; s++)
        {
            int column = 0;
            for (int d = 0; d < plan.Dilations.Length; d++)
            {
                int dilation = plan.Dilations[d];
                int padding = (8 * dilation) / 2;
                var output = new double[length];
                for (int k = 0; k < numKernels; k++)
                {
                    for (int i = 0; i < length; i++)
                    {
                        double sum = 0;
                        for (int j = 0; j < 9; j++)
                        {
                            int index = i + ((j - 4) * dilation);
                            if (index >= 0 && index < length) sum += patterns[k][j] * (double)sequences[s, index];
                        }

                        output[i] = sum;
                    }

                    bool full = (d + k) % 2 == 0;
                    int from = full ? 0 : padding;
                    int to = full ? length : length - padding;
                    for (int f = 0; f < plan.FeaturesPerDilation[d]; f++)
                    {
                        double bias = (double)biases[d][k, f];
                        int above = 0;
                        for (int i = from; i < to; i++)
                        {
                            if (output[i] > bias) above++;
                        }

                        anyAboveHalfCount |= above > 2048;
                        Assert.Equal(above / (double)(to - from), (double)features[s, column++], 2e-3);
                    }
                }
            }

            Assert.Equal(features.Columns, column);
        }

        Assert.True(anyAboveHalfCount, "the fixture must have PPV counts above Half's 2048 to discriminate");
    }

    // sktime's apply_kernel: zero padding, output = bias + sum(w_j * x[i + j * d]); (max, proportion > 0).
    private static (double Max, double Ppv) ApplyKernelReference(
        Tensor<double> sequences, int sample, int length, (double[] Weights, int Dilation, double Bias, int Padding) kernel)
    {
        int l = kernel.Weights.Length;
        int outputLength = length + (2 * kernel.Padding) - ((l - 1) * kernel.Dilation);
        int end = length + kernel.Padding - ((l - 1) * kernel.Dilation);
        double max = double.NegativeInfinity;
        int positive = 0;
        for (int i = -kernel.Padding; i < end; i++)
        {
            double sum = kernel.Bias;
            int index = i;
            for (int j = 0; j < l; j++)
            {
                if (index > -1 && index < length)
                {
                    sum += kernel.Weights[j] * sequences[sample, index];
                }

                index += kernel.Dilation;
            }

            max = Math.Max(max, sum);
            if (sum > 0)
            {
                positive++;
            }
        }

        return (max, positive / (double)outputLength);
    }

    // A checkpoint as saved before the channel subsets were persisted: the same payload with the subsets' entry
    // removed from the declared-state block (name-tagged, length-prefixed entries followed by the block length and
    // the envelope magic, as ModelStateEnvelope.AppendOwned writes them).
    private static byte[] WithoutStateEntry(byte[] payload, string entryName)
    {
        const int trailer = sizeof(int) * 2;
        Assert.Equal(unchecked((int)0xA1D057A7), BitConverter.ToInt32(payload, payload.Length - sizeof(int)));
        int blockLength = BitConverter.ToInt32(payload, payload.Length - trailer);
        int innerLength = payload.Length - trailer - blockLength;

        var kept = new System.Collections.Generic.List<(string Name, byte[] Bytes)>();
        bool removed = false;
        using (var reader = new System.IO.BinaryReader(
                   new System.IO.MemoryStream(payload, innerLength, blockLength), System.Text.Encoding.UTF8))
        {
            int count = reader.ReadInt32();
            for (int i = 0; i < count; i++)
            {
                string name = reader.ReadString();
                byte[] bytes = reader.ReadBytes(reader.ReadInt32());
                if (name == entryName) removed = true;
                else kept.Add((name, bytes));
            }
        }

        Assert.True(removed, $"the payload has no '{entryName}' entry");
        using var block = new System.IO.MemoryStream();
        using (var writer = new System.IO.BinaryWriter(block, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(kept.Count);
            foreach (var (name, bytes) in kept)
            {
                writer.Write(name);
                writer.Write(bytes.Length);
                writer.Write(bytes);
            }
        }

        var newBlock = block.ToArray();
        var result = new byte[innerLength + newBlock.Length + trailer];
        Buffer.BlockCopy(payload, 0, result, 0, innerLength);
        Buffer.BlockCopy(newBlock, 0, result, innerLength, newBlock.Length);
        BitConverter.GetBytes(newBlock.Length).CopyTo(result, innerLength + newBlock.Length);
        BitConverter.GetBytes(unchecked((int)0xA1D057A7)).CopyTo(result, innerLength + newBlock.Length + sizeof(int));
        return result;
    }

    private const string ChannelMasksEntry = "MiniRocketClassifier._channelMasks";

    [Fact]
    public void MiniRocket_single_channel_checkpoint_without_channel_subsets_loads_and_predicts_as_saved()
    {
        const int samples = 8, length = 24;
        var sequences = new Tensor<double>(new[] { samples, length });
        var labels = new Vector<double>(samples);
        for (int s = 0; s < samples; s++)
        {
            labels[s] = s % 2;
            for (int t = 0; t < length; t++) sequences[s, t] = Math.Sin(0.4 * t * (1 + s % 2)) + 0.1 * s;
        }

        var options = new MiniRocketOptions<double> { Seed = 5, NumFeatures = 168 };
        var saved = new MiniRocketClassifier<double>(options);
        saved.TrainOnSequences(sequences, labels);
        var expected = saved.PredictSequences(sequences).ToArray();
        var expectedFeatures = saved.Transform(sequences);
        var legacy = WithoutStateEntry(saved.Serialize(), ChannelMasksEntry);

        var restored = new MiniRocketClassifier<double>(options);
        restored.Deserialize(legacy);
        Assert.Equal(expected, restored.PredictSequences(sequences).ToArray());
        var features = restored.Transform(sequences);
        for (int r = 0; r < features.Rows; r++)
            for (int c = 0; c < features.Columns; c++)
                Assert.Equal(expectedFeatures[r, c], features[r, c]);

        // Loaded into an instance previously fitted on two channels, the absent entry still means "no subsets":
        // the instance's earlier subsets must not survive into the restored single-channel model.
        var (panel, panelY) = TwoChannelPanel();
        var reused = new MiniRocketClassifier<double>(options);
        reused.TrainOnSequences(Rows(panel, 0, 20), new Vector<double>(Enumerable.Range(0, 20).Select(i => panelY[i]).ToArray()));
        reused.Deserialize(legacy);
        Assert.Equal(expected, reused.PredictSequences(sequences).ToArray());
    }

    [Fact]
    public void MiniRocket_multichannel_checkpoint_without_channel_subsets_is_rejected()
    {
        var (x, y) = TwoChannelPanel();
        var options = new MiniRocketOptions<double> { Seed = 3, NumFeatures = 168 };
        var saved = new MiniRocketClassifier<double>(options);
        saved.TrainOnSequences(Rows(x, 0, 20), new Vector<double>(Enumerable.Range(0, 20).Select(i => y[i]).ToArray()));
        var legacy = WithoutStateEntry(saved.Serialize(), ChannelMasksEntry);

        var ex = Assert.Throws<System.IO.InvalidDataException>(() => new MiniRocketClassifier<double>(options).Deserialize(legacy));
        Assert.Contains("Refit", ex.Message);
    }

    [Fact]
    public void MiniRocket_multichannel_checkpoint_without_channel_subsets_is_rejected_by_an_instance_holding_subsets()
    {
        // The restoring instance was itself fitted on two channels, so it already holds subsets of the right count and
        // shape. A checkpoint that carries none must still be rejected: the instance's own subsets must not stand in
        // for the ones the checkpoint never stored.
        var (x, y) = TwoChannelPanel();
        var labels = new Vector<double>(Enumerable.Range(0, 20).Select(i => y[i]).ToArray());
        var options = new MiniRocketOptions<double> { Seed = 3, NumFeatures = 168 };
        var saved = new MiniRocketClassifier<double>(options);
        saved.TrainOnSequences(Rows(x, 0, 20), labels);
        var legacy = WithoutStateEntry(saved.Serialize(), ChannelMasksEntry);

        var holder = new MiniRocketClassifier<double>(new MiniRocketOptions<double> { Seed = 11, NumFeatures = 168 });
        holder.TrainOnSequences(Rows(x, 20, 20), new Vector<double>(Enumerable.Range(20, 20).Select(i => y[i]).ToArray()));

        var ex = Assert.Throws<System.IO.InvalidDataException>(() => holder.Deserialize(legacy));
        Assert.Contains("Refit", ex.Message);

        // The rejected load leaves the instance unfitted: it must refuse to predict rather than answer from its
        // earlier fit.
        Assert.Throws<InvalidOperationException>(() => holder.PredictSequences(Rows(x, 60, 5)));
    }
}
