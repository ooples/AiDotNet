using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.AutoML.NAS;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AutoML.NAS
{
    /// <summary>
    /// GDAS, FBNet, ProxylessNAS (#2980.4), AttentiveNAS (#2980.4), BigNAS and OnceForAll (#3013.1) search on the
    /// data: their architecture parameters or supernet rankings change with it. They used to return the argmax of
    /// their random initialization, or of a closed-form capacity formula, whatever the data.
    /// </summary>
    public class NasRealSearchRegressionTests
    {
        private static (Tensor<double> X, Tensor<double> Y, Tensor<double> Xv, Tensor<double> Yv) Data(int seed, bool smooth)
        {
            var rng = new Random(seed);
            Tensor<double> Make(int rows, out Tensor<double> targets)
            {
                var x = new Tensor<double>(new[] { rows, 6 });
                targets = new Tensor<double>(new[] { rows, 6 });
                for (int r = 0; r < rows; r++)
                {
                    var v = Enumerable.Range(0, 6).Select(_ => rng.NextDouble() * 2 - 1).ToArray();
                    for (int c = 0; c < 6; c++)
                    {
                        x.SetFlat(r * 6 + c, v[c]);
                        // Data set A: a local average of neighbouring features; B: a sign-flipped square.
                        targets.SetFlat(r * 6 + c, smooth
                            ? (v[Math.Max(0, c - 1)] + v[c] + v[Math.Min(5, c + 1)]) / 3.0
                            : -v[c] * v[c] + 0.5);
                    }
                }

                return x;
            }

            var xTrain = Make(48, out var yTrain);
            var xVal = Make(24, out var yVal);
            return (xTrain, yTrain, xVal, yVal);
        }

        private static double[] Flatten(IEnumerable<Matrix<double>> matrices)
            => matrices.SelectMany(m => Enumerable.Range(0, m.Rows).SelectMany(r => m.GetRow(r).ToArray())).ToArray();

        private static double[] Flatten(IEnumerable<Vector<double>> vectors) => vectors.SelectMany(v => v.ToArray()).ToArray();

        private static async Task<(double[] Before, double[] AfterA, double[] AfterB)> SearchTwice<TNas>(
            Func<TNas> create, Func<TNas, double[]> alphas) where TNas : NasAutoMLModelBase<double>
        {
            var a = Data(1, smooth: true);
            var b = Data(3, smooth: false);
            var first = create();
            var before = alphas(first);
            await first.SearchAsync(a.X, a.Y, a.Xv, a.Yv, TimeSpan.FromSeconds(10), CancellationToken.None);
            var second = create();
            await second.SearchAsync(b.X, b.Y, b.Xv, b.Yv, TimeSpan.FromSeconds(10), CancellationToken.None);
            return (before, alphas(first), alphas(second));
        }

        private static void AssertSearched(double[] before, double[] afterA, double[] afterB)
        {
            Assert.All(afterA.Concat(afterB), v => Assert.False(double.IsNaN(v)));
            Assert.True(before.Zip(afterA, (x, y) => Math.Abs(x - y)).Max() > 1e-6, "the search did not train the alphas");
            Assert.True(afterA.Zip(afterB, (x, y) => Math.Abs(x - y)).Max() > 1e-6, "the alphas do not depend on the data");
        }

        [Fact(Timeout = 300000)]
        public async Task GDAS_TrainsItsAlphasOnTheData()
        {
            var r = await SearchTwice(() => new GDAS<double>(new ResNetSearchSpace<double>(), 3),
                nas => Flatten(nas.GetArchitectureParameters()));
            AssertSearched(r.Before, r.AfterA, r.AfterB);
        }

        [Fact(Timeout = 300000)]
        public async Task FBNet_TrainsItsThetasOnTheData()
        {
            var r = await SearchTwice(() => new FBNet<double>(new ResNetSearchSpace<double>(), numLayers: 3),
                nas => Flatten(nas.GetArchitectureParameters()));
            AssertSearched(r.Before, r.AfterA, r.AfterB);
        }

        [Fact(Timeout = 300000)]
        public async Task ProxylessNAS_TrainsItsPathWeightsOnTheData()
        {
            var r = await SearchTwice(() => new ProxylessNAS<double>(new ResNetSearchSpace<double>(), 3),
                nas => Flatten(nas.GetArchitectureParameters()));
            AssertSearched(r.Before, r.AfterA, r.AfterB);
        }

        [Fact]
        public void GDAS_DeriveArchitecture_NeverPicksTheZeroOperation()
        {
            var space = new ResNetSearchSpace<double> { Operations = new List<string> { "none", "identity", "conv3x3" } };
            var gdas = new GDAS<double>(space, 2);
            foreach (var alpha in gdas.GetArchitectureParameters())
                for (int r = 0; r < alpha.Rows; r++)
                {
                    alpha[r, 0] = 10.0; // "none" dominates every edge
                    alpha[r, 1] = 0.0;
                    alpha[r, 2] = 1.0;
                }

            var architecture = gdas.DeriveArchitecture();

            Assert.NotEmpty(architecture.Operations);
            Assert.All(architecture.Operations, op => Assert.Equal("conv3x3", op.Operation));
        }

        private static async Task AssertRankingDependsOnData<TNas>(Func<TNas> create,
            Func<TNas, IReadOnlyList<double>> losses) where TNas : NasAutoMLModelBase<double>
        {
            var a = Data(1, smooth: true);
            var b = Data(3, smooth: false);
            var first = create();
            await first.SearchAsync(a.X, a.Y, a.Xv, a.Yv, TimeSpan.FromSeconds(10), CancellationToken.None);
            var second = create();
            await second.SearchAsync(b.X, b.Y, b.Xv, b.Yv, TimeSpan.FromSeconds(10), CancellationToken.None);

            var la = losses(first);
            var lb = losses(second);
            Assert.True(la.Count > 1);
            Assert.All(la.Concat(lb), l => Assert.True(!double.IsNaN(l) && !double.IsInfinity(l)));
            // Ranked by measured validation loss, which differs across sub-networks and across data sets.
            Assert.True(la.Max() - la.Min() > 1e-9);
            Assert.NotEqual(la.ToArray(), lb.ToArray());
            Assert.Equal(la.OrderBy(l => l).ToArray(), la.ToArray());
        }

        [Fact(Timeout = 300000)]
        public Task BigNAS_RanksTrainedSubnetworksByValidationLoss()
            => AssertRankingDependsOnData(
                () => new BigNAS<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 10 },
                nas => nas.Ranking.Select(r => r.ValidationLoss).ToList());

        [Fact(Timeout = 300000)]
        public Task OnceForAll_RanksTrainedSubnetworksByValidationLoss()
            => AssertRankingDependsOnData(
                () => new OnceForAll<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 10 },
                nas => nas.Ranking.Select(r => r.ValidationLoss).ToList());

        [Fact(Timeout = 300000)]
        public Task AttentiveNAS_RanksTrainedSubnetworksByValidationLoss()
            => AssertRankingDependsOnData(
                () => new AttentiveNAS<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 10 },
                nas => nas.Ranking.Select(r => r.ValidationLoss).ToList());

        // ---------- BigNAS training recipe and selection (Yu et al. 2020, Sec. 3.1-3.2; #3013.1) ----------

        private static ElasticSupernet<double> BigNasSupernet(bool zeroInit)
            => new ElasticSupernet<double>(6, 6, 3, 12, new[] { 3, 5 }, kernelTransforms: false, new Random(7),
                zeroInitResidualScale: zeroInit);

        private static double[] SupernetWeights(ElasticSupernet<double> supernet)
            => Flatten(new[]
            {
                supernet.LeadingSlice("in_0", 6, 12), supernet.LeadingSlice("out_0", 12, 6),
                supernet.LeadingSlice("in_2", 6, 12), supernet.LeadingSlice("head", 6, 6),
            });

        /// <summary>
        /// Sec. 3.1 initialization: every residual block's output starts at zero (the last batch norm's gamma = 0),
        /// so at initialization every child computes the same function, the head on the input.
        /// </summary>
        [Fact]
        public void BigNAS_ZeroInitializedResidualScale_MakesEveryChildTheIdentityAtInitialization()
        {
            var data = Data(1, smooth: true);
            var supernet = BigNasSupernet(zeroInit: true);
            var largest = supernet.Forward(data.X, new ElasticSubnet(3, 12, 5));
            var smallest = supernet.Forward(data.X, new ElasticSubnet(1, 3, 3));
            var headOnly = supernet.Forward(data.X, new ElasticSubnet(new[] { 2, 7 }, new[] { 5, 3 }));
            for (int i = 0; i < largest.Length; i++)
            {
                Assert.Equal(largest.GetFlat(i), smallest.GetFlat(i), 12);
                Assert.Equal(largest.GetFlat(i), headOnly.GetFlat(i), 12);
            }

            // Without the zero scale the blocks contribute from the start.
            var plain = BigNasSupernet(zeroInit: false);
            var plainLargest = plain.Forward(data.X, new ElasticSubnet(3, 12, 5));
            var plainSmallest = plain.Forward(data.X, new ElasticSubnet(1, 3, 3));
            Assert.Contains(Enumerable.Range(0, plainLargest.Length),
                i => Math.Abs(plainLargest.GetFlat(i) - plainSmallest.GetFlat(i)) > 1e-6);
        }

        /// <summary>
        /// Sec. 3.1 in-place distillation: "all child models are only trained with the inplace distillation loss",
        /// so the students' share of a sandwich step does not depend on the ground truth. At the old default weight
        /// of 0.5 half of every student's loss was the target loss.
        /// </summary>
        [Theory]
        [InlineData(1.0, true)]
        [InlineData(0.5, false)]
        public void BigNAS_StudentsLearnOnlyFromTheBiggestChild(double distillationWeight, bool independentOfTargets)
        {
            var data = Data(1, smooth: true);
            var otherTargets = Data(3, smooth: false).Y;
            var teacher = new ElasticSubnet(3, 12, 5);
            var student = new ElasticSubnet(1, 3, 3);

            double[] StudentShare(Tensor<double> targets)
            {
                var both = BigNasSupernet(zeroInit: false);
                var alone = BigNasSupernet(zeroInit: false);
                both.TrainStep(data.X, targets, new[] { teacher, student }, 0, distillationWeight, 0.1, 0.0, 0.0, 1e9);
                alone.TrainStep(data.X, targets, new[] { teacher }, 0, distillationWeight, 0.1, 0.0, 0.0, 1e9);
                var a = SupernetWeights(both);
                var b = SupernetWeights(alone);
                return a.Select((v, i) => v - b[i]).ToArray();
            }

            var first = StudentShare(data.Y);
            var second = StudentShare(otherTargets);
            Assert.Contains(first, v => Math.Abs(v) > 1e-9);
            double largestGap = first.Select((v, i) => Math.Abs(v - second[i])).Max();
            if (independentOfTargets)
                Assert.True(largestGap < 1e-12, $"The students' update changed by {largestGap} with the targets.");
            else
                Assert.True(largestGap > 1e-6);
        }

        /// <summary>
        /// Sec. 3.1 regularization: weight decay applies only through the biggest child. A step that trains no
        /// biggest child takes no decay; one that does decays every shared weight once.
        /// </summary>
        [Fact]
        public void BigNAS_WeightDecayRegularizesOnlyTheBiggestChild()
        {
            var data = Data(1, smooth: true);
            var recipe = new ElasticTrainingRecipe { RegularizeTeacherOnly = true };
            var students = new[] { new ElasticSubnet(1, 3, 3), new ElasticSubnet(2, 6, 5) };

            double[] After(double weightDecay, ElasticTrainingRecipe? withRecipe, int teacherIndex, ElasticSubnet[] subnets)
            {
                var supernet = BigNasSupernet(zeroInit: false);
                supernet.TrainStep(data.X, data.Y, subnets, teacherIndex, 1.0, 0.1, 0.0, weightDecay, 1e9, withRecipe, new Random(1));
                return SupernetWeights(supernet);
            }

            Assert.Equal(After(0.0, recipe, -1, students), After(0.5, recipe, -1, students));
            Assert.NotEqual(After(0.0, null, -1, students), After(0.5, null, -1, students));

            var withTeacher = new[] { new ElasticSubnet(3, 12, 5) }.Concat(students).ToArray();
            Assert.NotEqual(After(0.0, recipe, 0, withTeacher), After(0.5, recipe, 0, withTeacher));
        }

        /// <summary>Dropout is applied to the biggest child's forward only, never to the students'.</summary>
        [Fact]
        public void BigNAS_DropoutAppliesOnlyToTheBiggestChild()
        {
            var data = Data(1, smooth: true);
            var recipe = new ElasticTrainingRecipe { RegularizeTeacherOnly = true, TeacherDropout = 0.5 };
            var student = new[] { new ElasticSubnet(1, 3, 3) };

            double[] After(ElasticTrainingRecipe? withRecipe, int seed, ElasticSubnet[] subnets, int teacherIndex)
            {
                var supernet = BigNasSupernet(zeroInit: false);
                supernet.TrainStep(data.X, data.Y, subnets, teacherIndex, 1.0, 0.1, 0.0, 0.0, 1e9, withRecipe, new Random(seed));
                return SupernetWeights(supernet);
            }

            // A student-only step ignores the dropout rate and the random source.
            Assert.Equal(After(null, 1, student, -1), After(recipe, 2, student, -1));
            // The biggest child's step depends on its dropout masks.
            var teacher = new[] { new ElasticSubnet(3, 12, 5) };
            Assert.NotEqual(After(recipe, 1, teacher, 0), After(recipe, 2, teacher, 0));
            Assert.NotEqual(After(null, 1, teacher, 0), After(recipe, 1, teacher, 0));
        }

        /// <summary>Sec. 3.1: exponential decay (0.97 every 2.4 epochs, Sec. 4) held constant at 5% of the initial rate.</summary>
        [Fact]
        public void BigNAS_LearningRateDecaysExponentiallyWithAConstantEnding()
        {
            var rates = BigNAS<double>.ConstantEndingLearningRates(300, 0.256);
            Assert.Equal(0.256, rates[0], 15);
            Assert.Equal(0.256 * Math.Pow(0.97, 10 / 2.4), rates[10], 15);
            // 0.97^(e / 2.4) = 0.05 at e = 2.4 ln 0.05 / ln 0.97 = 236.0; from there on the rate stays at 0.0128.
            Assert.True(rates[230] > 0.0128);
            Assert.Equal(0.0128, rates[240], 15);
            Assert.Equal(0.0128, rates[299], 15);
        }

        /// <summary>
        /// Sec. 3.2 coarse-to-fine selection: after ranking the global grid, layer-wise variations of the best
        /// skeleton are scored with the inherited weights, and the returned sub-network is the best of both phases.
        /// </summary>
        [Fact(Timeout = 300000)]
        public async Task BigNAS_SelectsCoarseToFine()
        {
            var a = Data(1, smooth: true);
            var nas = new BigNAS<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 5, FineGrainedSamples = 16 };
            await nas.SearchAsync(a.X, a.Y, a.Xv, a.Yv, TimeSpan.FromSeconds(60), CancellationToken.None);

            Assert.NotEmpty(nas.Ranking);
            Assert.NotEmpty(nas.FineRanking);
            Assert.Contains(nas.FineRanking, f => f.Subnet.LayerHidden is not null);
            var selected = Assert.IsType<ElasticSubnet>(nas.SelectedSubnet);
            double best = Math.Min(nas.Ranking[0].ValidationLoss, nas.FineRanking.Min(f => f.ValidationLoss));
            double selectedLoss = nas.FineRanking.Where(f => f.Subnet.Equals(selected)).Select(f => f.ValidationLoss)
                .DefaultIfEmpty(nas.Ranking[0].ValidationLoss).First();
            Assert.Equal(best, selectedLoss, 12);
        }

        [Fact]
        public void OnceForAll_GetSharedWeights_ReturnsTheLeadingSlice()
        {
            // #3013.2: a 3x3 request returned the whole 6x6 supernet matrix.
            var ofa = new OnceForAll<double>(new ResNetSearchSpace<double>());
            var full = ofa.GetSharedWeights("layer1", 6, 6);
            var sub = ofa.GetSharedWeights("layer1", 3, 2);

            Assert.Equal(3, sub.Rows);
            Assert.Equal(2, sub.Columns);
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 2; c++)
                    Assert.Equal(full[r, c], sub[r, c]);
            Assert.Throws<ArgumentOutOfRangeException>(() => ofa.GetSharedWeights("layer1", 7, 6));
        }
    }
}
