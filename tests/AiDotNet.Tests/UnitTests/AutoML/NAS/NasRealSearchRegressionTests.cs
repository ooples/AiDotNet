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
