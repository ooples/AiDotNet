using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.AutoML.NAS;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AutoML.NAS
{
    /// <summary>
    /// AttentiveNAS, BigNAS and OnceForAll train an elastic supernet and rank its sub-networks by validation loss with
    /// the shared weights. The model they return must be the winning sub-network with those weights. They used to
    /// return only its operation names, which the base class materialized in a freshly initialized supernet cell, so
    /// the returned model predicted like an untrained network.
    /// </summary>
    public class ElasticSearchReturnsTrainedSubnetTests
    {
        public static IEnumerable<object[]> Searches()
        {
            yield return Case("AttentiveNAS", () => new AttentiveNAS<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 10 },
                nas => ((AttentiveNAS<double>)nas).Ranking.Select(r => r.ValidationLoss));
            yield return Case("BigNAS", () => new BigNAS<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 10 },
                nas =>
                {
                    var big = (BigNAS<double>)nas;
                    return big.Ranking.Select(r => r.ValidationLoss).Concat(big.FineRanking.Select(r => r.ValidationLoss));
                });
            yield return Case("OnceForAll", () => new OnceForAll<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 10 },
                nas => ((OnceForAll<double>)nas).Ranking.Select(r => r.ValidationLoss));
        }

        private static object[] Case(string name, Func<NasAutoMLModelBase<double>> create,
            Func<NasAutoMLModelBase<double>, IEnumerable<double>> validationLosses)
            => new object[] { name, create, validationLosses };

        private static (Tensor<double> X, Tensor<double> Y) Data(Random rng, int count)
        {
            var x = new Tensor<double>(new[] { count, 6 });
            var y = new Tensor<double>(new[] { count, 1 });
            for (int i = 0; i < count; i++)
            {
                double target = 0;
                for (int j = 0; j < 6; j++)
                {
                    double v = rng.NextDouble() * 2 - 1;
                    x[i, j] = v;
                    target += Math.Sin(1.3 * v + j) * (j % 2 == 0 ? 1.0 : -0.5);
                }

                y[i, 0] = target;
            }

            return (x, y);
        }

        private static double MeanSquaredError(Tensor<double> prediction, Tensor<double> target)
        {
            Assert.Equal(target.Length, prediction.Length);
            double sum = 0;
            for (int i = 0; i < target.Length; i++)
            {
                double residual = prediction.GetFlat(i) - target.GetFlat(i);
                sum += residual * residual;
            }

            return sum / target.Length;
        }

        [Theory(Timeout = 300000)]
        [Trait("category", "unit")]
        [MemberData(nameof(Searches))]
        public async Task BestModel_PredictsLikeTheTrainedWinningSubnet(string name, Func<NasAutoMLModelBase<double>> create,
            Func<NasAutoMLModelBase<double>, IEnumerable<double>> validationLosses)
        {
            var rng = new Random(17);
            var (x, y) = Data(rng, 48);
            var (xv, yv) = Data(rng, 24);
            var nas = create();

            var returned = await nas.SearchAsync(x, y, xv, yv, TimeSpan.FromSeconds(30), CancellationToken.None);

            Assert.Same(nas.BestModel, returned);
            Assert.IsType<ElasticSubnetModel<double>>(returned);

            // The search scored the winner on the validation set with the trained shared weights; the returned model
            // reproduces that score, which a freshly initialized model does not.
            double winner = validationLosses(nas).Where(l => !double.IsNaN(l)).Min();
            var prediction = returned.Predict(xv);
            Assert.Equal(yv.Shape.ToArray(), prediction.Shape.ToArray());
            double returnedLoss = MeanSquaredError(prediction, yv);
            Assert.True(Math.Abs(returnedLoss - winner) <= 1e-9 * Math.Max(1.0, winner),
                $"{name}: returned model's validation loss {returnedLoss}, trained winner's {winner}.");
        }

        [Theory(Timeout = 300000)]
        [Trait("category", "unit")]
        [MemberData(nameof(Searches))]
        public async Task TrainedSubnet_SerializeDeserializeIntoFreshInstance_PredictsIdentically(string name,
            Func<NasAutoMLModelBase<double>> create, Func<NasAutoMLModelBase<double>, IEnumerable<double>> validationLosses)
        {
            _ = validationLosses;
            var rng = new Random(23);
            var (x, y) = Data(rng, 32);
            var (xv, yv) = Data(rng, 16);
            var nas = create();
            var returned = await nas.SearchAsync(x, y, xv, yv, TimeSpan.FromSeconds(30), CancellationToken.None);
            var subnet = Assert.IsType<ElasticSubnetModel<double>>(returned);
            var expected = subnet.Predict(xv);

            // The model on its own: its bytes restore into an empty instance.
            var fresh = new ElasticSubnetModel<double>();
            fresh.Deserialize(subnet.Serialize());
            var direct = fresh.Predict(xv);

            // Through the AutoML restore path: a new search object of the same kind takes the saved search's bytes.
            var reloadedSearch = create();
            reloadedSearch.Deserialize(nas.Serialize());
            var viaAutoMl = Assert.IsType<ElasticSubnetModel<double>>(reloadedSearch.BestModel).Predict(xv);

            Assert.Equal(expected.Shape.ToArray(), direct.Shape.ToArray());
            Assert.Equal(expected.Shape.ToArray(), viaAutoMl.Shape.ToArray());
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(expected.GetFlat(i) == direct.GetFlat(i), $"{name}: prediction {i} changed after the model's own round trip.");
                Assert.True(expected.GetFlat(i) == viaAutoMl.GetFlat(i), $"{name}: prediction {i} changed after the AutoML restore.");
            }
        }
    }
}
