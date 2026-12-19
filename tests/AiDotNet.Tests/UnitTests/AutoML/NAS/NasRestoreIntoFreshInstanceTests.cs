using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.AutoML;
using AiDotNet.AutoML.NAS;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AutoML.NAS
{
    /// <summary>
    /// Every NAS model restores its searched supernet into a freshly constructed instance. The supernet is built
    /// around the parent's search space and has no parameterless constructor, so this used to throw: the fresh
    /// instance had no supernet to load into and the default child construction could not make one.
    /// </summary>
    public class NasRestoreIntoFreshInstanceTests
    {
        public static IEnumerable<object[]> Models()
        {
            yield return Case("ENAS", () => new ENAS<double>(new MobileNetSearchSpace<double>()));
            yield return Case("AttentiveNAS", () => new AttentiveNAS<double>(new MobileNetSearchSpace<double>()));
            yield return Case("BigNAS", () => new BigNAS<double>(new MobileNetSearchSpace<double>()));
            yield return Case("FBNet", () => new FBNet<double>(new MobileNetSearchSpace<double>()));
            yield return Case("GDAS", () => new GDAS<double>(new MobileNetSearchSpace<double>()));
            yield return Case("OnceForAll", () => new OnceForAll<double>(new MobileNetSearchSpace<double>()));
            yield return Case("PCDARTS", () => new PCDARTS<double>(new MobileNetSearchSpace<double>()));
            yield return Case("ProxylessNAS", () => new ProxylessNAS<double>(new MobileNetSearchSpace<double>()));
            // The elastic searches return the trained winning sub-network (ElasticSubnetModel), not a supernet.
            yield return Case("AttentiveNAS", () => new AttentiveNAS<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 2 });
            yield return Case("BigNAS", () => new BigNAS<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 2 });
            yield return Case("OnceForAll", () => new OnceForAll<double>(new ResNetSearchSpace<double>()) { SupernetEpochs = 2 });
        }

        private static object[] Case(string name, Func<NasAutoMLModelBase<double>> create) => new object[] { name, create };

        [Theory(Timeout = 300000)]
        [MemberData(nameof(Models))]
        public async Task SearchedModel_RestoresIntoAFreshInstance(string name, Func<NasAutoMLModelBase<double>> create)
        {
            var rng = new Random(42);
            Tensor<double> Random(params int[] shape)
            {
                var t = new Tensor<double>(shape);
                for (int i = 0; i < t.Length; i++) t.SetFlat(i, rng.NextDouble());
                return t;
            }

            var x = Random(16, 5);
            var y = Random(16, 1);
            var model = create();
            await model.SearchAsync(x, y, x, y, TimeSpan.FromSeconds(2), CancellationToken.None);
            var expected = model.BestModel!.Predict(x);
            byte[] bytes = model.Serialize();

            var restored = create();
            restored.Deserialize(bytes);

            Assert.NotNull(restored.BestModel);
            var actual = restored.BestModel!.Predict(x);
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(expected.GetFlat(i) == actual.GetFlat(i), $"{name}: prediction {i} changed after restore.");
        }
    }
}
