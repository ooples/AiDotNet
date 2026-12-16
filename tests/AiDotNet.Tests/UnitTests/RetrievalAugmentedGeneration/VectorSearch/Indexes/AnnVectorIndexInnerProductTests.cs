using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.LinearAlgebra;
using AiDotNet.RetrievalAugmentedGeneration.VectorSearch.Indexes;
using Xunit;

namespace AiDotNetTests.UnitTests.RetrievalAugmentedGeneration.VectorSearch.Indexes
{
    /// <summary>
    /// Regression tests for issue #2976: raw inner-product PQ / IVF-PQ recall on <see cref="AnnVectorIndex{T}"/>.
    /// Reproduces the issue's benchmark (3000 vectors, d = 32, 30 Gaussian clusters shifted by +0.5, 60 queries,
    /// nlist 32, nprobe 8, m 8, ksub 256, seed 42), where recall@10 was 0.22 (PQ) and 0.008 (IVF-PQ) against
    /// faiss's 0.62 for both.
    /// </summary>
    public class AnnVectorIndexInnerProductTests
    {
        private const int Dim = 32;
        private const int Count = 3000;
        private const int Queries = 60;
        private const int ClusterCount = 30;
        private const int K = 10;

        private static double Gaussian(Random rng)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        private static (double[][] data, double[][] queries) MakeData()
        {
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(2976);
            var centers = new double[ClusterCount][];
            for (int c = 0; c < ClusterCount; c++)
            {
                centers[c] = new double[Dim];
                for (int d = 0; d < Dim; d++) centers[c][d] = 0.5 * Gaussian(rng);
            }

            double[] Sample()
            {
                var center = centers[rng.Next(ClusterCount)];
                var v = new double[Dim];
                for (int d = 0; d < Dim; d++) v[d] = center[d] + Gaussian(rng) + 0.5;
                return v;
            }

            var data = new double[Count][];
            for (int i = 0; i < Count; i++) data[i] = Sample();
            var queries = new double[Queries][];
            for (int i = 0; i < Queries; i++) queries[i] = Sample();
            return (data, queries);
        }

        private static double Dot(double[] a, double[] b)
        {
            double s = 0.0;
            for (int i = 0; i < a.Length; i++) s += a[i] * b[i];
            return s;
        }

        [Theory]
        [InlineData(AnnVectorIndexType.Pq)]
        [InlineData(AnnVectorIndexType.IvfPq)]
        public void InnerProductQuantizedIndexes_RecallMatchesFaissAndScoresAreExactInnerProducts(AnnVectorIndexType type)
        {
            var (data, queries) = MakeData();
            var index = new AnnVectorIndex<double>(
                type, Dim, AnnVectorMetric.InnerProduct, nlist: 32, nprobe: 8, m: 8, ksub: 256, seed: 42);
            var byId = new Dictionary<string, double[]>();
            for (int i = 0; i < data.Length; i++)
            {
                string id = "v" + i;
                byId[id] = data[i];
                index.Add(id, new Vector<double>(data[i]));
            }

            double hits = 0.0;
            foreach (var q in queries)
            {
                var truth = new HashSet<string>(
                    byId.OrderByDescending(kv => Dot(q, kv.Value)).Take(K).Select(kv => kv.Key));

                var results = index.Search(new Vector<double>(q), K);

                Assert.Equal(K, results.Count);
                for (int r = 0; r < results.Count; r++)
                {
                    // Scores are the true inner products, best first.
                    Assert.Equal(Dot(q, byId[results[r].Id]), results[r].Score, 3);
                    if (r > 0) Assert.True(results[r - 1].Score >= results[r].Score);
                }

                hits += results.Count(r => truth.Contains(r.Id));
            }

            double recall = hits / (Queries * K);
            // faiss IndexPQ / IndexIVFPQ reach 0.62 here; the buggy inner-product path gave 0.22 / 0.008.
            Assert.True(recall >= 0.5, $"{type} inner-product recall@10 = {recall:F3}, expected >= 0.5 (faiss 0.62).");
        }
    }
}
